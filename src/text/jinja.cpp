#include "text/jinja.h"

#include "text/jinja/parser.h"
#include "text/unicode.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <unordered_map>

namespace infernix::text {
namespace {

// Interpreter error decoration must not change request cancellation/deadline errors.
struct Interrupted {
    std::exception_ptr error;
};

std::string pointer_component(std::string value) {
    jinja::string_replace_all(value, "~", "~0");
    jinja::string_replace_all(value, "/", "~1");
    return value;
}

jinja::value convert(const nlohmann::ordered_json& input, const std::string& pointer,
                     const std::unordered_map<std::string, std::uint32_t>& tags, bool literal) {
    using namespace jinja;
    value result;
    if (input.is_null())
        result = mk_val<value_none>();
    else if (input.is_boolean())
        result = mk_val<value_bool>(input.get<bool>());
    else if (input.is_number_float())
        result = mk_val<value_float>(input.get<double>());
    else if (input.is_number_unsigned()) {
        const auto number = input.get<std::uint64_t>();
        if (number > INT64_MAX) throw std::invalid_argument("Template integer exceeds int64");
        result = mk_val<value_int>(static_cast<std::int64_t>(number));
    } else if (input.is_number_integer())
        result = mk_val<value_int>(input.get<std::int64_t>());
    else if (input.is_string())
        result = mk_val<value_string>(string(input.get_ref<const std::string&>(), 0, literal));
    else if (input.is_array()) {
        auto array = mk_val<value_array>();
        array->val_arr.reserve(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            const std::string child_ptr =
                tags.empty() ? std::string() : pointer + "/" + std::to_string(i);
            array->push_back(convert(input[i], child_ptr, tags, literal));
        }
        result = std::move(array);
    } else if (input.is_object()) {
        auto object = mk_val<value_object>();
        object->val_obj.reserve(input.size());
        for (const auto& item : input.items()) {
            const std::string child_ptr =
                tags.empty() ? std::string() : pointer + "/" + pointer_component(item.key());
            object->insert(mk_val<value_string>(string(item.key(), 0, literal)),
                           convert(item.value(), child_ptr, tags, literal));
        }
        result = std::move(object);
    } else
        throw std::invalid_argument("Unsupported template JSON value");
    if (!tags.empty()) {
        if (const auto it = tags.find(pointer); it != tags.end()) {
            result->origin = it->second;
            if (is_val<value_string>(result)) result->val_str.tag(it->second);
        }
    }
    return result;
}

bool ast_mentions_identifier(const jinja::statement* node, std::string_view name);

bool ast_list_mentions_identifier(const jinja::statements& list, std::string_view name) {
    for (const auto& stmt : list) {
        if (ast_mentions_identifier(stmt.get(), name)) return true;
    }
    return false;
}

bool ast_mentions_identifier(const jinja::statement* node, std::string_view name) {
    using namespace jinja;
    if (node == nullptr) return false;
    if (const auto* id = dynamic_cast<const identifier*>(node)) { return id->val == name; }
    if (dynamic_cast<const integer_literal*>(node) || dynamic_cast<const float_literal*>(node) ||
        dynamic_cast<const string_literal*>(node) || dynamic_cast<const break_statement*>(node) ||
        dynamic_cast<const continue_statement*>(node) ||
        dynamic_cast<const noop_statement*>(node) || dynamic_cast<const comment_statement*>(node) ||
        dynamic_cast<const blank_expression*>(node)) {
        return false;
    }
    if (const auto* n = dynamic_cast<const output_statement*>(node)) {
        return ast_mentions_identifier(n->operand.get(), name);
    }
    if (const auto* n = dynamic_cast<const if_statement*>(node)) {
        return ast_mentions_identifier(n->test.get(), name) ||
               ast_list_mentions_identifier(n->body, name) ||
               ast_list_mentions_identifier(n->alternate, name);
    }
    if (const auto* n = dynamic_cast<const for_statement*>(node)) {
        return ast_mentions_identifier(n->loopvar.get(), name) ||
               ast_mentions_identifier(n->iterable.get(), name) ||
               ast_list_mentions_identifier(n->body, name) ||
               ast_list_mentions_identifier(n->default_block, name);
    }
    if (const auto* n = dynamic_cast<const set_statement*>(node)) {
        return ast_mentions_identifier(n->assignee.get(), name) ||
               ast_mentions_identifier(n->val.get(), name) ||
               ast_list_mentions_identifier(n->body, name);
    }
    if (const auto* n = dynamic_cast<const macro_statement*>(node)) {
        return ast_mentions_identifier(n->name.get(), name) ||
               ast_list_mentions_identifier(n->args, name) ||
               ast_list_mentions_identifier(n->body, name);
    }
    if (const auto* n = dynamic_cast<const call_statement*>(node)) {
        return ast_mentions_identifier(n->call.get(), name) ||
               ast_list_mentions_identifier(n->caller_args, name) ||
               ast_list_mentions_identifier(n->body, name);
    }
    if (const auto* n = dynamic_cast<const member_expression*>(node)) {
        return ast_mentions_identifier(n->object.get(), name) ||
               (n->computed && ast_mentions_identifier(n->property.get(), name));
    }
    if (const auto* n = dynamic_cast<const call_expression*>(node)) {
        return ast_mentions_identifier(n->callee.get(), name) ||
               ast_list_mentions_identifier(n->args, name);
    }
    if (const auto* n = dynamic_cast<const array_literal*>(node)) {
        return ast_list_mentions_identifier(n->val, name);
    }
    if (const auto* n = dynamic_cast<const tuple_literal*>(node)) {
        return ast_list_mentions_identifier(n->val, name);
    }
    if (const auto* n = dynamic_cast<const object_literal*>(node)) {
        for (const auto& [k, v] : n->val) {
            if (ast_mentions_identifier(k.get(), name) || ast_mentions_identifier(v.get(), name)) {
                return true;
            }
        }
        return false;
    }
    if (const auto* n = dynamic_cast<const binary_expression*>(node)) {
        return ast_mentions_identifier(n->left.get(), name) ||
               ast_mentions_identifier(n->right.get(), name);
    }
    if (const auto* n = dynamic_cast<const filter_expression*>(node)) {
        return ast_mentions_identifier(n->operand.get(), name) ||
               ast_mentions_identifier(n->filter.get(), name);
    }
    if (const auto* n = dynamic_cast<const filter_statement*>(node)) {
        return ast_mentions_identifier(n->filter.get(), name) ||
               ast_list_mentions_identifier(n->body, name);
    }
    if (const auto* n = dynamic_cast<const select_expression*>(node)) {
        return ast_mentions_identifier(n->lhs.get(), name) ||
               ast_mentions_identifier(n->test.get(), name);
    }
    if (const auto* n = dynamic_cast<const test_expression*>(node)) {
        return ast_mentions_identifier(n->operand.get(), name) ||
               ast_mentions_identifier(n->test.get(), name);
    }
    if (const auto* n = dynamic_cast<const unary_expression*>(node)) {
        return ast_mentions_identifier(n->argument.get(), name);
    }
    if (const auto* n = dynamic_cast<const slice_expression*>(node)) {
        return ast_mentions_identifier(n->start_expr.get(), name) ||
               ast_mentions_identifier(n->stop_expr.get(), name) ||
               ast_mentions_identifier(n->step_expr.get(), name);
    }
    if (const auto* n = dynamic_cast<const keyword_argument_expression*>(node)) {
        return ast_mentions_identifier(n->key.get(), name) ||
               ast_mentions_identifier(n->val.get(), name);
    }
    if (const auto* n = dynamic_cast<const spread_expression*>(node)) {
        return ast_mentions_identifier(n->argument.get(), name);
    }
    if (const auto* n = dynamic_cast<const ternary_expression*>(node)) {
        return ast_mentions_identifier(n->condition.get(), name) ||
               ast_mentions_identifier(n->true_expr.get(), name) ||
               ast_mentions_identifier(n->false_expr.get(), name);
    }
    // Conservatively treat any unrecognized AST node as possibly referencing `name`.
    return true;
}

bool is_empty_trailing_stmt(const jinja::statement* node) {
    using namespace jinja;
    if (dynamic_cast<const noop_statement*>(node) || dynamic_cast<const comment_statement*>(node)) {
        return true;
    }
    if (const auto* lit = dynamic_cast<const string_literal*>(node)) { return lit->val.empty(); }
    return false;
}

std::optional<std::size_t> find_trailing_generation_prompt_guard(const jinja::program& prog) {
    using namespace jinja;
    std::size_t idx = prog.body.size();
    while (idx > 0 && is_empty_trailing_stmt(prog.body[idx - 1].get())) { --idx; }
    if (idx == 0) return std::nullopt;
    const std::size_t candidate = idx - 1;
    const auto* if_stmt         = dynamic_cast<const if_statement*>(prog.body[candidate].get());
    if (if_stmt == nullptr || !if_stmt->alternate.empty()) return std::nullopt;
    const auto* test_id = dynamic_cast<const identifier*>(if_stmt->test.get());
    if (test_id == nullptr || test_id->val != "add_generation_prompt") return std::nullopt;
    for (std::size_t i = 0; i < candidate; ++i) {
        if (ast_mentions_identifier(prog.body[i].get(), "add_generation_prompt")) {
            return std::nullopt;
        }
    }
    return candidate;
}

} // namespace

struct PreparedTemplateContext::Impl {
    std::vector<std::pair<std::string, jinja::value>> vars;
};

PreparedTemplateContext PreparedTemplateContext::with_override(std::string key,
                                                               const nlohmann::ordered_json& value,
                                                               bool literal) const {
    auto next = std::make_shared<Impl>();
    if (impl_) next->vars = impl_->vars;
    const std::unordered_map<std::string, std::uint32_t> no_tags;
    jinja::value converted = convert(value, {}, no_tags, literal);
    for (auto& [k, v] : next->vars) {
        if (k == key) {
            v = std::move(converted);
            return PreparedTemplateContext(std::move(next));
        }
    }
    next->vars.emplace_back(std::move(key), std::move(converted));
    return PreparedTemplateContext(std::move(next));
}

PreparedTemplateContext PreparedTemplateContext::with_array_prefix(std::string_view key,
                                                                   std::size_t count) const {
    auto next = std::make_shared<Impl>();
    if (!impl_) return PreparedTemplateContext(std::move(next));
    next->vars = impl_->vars;
    for (auto& [k, v] : next->vars) {
        if (k == key && jinja::is_val<jinja::value_array>(v)) {
            const auto& src = v->as_array();
            const std::size_t kept = std::min(count, src.size());
            auto truncated         = jinja::mk_val<jinja::value_array>();
            truncated->val_arr.assign(src.begin(), src.begin() + static_cast<std::ptrdiff_t>(kept));
            v = std::move(truncated);
            break;
        }
    }
    return PreparedTemplateContext(std::move(next));
}

PreparedTemplateContext PreparedTemplateContext::with_array_appended(
    std::string_view key, const nlohmann::ordered_json& element, bool literal) const {
    auto next = std::make_shared<Impl>();
    if (!impl_) return PreparedTemplateContext(std::move(next));
    next->vars = impl_->vars;
    const std::unordered_map<std::string, std::uint32_t> no_tags;
    jinja::value converted = convert(element, {}, no_tags, literal);
    for (auto& [k, v] : next->vars) {
        if (k == key && jinja::is_val<jinja::value_array>(v)) {
            const auto& src = v->as_array();
            auto extended   = jinja::mk_val<jinja::value_array>();
            extended->val_arr.reserve(src.size() + 1);
            extended->val_arr.assign(src.begin(), src.end());
            extended->val_arr.push_back(std::move(converted));
            v = std::move(extended);
            break;
        }
    }
    return PreparedTemplateContext(std::move(next));
}

struct JinjaTemplate::Impl {
    std::string source_name;
    std::string source;
    jinja::program program;
    std::optional<std::size_t> trailing_gen_prompt_index;

    Impl(std::string text, std::string name) : source_name(std::move(name)) {
        try {
            unicode_internal::utf8_codepoints(text, "chat template");
            auto tokens               = jinja::lexer().tokenize(text);
            source                    = std::move(tokens.source);
            tokens.source             = source;
            program                   = jinja::parse_from_tokens(tokens);
            trailing_gen_prompt_index = find_trailing_generation_prompt_guard(program);
        } catch (const std::exception& error) {
            throw std::invalid_argument(source_name + ": " + error.what());
        }
    }
};

JinjaTemplate::JinjaTemplate(std::string source, std::string source_name)
    : impl_(std::make_shared<Impl>(std::move(source), std::move(source_name))) {}

PreparedTemplateContext JinjaTemplate::prepare_context(const nlohmann::ordered_json& input,
                                                       const TemplateRenderOptions& options) const {
    if (!input.is_object()) throw std::invalid_argument("Template context must be an object");
    auto prepared = std::make_shared<PreparedTemplateContext::Impl>();
    prepared->vars.reserve(input.size());
    std::unordered_map<std::string, std::uint32_t> tags;
    tags.reserve(options.regions.size());
    for (const auto& region : options.regions) tags.emplace(region.pointer, region.tag);
    for (const auto& item : input.items()) {
        const bool literal =
            std::find(options.control_variables.begin(), options.control_variables.end(),
                      item.key()) == options.control_variables.end();
        const std::string ptr = tags.empty() ? std::string() : "/" + pointer_component(item.key());
        prepared->vars.emplace_back(item.key(), convert(item.value(), ptr, tags, literal));
    }
    return PreparedTemplateContext(std::move(prepared));
}

TemplateOutput JinjaTemplate::render(const PreparedTemplateContext& prepared,
                                     const TemplateRenderOptions& options) const {
    if (!prepared.impl_) throw std::invalid_argument("Template context must be an object");
    if (options.checkpoint) options.checkpoint();
    try {
        jinja::context context(impl_->source);
        context.current_time = options.timestamp;
        std::size_t steps    = 0;
        if (options.checkpoint) {
            context.checkpoint = [&] {
                if ((++steps & 255) != 0) return;
                try {
                    options.checkpoint();
                } catch (...) { throw Interrupted{std::current_exception()}; }
            };
        }
        bool add_generation_prompt_true = false;
        for (const auto& [key, val] : prepared.impl_->vars) {
            if (key == "add_generation_prompt" && jinja::is_val<jinja::value_bool>(val) &&
                val->as_bool()) {
                add_generation_prompt_true = true;
            }
            context.set_val(key, val);
        }
        const std::optional<std::size_t> record_idx =
            add_generation_prompt_true ? impl_->trailing_gen_prompt_index : std::nullopt;
        std::optional<std::size_t> recorded_offset;
        jinja::runtime runtime(context);
        const auto rendered =
            runtime.execute_to_string(impl_->program, record_idx, &recorded_offset);
        TemplateOutput result;
        result.generation_prompt_begin = recorded_offset;
        result.text.reserve(rendered->val_str.byte_size());
        for (const auto& part : rendered->val_str.parts) {
            const auto begin = result.text.size();
            if (part.collapsed_source_end) {
                result.boundary_mappings.push_back(
                    {part.origin, *part.source_offset, *part.collapsed_source_end, begin});
                continue;
            }
            result.text += part.val;
            if (part.literal && !part.val.empty()) {
                if (!result.literal_spans.empty() && result.literal_spans.back().end == begin)
                    result.literal_spans.back().end = result.text.size();
                else
                    result.literal_spans.push_back({begin, result.text.size()});
            }
            if (part.origin)
                result.regions.push_back(
                    {part.origin, begin, result.text.size(), part.source_offset});
        }
        if (context.checkpoint) {
            try {
                options.checkpoint();
            } catch (...) { throw Interrupted{std::current_exception()}; }
        }
        return result;
    } catch (const Interrupted& interrupted) {
        std::rethrow_exception(interrupted.error);
    } catch (const std::exception& error) {
        throw std::invalid_argument(impl_->source_name + ": " + error.what());
    }
}

TemplateOutput JinjaTemplate::render(const nlohmann::ordered_json& input,
                                     const TemplateRenderOptions& options) const {
    return render(prepare_context(input, options), options);
}

} // namespace infernix::text
