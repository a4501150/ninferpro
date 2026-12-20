#include "models/deepseek_v41/frontend/frontend.h"

#include "models/deepseek_v41/frontend/chat_template.h"
#include "models/deepseek_v41/frontend/prepared_prompt.h"
#include "models/deepseek_v41/frontend/prompt_layout.h"
#include "models/deepseek_v41/frontend/resources.h"
#include "models/deepseek_v41/frontend/tool_call_parser.h"
#include "models/deepseek_v41/frontend/tool_grammar.h"
#include "models/common/frontend/prompt_types.h"
#include "models/common/frontend/tool_call_decoder.h"
#include "models/common/frontend/tool_contract.h"
#include "models/common/prefix/block_keys.h"
#include "text/grammar.h"
#include "text/unicode.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41 {
namespace {

using Clock = std::chrono::steady_clock;
namespace fi = common::frontend;

constexpr std::string_view kThinkClose = "\x3c/think\x3e";
constexpr std::string_view kThinkingControl = "\n\n\x3c/think\x3e";

frontend::CompiledChatTemplate compile_chat_template(const FrontendResources& resources,
                                               const std::filesystem::path& override_path) {
    nlohmann::ordered_json tokens = nlohmann::ordered_json::object();
    const auto config = nlohmann::ordered_json::parse(resources.tokenizer_config_json);
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) continue;
        const auto& value = config[key];
        if (value.is_string())
            tokens[key] = value;
        else if (value.is_object() && value.contains("content"))
            tokens[key] = value.at("content");
    }
    if (config.contains("additional_special_tokens"))
        tokens["additional_special_tokens"] = config["additional_special_tokens"];
    std::string source(resources.chat_template_jinja);
    std::string name = "artifact:chat_template.jinja";
    if (!override_path.empty()) {
        name = override_path.string();
        std::ifstream file(override_path, std::ios::binary | std::ios::ate);
        if (!file) throw std::invalid_argument("cannot read chat template: " + name);
        const auto size = file.tellg();
        if (size <= 0 || size > 16 * 1024 * 1024) {
            throw std::invalid_argument(
                "chat template must be a nonempty UTF-8 source file up to 16 MiB: " + name);
        }
        source.resize(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(source.data(), static_cast<std::streamsize>(source.size()))) {
            throw std::invalid_argument("cannot read chat template: " + name);
        }
    }
    return frontend::CompiledChatTemplate::resolve(source, std::move(name), std::move(tokens));
}

std::vector<fi::ChatMessage> convert_messages(std::vector<ChatMessage> messages) {
    std::vector<fi::ChatMessage> result;
    result.reserve(messages.size());
    for (ChatMessage& source : messages) {
        fi::ChatMessage target;
        target.role              = source.role;
        target.reasoning_content = std::move(source.reasoning_content);
        target.tool_call_id      = std::move(source.tool_call_id);
        target.tool_calls.reserve(source.tool_calls.size());
        for (ToolCall& call : source.tool_calls) {
            target.tool_calls.push_back(fi::ToolCall{.id             = std::move(call.id),
                                                     .name           = std::move(call.name),
                                                     .arguments_json = std::move(call.arguments_json)});
        }
        target.parts.reserve(source.parts.size());
        for (MessagePart& part : source.parts) {
            if (part.kind != MessagePartKind::Text) {
                throw RequestError(RequestErrorKind::InvalidMedia,
                                   "DeepSeek-V4.1 text serving does not accept image or video input");
            }
            target.parts.push_back(fi::ChatPart::text_part(std::move(part.text)));
        }
        result.push_back(std::move(target));
    }
    return result;
}

fi::ChatRenderOptions render_options(const PromptOptions& options,
                                     std::vector<PromptCacheMarker> cache_markers = {}) {
    fi::ChatRenderOptions rendered{.continuation              = options.continuation,
                                   .enable_thinking           = options.enable_thinking,
                                   .reasoning_effort          = options.reasoning_effort,
                                   .preserve_thinking         = options.preserve_thinking,
                                   .chat_template_kwargs_json = options.chat_template_kwargs_json,
                                   .add_vision_id             = options.add_vision_id,
                                   .tool_jsons                = options.tool_jsons,
                                   .cache_markers             = std::move(cache_markers)};
    if (options.preserve_thinking.has_value()) {
        nlohmann::ordered_json kwargs =
            rendered.chat_template_kwargs_json.empty()
                ? nlohmann::ordered_json::object()
                : nlohmann::ordered_json::parse(rendered.chat_template_kwargs_json);
        if (kwargs.is_object() && !kwargs.contains("drop_thinking")) {
            kwargs["drop_thinking"] = !*options.preserve_thinking;
            rendered.chat_template_kwargs_json = kwargs.dump();
        }
    }
    return rendered;
}

struct EncodedRendered {
    std::vector<int> input_ids;
    std::optional<fi::RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<std::uint32_t> rewrite_execution_frontiers;
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
};

EncodedRendered encode_rendered_with_boundaries(
    const frontend::Tokenizer& tokenizer, const fi::RenderedChat& rendered,
    std::size_t max_tokens = std::numeric_limits<std::size_t>::max()) {
    EncodedRendered out;
    std::vector<std::size_t> byte_boundaries;
    byte_boundaries.reserve((rendered.rewrite_checkpoint ? 2U : 0U) +
                            rendered.rewrite_execution_boundaries.size() +
                            rendered.message_boundaries.size() + rendered.cache_boundaries.size());
    if (rendered.rewrite_checkpoint) {
        byte_boundaries.push_back(rendered.rewrite_checkpoint->offset);
        byte_boundaries.push_back(rendered.rewrite_checkpoint->recovery_offset);
    }
    byte_boundaries.insert(byte_boundaries.end(), rendered.rewrite_execution_boundaries.begin(),
                           rendered.rewrite_execution_boundaries.end());
    for (const auto& b : rendered.message_boundaries) {
        if (b) { byte_boundaries.push_back(*b); }
    }
    for (const auto& b : rendered.cache_boundaries) {
        if (b) { byte_boundaries.push_back(*b); }
    }
    auto tokenized = tokenizer.encode_with_boundaries(
        rendered.text, byte_boundaries, common::frontend::EncodeOptions{.max_tokens = max_tokens},
        rendered.literal_spans);
    out.input_ids = std::move(tokenized.input_ids);
    if (out.input_ids.size() == max_tokens) { return out; }
    std::size_t idx = 0;
    const auto to_u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    if (rendered.rewrite_checkpoint) {
        const auto& b = tokenized.boundaries.at(idx++);
        const auto& r = tokenized.boundaries.at(idx++);
        if (b.exact_frontier && *b.exact_frontier > 0) {
            const auto f = to_u32(*b.exact_frontier);
            out.rewrite_checkpoint = fi::RewriteCheckpointSpec{
                .kind              = rendered.rewrite_checkpoint->kind,
                .frontier          = f,
                .recovery_frontier = r.exact_frontier && *r.exact_frontier > 0 &&
                                             *r.exact_frontier <= f
                                         ? to_u32(*r.exact_frontier)
                                         : f,
            };
        }
    }
    for (std::size_t n = rendered.rewrite_execution_boundaries.size(); n != 0; --n) {
        const auto& b = tokenized.boundaries.at(idx++);
        if (b.exact_frontier && *b.exact_frontier != 0) {
            const auto f = to_u32(*b.exact_frontier);
            if (out.rewrite_execution_frontiers.empty() ||
                out.rewrite_execution_frontiers.back() != f) {
                out.rewrite_execution_frontiers.push_back(f);
            }
        }
    }
    out.message_boundaries.resize(rendered.message_boundaries.size());
    for (std::size_t i = 0; i < rendered.message_boundaries.size(); ++i) {
        if (rendered.message_boundaries[i]) {
            const auto& b = tokenized.boundaries.at(idx++);
            if (b.exact_frontier) { out.message_boundaries[i] = to_u32(*b.exact_frontier); }
        }
    }
    out.cache_boundaries.resize(rendered.cache_boundaries.size());
    for (std::size_t i = 0; i < rendered.cache_boundaries.size(); ++i) {
        if (rendered.cache_boundaries[i]) {
            const auto& b = tokenized.boundaries.at(idx++);
            if (b.exact_frontier) { out.cache_boundaries[i] = to_u32(*b.exact_frontier); }
        }
    }
    return out;
}

std::vector<int> encode_rendered(const frontend::Tokenizer& tokenizer,
                                 const fi::RenderedChat& rendered,
                                 std::size_t max_tokens = std::numeric_limits<std::size_t>::max()) {
    const auto encoded = tokenizer.encode_with_boundaries(
        rendered.text, {}, common::frontend::EncodeOptions{.max_tokens = max_tokens},
        rendered.literal_spans);
    return encoded.input_ids;
}

std::optional<std::uint32_t> leading_instruction_boundary(std::span<const ChatMessage> messages) {
    std::uint32_t count = 0;
    while (count < messages.size() && messages[count].role == ChatRole::System) { ++count; }
    return count > 0 ? std::optional<std::uint32_t>(count) : std::nullopt;
}

PreparedTapHints prepare_tap_hints(
    const ContextCacheHints& hints,
    std::span<const std::optional<std::uint32_t>> message_boundaries,
    std::span<const std::optional<std::uint32_t>> cache_boundaries,
    std::optional<std::size_t> engine_tool_marker_index,
    std::optional<std::uint32_t> leading_boundary,
    const std::optional<fi::RewriteCheckpointSpec>& rewrite_checkpoint) {
    using runtime::prefix_cache::TapHint;
    using runtime::prefix_cache::TapHintKind;
    PreparedTapHints out;
    out.hints.reserve(message_boundaries.size() + hints.markers.size() + 3U);
    const auto add = [&](std::optional<std::uint32_t> frontier, TapHintKind kind) {
        if (frontier && *frontier != 0) { out.hints.push_back(TapHint{*frontier, kind}); }
    };
    for (std::size_t i = 0; i < hints.markers.size(); ++i) {
        const PromptCacheMarker& marker = hints.markers[i];
        const TapHintKind kind          = has_shared_candidate_evidence(
                                     marker.evidence, SharedCandidateEvidence::ExplicitBoundary)
                                              ? TapHintKind::Explicit
                                              : TapHintKind::Automatic;
        if (marker.location == PromptCacheMarkerLocation::MessageBoundary) {
            if (marker.after_message_count < message_boundaries.size()) {
                add(message_boundaries[marker.after_message_count], kind);
            }
        } else if (i < cache_boundaries.size()) {
            add(cache_boundaries[i], kind);
        }
    }
    if (engine_tool_marker_index && *engine_tool_marker_index < cache_boundaries.size()) {
        add(cache_boundaries[*engine_tool_marker_index], TapHintKind::Structural);
    }
    if (leading_boundary && *leading_boundary < message_boundaries.size()) {
        add(message_boundaries[*leading_boundary], TapHintKind::Structural);
    }
    if (rewrite_checkpoint) { add(rewrite_checkpoint->frontier, TapHintKind::GenerationOpener); }
    for (const auto boundary : message_boundaries) { add(boundary, TapHintKind::MessageBoundary); }
    return out;
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("prepared prompt must contain at least one token");
    }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("prepared prompt token count exceeds the target domain");
    }
    return static_cast<std::uint32_t>(count);
}

StopPolicy merge_stop_policy(const frontend::Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                        std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }
    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

} // namespace

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources, FrontendOptions options)
        : chat_template(compile_chat_template(resources, options.chat_template_path)),
          tokenizer(resources.tokenizer), sampling(options.sampling),
          max_context(options.max_context), grammar_cache_bytes(options.grammar_cache_bytes) {
        if (!tokenizer || resources.public_token_count != tokenizer->vocab_size()) {
            throw std::invalid_argument("Frontend requires the parsed model tokenizer");
        }
        if (max_context == 0) { throw std::invalid_argument("frontend max_context must be nonzero"); }
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument("generation_config.json contains a stop id outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        const auto close_ids = tokenizer->encode(kThinkClose);
        if (close_ids.size() != 1 || close_ids[0] < 0) {
            throw std::invalid_argument("DeepSeek tokenizer lacks the reasoning close token");
        }
        markers.reasoning_close = close_ids[0];
        markers.turn_ends[0]    = defaults.token_ids.empty() ? -1 : defaults.token_ids[0];
        markers.turn_ends[1]    = -1;
        std::vector<TokenId> control = tokenizer->encode(kThinkingControl);
        if (control.empty()) {
            throw std::invalid_argument("DeepSeek tokenizer cannot encode the thinking control suffix");
        }
        const std::string exact =
            tokenizer->decode(control, fi::DecodeOptions{.skip_special_tokens = false});
        const std::string presented =
            tokenizer->decode(control, fi::DecodeOptions{.skip_special_tokens = true});
        if (exact != kThinkingControl || presented.find(kThinkClose) == std::string::npos) {
            throw std::invalid_argument("DeepSeek tokenizer cannot present the thinking control suffix");
        }
        for (const TokenId token : control) {
            if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                defaults.token_ids.end()) {
                throw std::invalid_argument("thinking control suffix contains a default terminal token");
            }
        }
        thinking_control_tokens =
            std::make_shared<const std::vector<TokenId>>(std::move(control));
    }

    frontend::CompiledChatTemplate chat_template;
    std::shared_ptr<const frontend::Tokenizer> tokenizer;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::uint32_t max_context = 0;
    std::size_t grammar_cache_bytes = 0;
    fi::OutputMarkerTokens markers;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            std::vector<std::string> vocab(tokenizer->vocab_size());
            for (std::size_t id = 0; id < vocab.size(); ++id) {
                if (!tokenizer->is_valid_token(static_cast<TokenId>(id))) { continue; }
                const auto decoded = tokenizer->decoded_token(static_cast<TokenId>(id));
                if (!decoded.special) { vocab[id] = decoded.bytes; }
            }
            grammar_compiler = std::make_unique<text::GrammarCompiler>(
                std::move(vocab), defaults.token_ids, grammar_cache_bytes);
        });
        return *grammar_compiler;
    }
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    PromptSummary summary;
    summary.starts_in_reasoning = data_->starts_in_reasoning;
    summary.prompt_tokens       = static_cast<std::uint32_t>(data_->token_ids.size());
    summary.has_media           = false;
    return summary;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    if (data_ == nullptr) { return {}; }
    const PrepareStats& stats = data_->prepare;
    return PromptPreparationStats{.seconds = stats.seconds,
                                  .tokenize_seconds = stats.tokenize_seconds};
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}
Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

MediaCacheSummary Frontend::media_cache_summary() const { return {}; }

Frontend make_frontend(const FrontendResources& resources, FrontendOptions options) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, options));
}

const PreparedPromptData& PreparedPromptAccess::view(const PreparedPrompt& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

PreparedPromptData PreparedPromptAccess::take(PreparedPrompt&& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    auto data = std::move(prompt.data_);
    return std::move(*data);
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    const auto encoded = impl_->tokenizer->encode(text);
    return std::vector<TokenId>(encoded.begin(), encoded.end());
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const auto start            = Clock::now();
    const PromptOptions options = input.options;
    const ContextCacheHints& cache_hints = input.context_cache;
    const std::optional<std::uint32_t> leading_boundary =
        leading_instruction_boundary(input.messages);
    std::vector<PromptCacheMarker> rendered_markers = cache_hints.markers;
    std::optional<std::size_t> engine_tool_marker_index;
    if (cache_hints.allow_engine_automatic_shared_prefixes && !options.tool_jsons.empty()) {
        engine_tool_marker_index = rendered_markers.size();
        rendered_markers.push_back(PromptCacheMarker{
            .kind             = PromptCacheMarkerKind::SharedStablePrefix,
            .evidence         = SharedCandidateEvidence::EngineStructural,
            .location         = PromptCacheMarkerLocation::ToolBoundary,
            .after_tool_count = static_cast<std::uint32_t>(options.tool_jsons.size()),
        });
    }
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    auto data = std::make_unique<PreparedPromptData>();
    data->tool_call_output = common::frontend::build_tool_call_output_contract(
        options.tool_jsons, options.deferred_tool_jsons, options.open_tool_names);
    const fi::RenderedChat rendered = impl_->chat_template.render(
        messages, render_options(options, std::move(rendered_markers)), control);
    data->starts_in_reasoning  = rendered.starts_in_reasoning;
    data->continuation_content = rendered.continuation_content;
    const auto tokenize_start  = Clock::now();
    EncodedRendered encoded    = encode_rendered_with_boundaries(
        *impl_->tokenizer, rendered, static_cast<std::size_t>(impl_->max_context) + 1U);
    data->prepare.tokenize_seconds =
        std::chrono::duration<double>(Clock::now() - tokenize_start).count();
    fi::check_preparation_control(control, "tokenization");
    if (encoded.input_ids.size() > impl_->max_context) {
        throw RequestError(ContextLengthDetails{
            .prompt_tokens = encoded.input_ids.size(),
            .max_context   = impl_->max_context,
            .exact = encoded.input_ids.size() <= static_cast<std::size_t>(impl_->max_context) + 1U,
        });
    }
    (void)checked_token_count(encoded.input_ids.size());
    data->token_ids.assign(encoded.input_ids.begin(), encoded.input_ids.end());
    data->identity.rewrite_checkpoint          = encoded.rewrite_checkpoint;
    data->identity.rewrite_execution_frontiers = std::move(encoded.rewrite_execution_frontiers);
    data->identity.reusable                    = true;
    data->tap_hints = prepare_tap_hints(cache_hints, encoded.message_boundaries,
                                        encoded.cache_boundaries, engine_tool_marker_index,
                                        leading_boundary, data->identity.rewrite_checkpoint);
    common::prefix::prompt_block_keys(data->token_ids, {}, data->block_hashes, data->block_extras);
    data->prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    fi::check_preparation_control(control);
    const PromptOptions options = input.options;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const fi::RenderedChat rendered =
        impl_->chat_template.render(messages, render_options(options), control);
    const auto tokens = encode_rendered(*impl_->tokenizer, rendered);
    fi::check_preparation_control(control, "tokenization");
    return checked_token_count(tokens.size());
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = token_ids.size(),
                                                .max_context   = impl_->max_context});
    }
    (void)checked_token_count(token_ids.size());
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    auto data = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(token_ids);
    common::prefix::prompt_block_keys(data->token_ids, {}, data->block_hashes, data->block_extras);
    data->identity.reusable = allow_prefix_identity;
    data->prepare.seconds   = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    auto tool_contract =
        common::frontend::select_tool_call_contract(prompt.data_->tool_call_output, tool_choice);
    if (constraint && tool_contract && tool_contract->tools.empty()) tool_contract.reset();
    const bool combined = constraint && tool_contract && !tool_contract->tools.empty();
    if (combined) {
        if (constraint->kind != OutputConstraintKind::JsonObject &&
            constraint->kind != OutputConstraintKind::JsonSchema)
            throw RequestError(text::constraint_error_kind(constraint->kind),
                               "active tools can be combined with JSON output constraints");
        if (!tool_contract->constrained) {
            auto structured =
                std::make_shared<common::frontend::ToolCallOutputContract>(*tool_contract);
            structured->constrained = true;
            tool_contract           = std::move(structured);
        }
    }
    const bool tool_constraint = tool_contract && tool_contract->constrained;
    std::unique_ptr<text::GrammarSession> matcher;
    if (constraint || tool_constraint) {
        if (impl_->defaults.token_ids.empty() || !caller_stop.token_ids.empty() ||
            !caller_stop.strings.empty() || !caller_stop.include_model_defaults ||
            caller_stop.publish_stop_token || output.raw || output.preserve_special_tokens) {
            throw RequestError(tool_constraint ? RequestErrorKind::InvalidToolConstraint
                                               : text::constraint_error_kind(constraint->kind),
                               "constraints require default EOS, text output, no custom stops, and "
                               "one output language");
        }
        try {
            const auto close = prompt.data_->starts_in_reasoning
                                   ? frontend::kCanonicalReasoningCloseSerialization
                                   : std::string_view{};
            if (tool_constraint) {
                for (const auto& tool : tool_contract->tools) {
                    if (!common::frontend::valid_function_name(tool.name,
                                                               output.tool_name_max_length))
                        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                                           "tool name is outside the output contract: " +
                                               tool.name);
                }
                matcher = frontend::compile_tool_grammar(
                    impl_->grammars(), *tool_contract, close,
                    prompt.data_->continuation_content, constraint);
            } else {
                matcher = impl_->grammars().compile(*constraint, close,
                                                    prompt.data_->continuation_content);
            }
        } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
            throw RequestError(tool_constraint ? RequestErrorKind::InvalidToolConstraint
                                               : text::constraint_error_kind(constraint->kind),
                               error.what());
        }
    }
    const fi::OutputSessionDialect dialect{
        .canonical_reasoning_close            = kThinkClose,
        .tool_close                           = frontend::kToolClose,
        .line_break_delimited_reasoning_close = false,
        .tool_call_syntax                     = &frontend::tool_call_syntax(),
    };
    return OutputSession(dialect, impl_->tokenizer, std::move(policy), output,
                         prompt.data_->starts_in_reasoning, thinking,
                         impl_->thinking_control_tokens, std::move(tool_contract),
                         impl_->markers, std::move(matcher),
                         prompt.data_->continuation_content, combined);
}

} // namespace infernix::models::deepseek_v41
