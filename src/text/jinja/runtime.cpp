#include "lexer.h"
#include "runtime.h"
#include "value.h"
#include "utils.h"
#include "unicode.h"

#include <string>
#include <vector>
#include <memory>
#include <cmath>

namespace jinja {

static void append_call_argument(func_args& args, const statement_ptr& arg_stmt, context& ctx);


static void append_value_to_string(const value& val, string& out) {
    if (!val || val->is_undefined()) return;
    if (is_val<value_string>(val)) {
        out.append(cast_val<value_string>(val)->val_str);
    } else if (is_val<value_int>(val) || is_val<value_float>(val) || is_val<value_bool>(val)) {
        out.append_plain(val->as_string().str());
    } else if (is_val<value_array>(val)) {
        const auto& items = cast_val<value_array>(val)->as_array();
        for (const auto& item : items) { append_value_to_string(item, out); }
    }
}

static value_string exec_statements(const statements& stmts, context& ctx) {
    value_string str = mk_val<value_string>();
    for (const auto& stmt : stmts) { stmt->execute_into(ctx, str->val_str); }
    return str;
}

static std::string get_line_col(const std::string& source, size_t pos) {
    size_t line = 1;
    size_t col  = 1;
    for (size_t i = 0; i < pos && i < source.size(); i++) {
        if (source[i] == '\n') {
            line++;
            col = 1;
        } else {
            col++;
        }
    }
    return "line " + std::to_string(line) + ", column " + std::to_string(col);
}

static void ensure_key_type_allowed(const value& val) {
    if (!val->is_hashable()) {
        throw std::runtime_error("Type: " + val->type() + " is not allowed as object key");
    }
}

[[noreturn]] static void decorate_and_rethrow(const statement& stmt, const context& ctx,
                                              const std::exception& e) {
    const std::string& source = *ctx.src;
    if (source.empty()) {
        std::ostringstream oss;
        oss << "\nError executing " << stmt.type() << " at position " << stmt.pos << ": " << e.what();
        throw rethrown_exception(oss.str());
    } else {
        std::ostringstream oss;
        oss << "\n------------\n";
        oss << "While executing " << stmt.type() << " at " << get_line_col(source, stmt.pos)
            << " in source:\n";
        oss << peak_source(source, stmt.pos) << "\n";
        oss << "Error: " << e.what();
        // throw as another exception to avoid repeated formatting
        throw rethrown_exception(oss.str());
    }
}

// execute with error handling
value statement::execute(context& ctx) {
    if (ctx.checkpoint) ctx.checkpoint();
    try {
        return execute_impl(ctx);
    } catch (const continue_statement::signal& /* ex */) {
        throw;
    } catch (const break_statement::signal& /* ex */) {
        throw;
    } catch (const rethrown_exception& /* ex */) {
        throw;
    } catch (const not_implemented_exception& /* ex */) { throw; } catch (const std::exception& e) {
        decorate_and_rethrow(*this, ctx, e);
    }
}

void statement::execute_into(context& ctx, string& out) {
    value res = execute(ctx);
    append_value_to_string(res, out);
}

void output_statement::execute_into(context& ctx, string& out) {
    if (ctx.checkpoint) ctx.checkpoint();
    try {
        const auto result = operand->execute(ctx);
        if (is_val<value_string>(result)) {
            out.append(cast_val<value_string>(result)->val_str);
        } else if (!result->is_undefined()) {
            out.append(result->as_string());
        }
    } catch (const continue_statement::signal& /* ex */) {
        throw;
    } catch (const break_statement::signal& /* ex */) {
        throw;
    } catch (const rethrown_exception& /* ex */) {
        throw;
    } catch (const not_implemented_exception& /* ex */) { throw; } catch (const std::exception& e) {
        decorate_and_rethrow(*this, ctx, e);
    }
}

value identifier::execute_impl(context& ctx) {
    if (value found = ctx.find_val(val)) { return found; }
    const auto& builtins = global_builtins();
    if (const auto it = builtins.find(val); it != builtins.end()) {
        return mk_val<value_func>(val, it->second);
    }
    return mk_val<value_undefined>(val);
}

value object_literal::execute_impl(context& ctx) {
    auto obj = mk_val<value_object>();
    for (const auto& pair : val) {
        value key = pair.first->execute(ctx);
        value val = pair.second->execute(ctx);
        obj->insert(key, val);
    }
    return obj;
}

value binary_expression::execute_impl(context& ctx) {
    value left_val = left->execute(ctx);

    // Logical operators
    if (op.value == "and") {
        return left_val->as_bool() ? right->execute(ctx) : std::move(left_val);
    } else if (op.value == "or") {
        return left_val->as_bool() ? std::move(left_val) : right->execute(ctx);
    }

    // Equality operators
    value right_val = right->execute(ctx);
    if (op.value == "==") {
        return bool_singleton(*left_val == *right_val);
    } else if (op.value == "!=") {
        return bool_singleton(!(*left_val == *right_val));
    }

    if (op.value == "~") {
        string out = left_val->as_string();
        out.append(right_val->as_string());
        return mk_val<value_string>(std::move(out));
    }

    auto test_is_in = [&]() -> bool {
        func_args args(ctx);
        args.push_back(left_val);
        args.push_back(right_val);
        return global_builtins().at("test_is_in")(args)->as_bool();
    };

    // Handle undefined and null values
    if (is_val<value_undefined>(left_val) || is_val<value_undefined>(right_val)) {
        if (is_val<value_undefined>(right_val) && (op.value == "in" || op.value == "not in")) {
            // Special case: `anything in undefined` is `false` and `anything not in undefined` is
            // `true`
            return bool_singleton(op.value == "not in");
        }
        throw std::runtime_error("Cannot perform operation " + op.value + " on undefined values");
    } else if (is_val<value_none>(left_val) || is_val<value_none>(right_val)) {
        if (!is_val<value_none>(right_val) && (op.value == "in" || op.value == "not in")) {
            // case: none in {'low': 1}
            // A null left operand is looked up like any other value.
            bool member = test_is_in();
            return bool_singleton(op.value == "in" ? member : !member);
        }
        throw std::runtime_error("Cannot perform operation on null values");
    }

    // Float operations
    if ((is_val<value_int>(left_val) || is_val<value_float>(left_val)) &&
        (is_val<value_int>(right_val) || is_val<value_float>(right_val))) {
        double a = left_val->as_float();
        double b = right_val->as_float();
        if (op.value == "+" || op.value == "-" || op.value == "*") {
            double res    = (op.value == "+") ? a + b : (op.value == "-") ? a - b : a * b;
            bool is_float = is_val<value_float>(left_val) || is_val<value_float>(right_val);
            if (is_float) {
                return mk_val<value_float>(res);
            } else {
                return mk_val<value_int>(static_cast<int64_t>(res));
            }
        } else if (op.value == "/") {
            return mk_val<value_float>(a / b);
        } else if (op.value == "%") {
            double rem    = std::fmod(a, b);
            bool is_float = is_val<value_float>(left_val) || is_val<value_float>(right_val);
            if (is_float) {
                return mk_val<value_float>(rem);
            } else {
                return mk_val<value_int>(static_cast<int64_t>(rem));
            }
        } else if (op.value == "<") {
            return bool_singleton(a < b);
        } else if (op.value == ">") {
            return bool_singleton(a > b);
        } else if (op.value == ">=") {
            return bool_singleton(a >= b);
        } else if (op.value == "<=") {
            return bool_singleton(a <= b);
        }
    }

    // Array operations
    if (is_val<value_array>(left_val) && is_val<value_array>(right_val)) {
        if (op.value == "+") {
            auto& left_arr  = left_val->as_array();
            auto& right_arr = right_val->as_array();
            auto result     = mk_val<value_array>();
            for (const auto& item : left_arr) { result->push_back(item); }
            for (const auto& item : right_arr) { result->push_back(item); }
            return result;
        }
    } else if (is_val<value_array>(right_val)) {
        // case: 1 in [0, 1, 2]
        bool member = test_is_in();
        if (op.value == "in") {
            return bool_singleton(member);
        } else if (op.value == "not in") {
            return bool_singleton(!member);
        }
    }

    // String concatenation with ~ and +
    if (is_val<value_string>(left_val) && is_val<value_string>(right_val) && op.value == "+") {
        string output = left_val->val_str;
        output.append(right_val->val_str);
        return mk_val<value_string>(std::move(output));
    }

    // Python-style string repetition
    // TODO: support array/tuple repetition (e.g., [1, 2] * 3 → [1, 2, 1, 2, 1, 2])
    if (op.value == "*" && ((is_val<value_string>(left_val) && is_val<value_int>(right_val)) ||
                            (is_val<value_int>(left_val) && is_val<value_string>(right_val)))) {
        const auto& str =
            is_val<value_string>(left_val) ? left_val->val_str : right_val->val_str;
        const int64_t repeat =
            is_val<value_int>(right_val) ? right_val->as_int() : left_val->as_int();
        auto res = mk_val<value_string>();
        if (repeat <= 0) { return res; }
        for (int64_t i = 0; i < repeat; ++i) {
            if (ctx.checkpoint) ctx.checkpoint();
            res->val_str.append(str);
        }
        return res;
    }

    // String membership
    if (is_val<value_string>(left_val) && is_val<value_string>(right_val)) {
        // case: "a" in "abc"
        bool member = test_is_in();
        if (op.value == "in") {
            return bool_singleton(member);
        } else if (op.value == "not in") {
            return bool_singleton(!member);
        }
    }

    // Value key in object
    if (is_val<value_object>(right_val) || is_val<value_loop>(right_val)) {
        // case: key in {key: value}
        bool member = test_is_in();
        if (op.value == "in") {
            return bool_singleton(member);
        } else if (op.value == "not in") {
            return bool_singleton(!member);
        }
    }

    throw std::runtime_error("Unknown operator \"" + op.value + "\" between " + left_val->type() +
                             " and " + right_val->type());
}

static value try_builtin_func(context& ctx, const std::string& name, value& input,
                              bool undef_on_missing = false) {
    (void)ctx;
    const auto& builtins = input->get_builtins();
    auto it              = builtins.find(name);
    if (it != builtins.end()) { return mk_val<value_func>(name, it->second, input); }
    if (undef_on_missing) { return mk_val<value_undefined>(name); }
    throw std::runtime_error("Unknown (built-in) filter '" + name + "' for type " + input->type());
}

static value apply_filter(value input, const statement_ptr& filter, context& ctx) {


    auto set_filter_alias = [](auto& filter_id) {
        if (filter_id == "count") {
            filter_id = "length";
        } else if (filter_id == "d") {
            filter_id = "default";
        } else if (filter_id == "e") {
            filter_id = "escape";
        } else if (filter_id == "trim") {
            filter_id = "strip";
        }
    };

    if (is_stmt<identifier>(filter)) {
        auto filter_id = cast_stmt<identifier>(filter)->val;

        set_filter_alias(filter_id);
        // TODO: Refactor filters so this coercion can be done automatically
        if (!input->is_undefined() && !is_val<value_string>(input) &&
            (filter_id == "capitalize" || filter_id == "lower" || filter_id == "replace" ||
             filter_id == "strip" || filter_id == "title" || filter_id == "upper" ||
             filter_id == "wordcount")) {
            input = mk_val<value_string>(input->as_string());
        }
        return try_builtin_func(ctx, filter_id, input)->invoke(func_args(ctx));

    } else if (is_stmt<call_expression>(filter)) {
        auto call = cast_stmt<call_expression>(filter);
        if (!is_stmt<identifier>(call->callee)) {
            throw std::runtime_error("Filter callee must be an identifier");
        }
        auto filter_id = cast_stmt<identifier>(call->callee)->val;

        set_filter_alias(filter_id);
        func_args args(ctx);
        for (const auto& arg_expr : call->args) { append_call_argument(args, arg_expr, ctx); }

        return try_builtin_func(ctx, filter_id, input)->invoke(args);

    } else {
        throw std::runtime_error("Invalid filter expression");
    }
}

value filter_expression::execute_impl(context& ctx) {
    return apply_filter(operand ? operand->execute(ctx) : val, filter, ctx);
}

value filter_statement::execute_impl(context& ctx) {
    return apply_filter(exec_statements(body, ctx), filter, ctx);
}

value test_expression::execute_impl(context& ctx) {
    // NOTE: "value is something" translates to function call "test_is_something(value)"
    const auto& builtins = global_builtins();

    std::string test_id;
    value input = operand->execute(ctx);

    func_args args(ctx);
    args.push_back(input);

    if (is_stmt<identifier>(test)) {
        test_id = cast_stmt<identifier>(test)->val;
    } else if (is_stmt<call_expression>(test)) {
        auto call = cast_stmt<call_expression>(test);
        if (!is_stmt<identifier>(call->callee)) {
            throw std::runtime_error("Test callee must be an identifier");
        }
        test_id = cast_stmt<identifier>(call->callee)->val;

        for (const auto& arg_expr : call->args) { append_call_argument(args, arg_expr, ctx); }

    } else {
        throw std::runtime_error("Invalid test expression");
    }

    const std::string test_name = "test_is_" + test_id;
    auto it                     = builtins.find(test_name);
    if (it == builtins.end()) { throw std::runtime_error("Unknown test '" + test_id + "'"); }



    auto res = it->second(args);

    if (negate) {
        return bool_singleton(!res->as_bool());
    } else {
        return res;
    }
}

value unary_expression::execute_impl(context& ctx) {
    value operand_val = argument->execute(ctx);

    if (op.value == "not") {
        return bool_singleton(!operand_val->as_bool());
    } else if (op.value == "-") {
        if (is_val<value_int>(operand_val)) {
            return mk_val<value_int>(-operand_val->as_int());
        } else if (is_val<value_float>(operand_val)) {
            return mk_val<value_float>(-operand_val->as_float());
        } else {
            throw std::runtime_error("Unary - operator requires numeric operand");
        }
    }

    throw std::runtime_error("Unknown unary operator '" + op.value + "'");
}

value if_statement::execute_impl(context& ctx) {
    auto out = mk_val<value_string>();
    const auto& branch = test->execute(ctx)->as_bool() ? body : alternate;
    for (auto& stmt : branch) { stmt->execute_into(ctx, out->val_str); }
    return out;
}

void if_statement::execute_into(context& ctx, string& out) {
    if (ctx.checkpoint) ctx.checkpoint();
    try {
        const auto& branch = test->execute(ctx)->as_bool() ? body : alternate;
        for (auto& stmt : branch) { stmt->execute_into(ctx, out); }
    } catch (const continue_statement::signal& /* ex */) {
        throw;
    } catch (const break_statement::signal& /* ex */) {
        throw;
    } catch (const rethrown_exception& /* ex */) {
        throw;
    } catch (const not_implemented_exception& /* ex */) { throw; } catch (const std::exception& e) {
        decorate_and_rethrow(*this, ctx, e);
    }
}

static void bind_loopvar(const statement_ptr& loopvar, const value& item, bool from_object,
                         context& target) {
    if (is_stmt<identifier>(loopvar)) {
        const auto& id = cast_stmt<identifier>(loopvar)->val;
        if (from_object) {
            target.set_val(id, item->as_array()[0]);
        } else {
            target.set_val(id, item);
        }
    } else if (is_stmt<tuple_literal>(loopvar)) {
        const auto* tuple = cast_stmt<tuple_literal>(loopvar);
        if (!is_val<value_array>(item)) {
            throw std::runtime_error("Cannot unpack non-iterable type: " + item->type());
        }
        const auto& c_arr = item->as_array();
        if (tuple->val.size() != c_arr.size()) {
            throw std::runtime_error(std::string("Too ") +
                                     (tuple->val.size() > c_arr.size() ? "few" : "many") +
                                     " items to unpack");
        }
        for (size_t j = 0; j < tuple->val.size(); ++j) {
            if (!is_stmt<identifier>(tuple->val[j])) {
                throw std::runtime_error("Cannot unpack non-identifier type: " +
                                         tuple->val[j]->type());
            }
            target.set_val(cast_stmt<identifier>(tuple->val[j])->val, c_arr[j]);
        }
    } else {
        throw std::runtime_error("Invalid loop variable(s): " + loopvar->type());
    }
}

static void run_for_loop(const for_statement& self, context& ctx, string& out) {
    context scope(ctx); // child scope for loop variables

    auto* select_expr = cast_stmt<select_expression>(const_cast<statement_ptr&>(self.iterable));
    statement* iter_expr = select_expr ? select_expr->lhs.get() : self.iterable.get();
    statement* test_expr = select_expr ? select_expr->test.get() : nullptr;

    value iterable_val = iter_expr->execute(scope);
    if (iterable_val->is_undefined()) { iterable_val = mk_val<value_array>(); }

    if (!is_val<value_array>(iterable_val) && !is_val<value_object>(iterable_val) &&
        !is_val<value_string>(iterable_val)) {
        throw std::runtime_error("Expected iterable or object type in for loop: got " +
                                 iterable_val->type());
    }

    const bool has_filter = (select_expr != nullptr && test_expr != nullptr);

    // Fast path 1: lazy range without `if` filter (O(1) memory, stops immediately on break).
    if (!has_filter && is_val<value_range>(iterable_val)) {
        const auto* rng  = cast_val<value_range>(iterable_val);
        const size_t len = rng->size();
        bool noIteration = true;
        if (len > 0) {
            auto loop_obj         = mk_val<value_loop>();
            loop_obj->length      = len;
            loop_obj->is_range    = true;
            loop_obj->range_start = rng->start;
            loop_obj->range_step  = rng->step;
            for (size_t i = 0; i < len; ++i) {
                if (ctx.checkpoint) ctx.checkpoint();
                if (scope.frame_captured()) {
                    loop_obj->snapshot_neighbors();
                    scope.reset_frame_vars();
                    loop_obj              = mk_val<value_loop>();
                    loop_obj->length      = len;
                    loop_obj->is_range    = true;
                    loop_obj->range_start = rng->start;
                    loop_obj->range_step  = rng->step;
                } else {
                    scope.reset_frame_vars();
                }
                loop_obj->index0 = i;
                scope.set_val("loop", loop_obj);
                bind_loopvar(self.loopvar, mk_val<value_int>(rng->elem(i)), false, scope);
                try {
                    for (const auto& stmt : self.body) { stmt->execute_into(scope, out); }
                } catch (const continue_statement::signal&) {
                    noIteration = false;
                    continue;
                } catch (const break_statement::signal&) {
                    noIteration = false;
                    break;
                }
                noIteration = false;
            }
            if (scope.frame_captured()) loop_obj->snapshot_neighbors();
        }
        if (noIteration) {
            for (const auto& stmt : self.default_block) { stmt->execute_into(ctx, out); }
        }
        return;
    }

    // Fast path 2: plain array without `if` filter (iterates backing vector directly).
    if (!has_filter && is_val<value_array>(iterable_val)) {
        const auto& arr  = iterable_val->as_array();
        const size_t len = arr.size();
        bool noIteration = true;
        if (len > 0) {
            auto loop_obj    = mk_val<value_loop>();
            loop_obj->length = len;
            loop_obj->items  = &arr;
            for (size_t i = 0; i < len; ++i) {
                if (ctx.checkpoint) ctx.checkpoint();
                if (scope.frame_captured()) {
                    loop_obj->snapshot_neighbors();
                    scope.reset_frame_vars();
                    loop_obj         = mk_val<value_loop>();
                    loop_obj->length = len;
                    loop_obj->items  = &arr;
                } else {
                    scope.reset_frame_vars();
                }
                loop_obj->index0 = i;
                scope.set_val("loop", loop_obj);
                bind_loopvar(self.loopvar, arr[i], false, scope);
                try {
                    for (const auto& stmt : self.body) { stmt->execute_into(scope, out); }
                } catch (const continue_statement::signal&) {
                    noIteration = false;
                    continue;
                } catch (const break_statement::signal&) {
                    noIteration = false;
                    break;
                }
                noIteration = false;
            }
            if (scope.frame_captured()) loop_obj->snapshot_neighbors();
        }
        if (noIteration) {
            for (const auto& stmt : self.default_block) { stmt->execute_into(ctx, out); }
        }
        return;
    }

    // General path: objects, strings, or `for ... if ...` filtered loops.
    const bool from_object = is_val<value_object>(iterable_val);
    std::vector<value> items;
    if (from_object) {
        const auto& obj = iterable_val->as_ordered_object();
        items.reserve(obj.size());
        for (const auto& p : obj) { items.push_back(mk_val<value_tuple>(p)); }
    } else if (is_val<value_string>(iterable_val)) {
        const auto str = iterable_val->as_string();
        for (const auto& ch : unicode::characters(str.str())) {
            if (ctx.checkpoint) ctx.checkpoint();
            items.push_back(mk_val<value_string>(str.cut_bytes(ch.begin, ch.end)));
        }
    } else {
        const auto& arr = iterable_val->as_array();
        items.assign(arr.begin(), arr.end());
    }

    std::vector<value> filtered_items;
    std::vector<value> loop_items; // exposed to loop.previtem / loop.nextitem
    if (has_filter) {
        context filter_scope(scope);
        for (size_t i = 0; i < items.size(); ++i) {
            if (ctx.checkpoint) ctx.checkpoint();
            filter_scope.reset_frame_vars();
            bind_loopvar(self.loopvar, items[i], from_object, filter_scope);
            if (!test_expr->execute(filter_scope)->as_bool()) { continue; }
            filtered_items.push_back(items[i]);
            loop_items.push_back(
                from_object && is_stmt<identifier>(self.loopvar) ? items[i]->as_array()[0] : items[i]);
        }
    } else {
        filtered_items = std::move(items);
        if (from_object && is_stmt<identifier>(self.loopvar)) {
            loop_items.reserve(filtered_items.size());
            for (const auto& it : filtered_items) loop_items.push_back(it->as_array()[0]);
        }
    }

    const std::vector<value>& exposed = loop_items.empty() ? filtered_items : loop_items;
    const size_t len                  = filtered_items.size();
    bool noIteration                  = true;
    if (len > 0) {
        auto loop_obj    = mk_val<value_loop>();
        loop_obj->length = len;
        loop_obj->items  = &exposed;
        for (size_t i = 0; i < len; ++i) {
            if (ctx.checkpoint) ctx.checkpoint();
            if (scope.frame_captured()) {
                loop_obj->snapshot_neighbors();
                scope.reset_frame_vars();
                loop_obj         = mk_val<value_loop>();
                loop_obj->length = len;
                loop_obj->items  = &exposed;
            } else {
                scope.reset_frame_vars();
            }
            loop_obj->index0 = i;
            scope.set_val("loop", loop_obj);
            bind_loopvar(self.loopvar, filtered_items[i], from_object, scope);
            try {
                for (const auto& stmt : self.body) { stmt->execute_into(scope, out); }
            } catch (const continue_statement::signal&) {
                noIteration = false;
                continue;
            } catch (const break_statement::signal&) {
                noIteration = false;
                break;
            }
            noIteration = false;
        }
        if (scope.frame_captured()) loop_obj->snapshot_neighbors();
    }

    if (noIteration) {
        for (const auto& stmt : self.default_block) { stmt->execute_into(ctx, out); }
    }
}

value for_statement::execute_impl(context& ctx) {
    auto out = mk_val<value_string>();
    run_for_loop(*this, ctx, out->val_str);
    return out;
}

void for_statement::execute_into(context& ctx, string& out) {
    if (ctx.checkpoint) ctx.checkpoint();
    try {
        run_for_loop(*this, ctx, out);
    } catch (const continue_statement::signal& /* ex */) {
        throw;
    } catch (const break_statement::signal& /* ex */) {
        throw;
    } catch (const rethrown_exception& /* ex */) {
        throw;
    } catch (const not_implemented_exception& /* ex */) { throw; } catch (const std::exception& e) {
        decorate_and_rethrow(*this, ctx, e);
    }
}

value set_statement::execute_impl(context& ctx) {
    auto rhs = val ? val->execute(ctx) : exec_statements(body, ctx);

    if (is_stmt<identifier>(assignee)) {
        // case: {% set my_var = value %}
        auto var_name = cast_stmt<identifier>(assignee)->val;
        ctx.set_val(var_name, rhs);

    } else if (is_stmt<tuple_literal>(assignee)) {
        // case: {% set a, b = value %}
        auto tuple = cast_stmt<tuple_literal>(assignee);
        if (!is_val<value_array>(rhs)) {
            throw std::runtime_error("Cannot unpack non-iterable type in set: " + rhs->type());
        }
        auto& arr = rhs->as_array();
        if (arr.size() != tuple->val.size()) {
            throw std::runtime_error(std::string("Too ") +
                                     (tuple->val.size() > arr.size() ? "few" : "many") +
                                     " items to unpack in set");
        }
        for (size_t i = 0; i < tuple->val.size(); ++i) {
            auto& elem = tuple->val[i];
            if (!is_stmt<identifier>(elem)) {
                throw std::runtime_error("Cannot unpack to non-identifier in set: " + elem->type());
            }
            auto var_name = cast_stmt<identifier>(elem)->val;
            ctx.set_val(var_name, arr[i]);
        }

    } else if (is_stmt<member_expression>(assignee)) {
        // case: {% set ns.my_var = value %}
        auto member = cast_stmt<member_expression>(assignee);
        if (member->computed) { throw std::runtime_error("Cannot assign to computed member"); }
        if (!is_stmt<identifier>(member->property)) {
            throw std::runtime_error("Cannot assign to member with non-identifier property");
        }
        auto prop_name = cast_stmt<identifier>(member->property)->val;

        value object = member->object->execute(ctx);
        if (!is_val<value_object>(object)) {
            throw std::runtime_error("Cannot assign to member of non-object");
        }
        auto obj_ptr = cast_val<value_object>(object);
        obj_ptr->insert(prop_name, rhs);

    } else {
        throw std::runtime_error("Invalid LHS inside assignment expression: " + assignee->type());
    }
    return undefined_singleton();
}

static void bind_parameters(const std::string& name, const statements& parameters,
                            const func_args& args, context& ctx) {
    std::vector<value> positional;
    std::map<std::string, value> named;
    for (const auto& input : args.get_args()) {
        if (is_val<value_kwarg>(input)) {
            const auto* keyword = cast_val<value_kwarg>(input);
            if (!named.emplace(keyword->key, keyword->val).second)
                throw std::runtime_error("duplicate macro argument: " + keyword->key);
        } else
            positional.push_back(input);
    }
    if (positional.size() > parameters.size())
        throw std::runtime_error("too many arguments to macro " + name);
    for (size_t i = 0; i < parameters.size(); ++i) {
        const auto* plain        = cast_stmt<identifier>(parameters[i]);
        const auto* with_default = cast_stmt<keyword_argument_expression>(parameters[i]);
        if (!plain && (!with_default || !is_stmt<identifier>(with_default->key))) {
            throw std::runtime_error("invalid parameter in macro " + name);
        }
        const auto key = plain ? plain->val : cast_stmt<identifier>(with_default->key)->val;
        value input;
        if (const auto it = named.find(key); it != named.end()) {
            if (i < positional.size()) throw std::runtime_error("duplicate macro argument: " + key);
            input = it->second;
            named.erase(it);
        } else if (i < positional.size())
            input = positional[i];
        else if (with_default)
            input = with_default->val->execute(ctx);
        else
            input = mk_val<value_undefined>(key);
        ctx.set_val(key, input);
    }
    if (!named.empty()) throw std::runtime_error("unknown macro argument: " + named.begin()->first);
}

value macro_statement::execute_impl(context& ctx) {
    if (!is_stmt<identifier>(this->name)) {
        throw std::runtime_error("Macro name must be an identifier");
    }
    std::string name = cast_stmt<identifier>(this->name)->val;

    const func_handler func = [this, name,
                               scope = ctx.capture_scope()](const func_args& args) -> value {
        context macro_ctx(args.ctx, scope);
        if (value caller = args.ctx.find_val("caller")) macro_ctx.set_val("caller", caller);

        bind_parameters(name, this->args, args, macro_ctx);

        // execute macro body
        auto res = exec_statements(this->body, macro_ctx);
        return res;
    };

    ctx.set_val(name, mk_val<value_func>(name, func));
    return undefined_singleton();
}

value call_statement::execute_impl(context& ctx) {
    auto call_expr = cast_stmt<call_expression>(this->call);
    if (!call_expr) { throw std::runtime_error("Call statement requires a valid call expression"); }

    value callee_val = call_expr->callee->execute(ctx);
    if (!is_val<value_func>(callee_val)) {
        throw std::runtime_error("Callee is not a function: got " + callee_val->type());
    }
    auto* callee_func = cast_val<value_func>(callee_val);

    const func_handler func = [this, scope = ctx.current_scope()](const func_args& args) -> value {
        context block_ctx(args.ctx, scope);

        bind_parameters("caller", this->caller_args, args, block_ctx);

        auto res = exec_statements(this->body, block_ctx);
        return res;
    };

    context call_ctx(ctx);
    call_ctx.set_val("caller", mk_val<value_func>("caller", func));

    func_args args(call_ctx);

    for (const auto& arg_expr : call_expr->args) {
        auto arg_val = arg_expr->execute(ctx);
        args.push_back(arg_val);
    }

    return callee_func->invoke(args);
}

value member_expression::execute_impl(context& ctx) {
    value object = this->object->execute(ctx);

    // Fast path for non-computed `obj.prop` attribute access (zero string/undefined allocs on hit).
    if (!this->computed && is_stmt<identifier>(this->property)) {
        const std::string& prop = cast_stmt<identifier>(this->property)->val;
        // Builtin methods take precedence over object keys (e.g. obj.items is method, obj['items'] is key).
        {
            const auto& builtins = object->get_builtins();
            if (const auto it = builtins.find(prop); it != builtins.end()) {
                return mk_val<value_func>(prop, it->second, object);
            }
        }
        if (object->is_undefined()) { return mk_val<value_undefined>("object_property"); }
        if (auto* obj = cast_val<value_object>(object)) {
            if (value* found = obj->find_str(prop)) return *found;
            return mk_val<value_undefined>("object_property");
        }
        if (auto* lp = cast_val<value_loop>(object)) {
            if (value found = lp->get_prop(prop)) return found;
            return mk_val<value_undefined>("object_property");
        }
        return mk_val<value_undefined>("object_property");
    }

    value property;
    if (this->computed) {
        // syntax: obj[expr]
        if (is_stmt<slice_expression>(this->property)) {
            auto s         = cast_stmt<slice_expression>(this->property);
            value step_val = s->step_expr ? s->step_expr->execute(ctx) : mk_val<value_int>(1);
            value start_val =
                s->start_expr ? s->start_expr->execute(ctx) : undefined_singleton();
            value stop_val = s->stop_expr ? s->stop_expr->execute(ctx) : undefined_singleton();

            // translate to function call: obj.slice(start, stop, step)
            auto slice_func = try_builtin_func(ctx, "slice", object);
            func_args args(ctx);
            args.push_back(start_val);
            args.push_back(stop_val);
            args.push_back(step_val);
            return slice_func->invoke(args);
        } else {
            property = this->property->execute(ctx);
        }
    } else if (is_stmt<integer_literal>(this->property)) {
        // syntax: obj.index
        property = mk_val<value_int>(cast_stmt<integer_literal>(this->property)->val);
        if (property->as_int() < 0) {
            throw std::runtime_error("Static member property cannot be negative");
        }
    } else {
        throw std::runtime_error("Static member property must be an identifier");
    }

    if (property->is_undefined() || is_val<value_undefined>(object)) {
        return mk_val<value_undefined>("object_property");
    }

    ensure_key_type_allowed(property);

    if (is_val<value_object>(object)) {
        value missing = mk_val<value_undefined>("object_property");
        value& found  = object->at(property, missing);
        if (!found->is_undefined()) return found;
        if (is_val<value_string>(property)) {
            return try_builtin_func(ctx, property->val_str.str(), object, true);
        }
        return missing;
    } else if (auto* lp = cast_val<value_loop>(object)) {
        if (is_val<value_string>(property)) {
            if (const auto view = property->val_str.single_view()) {
                if (value found = lp->get_prop(*view)) return found;
            } else if (value found = lp->get_prop(property->val_str.str())) {
                return found;
            }
        }
        return mk_val<value_undefined>("object_property");
    } else if (is_val<value_array>(object) || is_val<value_string>(object)) {
        if (is_val<value_int>(property)) {
            int64_t index = property->as_int();
            if (const auto* rng = cast_val<value_range>(object)) {
                const int64_t size = static_cast<int64_t>(rng->size());
                if (index < 0) index += size;
                if (index >= 0 && index < size) {
                    return mk_val<value_int>(rng->elem(static_cast<size_t>(index)));
                }
                return mk_val<value_undefined>("object_property");
            } else if (is_val<value_array>(object)) {
                const auto& arr = object->as_array();
                if (index < 0) { index += static_cast<int64_t>(arr.size()); }
                if (index >= 0 && index < static_cast<int64_t>(arr.size())) { return arr[index]; }
                return mk_val<value_undefined>("object_property");
            } else { // value_string
                if (auto ch = object->val_str.char_at(index)) {
                    return mk_val<value_string>(std::move(*ch));
                }
                return mk_val<value_undefined>("object_property");
            }
        } else if (is_val<value_string>(property)) {
            return try_builtin_func(ctx, property->val_str.str(), object, true);
        } else {
            throw std::runtime_error("Cannot access property with non-string/non-number: got " +
                                     property->type());
        }
    } else {
        if (!is_val<value_string>(property)) {
            throw std::runtime_error("Cannot access property with non-string: got " +
                                     property->type());
        }
        return try_builtin_func(ctx, property->val_str.str(), object, true);
    }
}

static void append_call_argument(func_args& args, const statement_ptr& arg_stmt, context& ctx) {
    if (is_stmt<mapping_spread_expression>(arg_stmt)) {
        const value mapping = cast_stmt<mapping_spread_expression>(arg_stmt)->argument->execute(ctx);
        if (!is_val<value_object>(mapping)) {
            throw std::runtime_error("Mapping unpack argument must be an object, got " +
                                     mapping->type());
        }
        for (const auto& item : mapping->as_ordered_object()) {
            if (!is_val<value_string>(item.first)) {
                throw std::runtime_error("Mapping unpack keys must be strings");
            }
            args.push_back(mk_val<value_kwarg>(item.first->as_string().str(), item.second));
        }
        return;
    }
    if (is_stmt<spread_expression>(arg_stmt)) {
        const value sequence = cast_stmt<spread_expression>(arg_stmt)->argument->execute(ctx);
        if (!is_val<value_array>(sequence)) {
            throw std::runtime_error("Unpack argument must be an array, got " + sequence->type());
        }
        for (const auto& item : sequence->as_array()) { args.push_back(item); }
        return;
    }
    args.push_back(arg_stmt->execute(ctx));
}

value call_expression::execute_impl(context& ctx) {
    // gather arguments
    func_args args(ctx);
    for (auto& arg_stmt : this->args) { append_call_argument(args, arg_stmt, ctx); }
    // execute callee
    value callee_val = callee->execute(ctx);
    if (!is_val<value_func>(callee_val)) {
        throw std::runtime_error("Callee is not a function: got " + callee_val->type());
    }
    auto* callee_func = cast_val<value_func>(callee_val);
    return callee_func->invoke(args);
}

value keyword_argument_expression::execute_impl(context& ctx) {
    if (!is_stmt<identifier>(key)) {
        throw std::runtime_error("Keyword argument key must be identifiers");
    }

    std::string k = cast_stmt<identifier>(key)->val;

    value v = val->execute(ctx);

    return mk_val<value_kwarg>(k, v);
}

std::string runtime::debug_dump_program(const program& prog, const std::string& src) {
    std::ostringstream oss;
    size_t lvl = 0;
    context ctx;
    ctx.src.reset(new std::string(src));

    auto indent = [](size_t lvl) -> std::string { return std::string(lvl * 2, ' '); };

    ctx.visitor = [&](bool is_leaf, statement* node, std::vector<visitor_pair> children) {
        oss << indent(lvl) << node->type() << ":\n";
        lvl++;
        if (is_leaf) {
            const auto& pos = node->pos;
            oss << indent(lvl) << "(leaf) at " << get_line_col(src, pos) << " in source:\n";
            std::string snippet = peak_source(src, pos);
            string_replace_all(snippet, "\n", "\n" + indent(lvl));
            oss << indent(lvl) << snippet << "\n";
        } else {
            for (auto& [label, children_vec] : children) {
                oss << indent(lvl) << label << ":\n";
                lvl++;
                if (children_vec.empty()) {
                    oss << indent(lvl) << "<empty>\n\n";
                } else {
                    for (auto* child : children_vec) {
                        if (!child) { continue; }
                        child->visit(ctx);
                    }
                }
                lvl--;
            }
        }
        lvl--;
    };

    for (const auto& stmt : prog.body) { stmt->visit(ctx); }

    return oss.str();
}

} // namespace jinja
