// Model-agnostic scaling and performance regression tests for the first-party Jinja engine
// (src/text/jinja/). Guards against O(M^2) loop/range setup, O(len) front/back UTF-8 string
// indexing, whole-scope copies on macro calls, and redundant JSON deep copies on template probes.
#include "text/jinja.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Json  = nlohmann::ordered_json;
using infernix::text::JinjaTemplate;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

template <typename Fn>
double median_ms(Fn&& fn) {
    // One warmup call plus three timed runs; take the median to avoid single-sample jitter.
    fn();
    std::array<double, 3> samples{};
    for (double& sample : samples) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        sample        = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[1];
}

void test_range_early_break_scaling() {
    // Exercises `for j in range(i, items|length)` breaking after 1 iteration on every outer item:
    // eager range materialization or per-element scope copies would scale as O(M^2) (64x for 8x M).
    const JinjaTemplate tpl(
        "{%- set ns = namespace(hits=0) -%}"
        "{%- for m in items -%}"
        "  {%- set start = loop.index0 -%}"
        "  {%- set blk = namespace(end=start) -%}"
        "  {%- for j in range(start, items|length) -%}"
        "    {%- if items[j].kind == m.kind -%}"
        "      {%- set blk.end = j -%}"
        "    {%- else -%}"
        "      {%- break -%}"
        "    {%- endif -%}"
        "  {%- endfor -%}"
        "  {%- set ns.hits = ns.hits + (blk.end - start + 1) -%}"
        "{%- endfor -%}"
        "{{ ns.hits }}",
        "range-early-break-scaling");

    auto make_input = [](int count) {
        Json items = Json::array();
        for (int i = 0; i < count; ++i) {
            items.push_back(Json{{"kind", (i & 1) == 0 ? "a" : "b"}});
        }
        return Json{{"items", std::move(items)}};
    };

    const auto ctx_small = tpl.prepare_context(make_input(250));
    const auto ctx_large = tpl.prepare_context(make_input(2000));

    std::string out_small, out_large;
    const double ms_small = median_ms([&] { out_small = tpl.render(ctx_small).text; });
    const double ms_large = median_ms([&] { out_large = tpl.render(ctx_large).text; });
    const double ratio    = ms_large / std::max(ms_small, 0.5);

    check(out_small == "250" && out_large == "2000",
          "range_early_break output mismatch: small=" + out_small + " large=" + out_large);
    check(ms_large < 500.0,
          "range_early_break(M=2000) exceeded 500 ms budget: " + std::to_string(ms_large) + " ms");
    check(ratio < 25.0, "range_early_break scaling looks quadratic (8x M gave " +
                            std::to_string(ratio) + "x time: " + std::to_string(ms_small) +
                            " ms -> " + std::to_string(ms_large) + " ms)");
    std::cout << "range_early_break: M=250 " << ms_small << " ms, M=2000 " << ms_large
              << " ms (ratio " << ratio << "x)\n";
}

void test_string_boundary_indexing_scaling() {
    // Exercises s.0 and s[-1] on large UTF-8 strings (e.g. tool output type checks).
    // O(1) char_at keeps cost independent of string length; full UTF-8 decoding would scale 16x.
    const JinjaTemplate tpl(
        "{%- macro edge(s) -%}{{ s.0 }}{{ s[-1] }}{%- endmacro -%}"
        "{%- for i in range(iters) -%}"
        "  {%- if edge(text) == '北🌏' -%}1{%- endif -%}"
        "{%- endfor -%}",
        "string-boundary-indexing");

    auto make_text = [](std::size_t bytes) {
        std::string s = "北";
        s.append(bytes, 'x');
        s += "🌏";
        return s;
    };

    const auto ctx_small =
        tpl.prepare_context(Json{{"iters", 2000}, {"text", make_text(8 * 1024)}});
    const auto ctx_large =
        tpl.prepare_context(Json{{"iters", 2000}, {"text", make_text(128 * 1024)}});

    std::string out_small, out_large;
    const double ms_small = median_ms([&] { out_small = tpl.render(ctx_small).text; });
    const double ms_large = median_ms([&] { out_large = tpl.render(ctx_large).text; });
    const double ratio    = ms_large / std::max(ms_small, 0.5);

    check(out_small.size() == 2000 && out_large.size() == 2000,
          "string_boundary_indexing output mismatch");
    check(ms_large < 150.0, "string_boundary_indexing(128 KB x 2000) exceeded 150 ms budget: " +
                                std::to_string(ms_large) + " ms");
    check(ratio < 4.0, "string_boundary_indexing scaled with string length (16x len gave " +
                           std::to_string(ratio) + "x time: " + std::to_string(ms_small) +
                           " ms -> " + std::to_string(ms_large) + " ms)");
    std::cout << "string_boundary_indexing: 8KB " << ms_small << " ms, 128KB " << ms_large
              << " ms (ratio " << ratio << "x)\n";
}

void test_macro_lexical_scope_scaling() {
    // 50 bindings in outer scope + nested macro calls inside a 2,000-iteration loop.
    // Whole-env copying on scope entry would multiply cost by outer variable count.
    std::string preamble;
    for (int v = 0; v < 50; ++v) {
        preamble += "{%- set var_" + std::to_string(v) + " = " + std::to_string(v) + " -%}";
    }
    const JinjaTemplate tpl(
        preamble +
            "{%- macro inner(x) -%}{{ x.id }}{%- endmacro -%}"
            "{%- macro outer(x) -%}[{{ inner(x) }}]{%- endmacro -%}"
            "{%- for item in items -%}{{ outer(item) }}{%- endfor -%}",
        "macro-scope-scaling");

    auto make_input = [](int count) {
        Json items = Json::array();
        for (int i = 0; i < count; ++i) items.push_back(Json{{"id", i}});
        return Json{{"items", std::move(items)}};
    };

    const auto ctx_small = tpl.prepare_context(make_input(250));
    const auto ctx_large = tpl.prepare_context(make_input(2000));

    std::size_t len_small = 0, len_large = 0;
    const double ms_small = median_ms([&] { len_small = tpl.render(ctx_small).text.size(); });
    const double ms_large = median_ms([&] { len_large = tpl.render(ctx_large).text.size(); });
    const double ratio    = ms_large / std::max(ms_small, 0.5);

    check(len_small > 0 && len_large > len_small, "macro_scope output empty");
    check(ms_large < 300.0,
          "macro_scope(N=2000) exceeded 300 ms budget: " + std::to_string(ms_large) + " ms");
    check(ratio < 25.0, "macro_scope scaling looks superlinear (8x N gave " +
                            std::to_string(ratio) + "x time: " + std::to_string(ms_small) +
                            " ms -> " + std::to_string(ms_large) + " ms)");
    std::cout << "macro_lexical_scope: N=250 " << ms_small << " ms, N=2000 " << ms_large
              << " ms (ratio " << ratio << "x)\n";
}

void test_tool_conversation_scaling() {
    // Realistic model-agnostic multi-turn agentic template combining all failure modes:
    // range()+break tool-block scan, m.content.0 check, macros, tojson, trailing generation guard,
    // and PreparedTemplateContext probe reuse.
    const JinjaTemplate tpl(
        "{%- macro id_of(o) -%}{%- if o.tool_call_id -%}{{ o.tool_call_id }}{%- elif o.id -%}{{ "
        "o.id }}{%- endif -%}{%- endmacro -%}"
        "{%- macro is_list_out(m) -%}{%- if m.content and m.content.0.output is defined -%}1{%- "
        "endif -%}{%- endmacro -%}"
        "{%- set ns = namespace(last_user=-1) -%}"
        "{%- for m in messages -%}{%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 "
        "-%}{%- endif -%}{%- endfor -%}"
        "{%- for m in messages -%}"
        "  {%- if m.role == 'system' -%}<|sys|>{{ m.content }}"
        "  {%- elif m.role == 'user' -%}<|usr|>{{ m.content }}"
        "  {%- elif m.role == 'assistant' -%}<|asst|>"
        "    {%- if m.reasoning_content is string -%}<think>{{ m.reasoning_content }}</think>{%- "
        "else -%}<think></think>{%- endif -%}"
        "    {%- if m.content.strip() -%}{{ m.content.strip() }}{%- endif -%}"
        "    {%- if m.tool_calls -%}{%- for tc in m.tool_calls -%}<call>{{ tc.function.name }}:{{ "
        "tc.function.arguments|tojson }}</call>{%- endfor -%}{%- endif -%}"
        "  {%- elif m.role == 'tool' -%}"
        "    {%- if loop.first or messages[loop.index0 - 1].role != 'tool' -%}"
        "      <|obs|>{%- set start = loop.index0 -%}{%- set blk = namespace(end=start) -%}"
        "      {%- for j in range(start, messages|length) -%}"
        "        {%- if messages[j].role == 'tool' -%}{%- set blk.end = j -%}{%- else -%}{%- break "
        "-%}{%- endif -%}"
        "      {%- endfor -%}"
        "      {%- for k in range(start, blk.end + 1) -%}"
        "        {%- set tm = messages[k] -%}"
        "        {%- if not is_list_out(tm) and id_of(tm) -%}<resp>{{ tm.content }}</resp>{%- "
        "endif -%}"
        "      {%- endfor -%}"
        "    {%- endif -%}"
        "  {%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|asst|><think>{%- endif -%}",
        "tool-conversation-scaling");

    auto make_conversation = [](int turns) {
        Json msgs = Json::array();
        msgs.push_back(Json{{"role", "system"}, {"content", std::string(1000, 's')}});
        msgs.push_back(Json{{"role", "user"}, {"content", "solve the task"}});
        const std::string thought(256, 'r');
        const std::string output(1500, 'o');
        for (int i = 0; i < turns; ++i) {
            msgs.push_back(Json{
                {"role", "assistant"},
                {"reasoning_content", thought},
                {"content", ""},
                {"tool_calls",
                 Json::array({Json{{"id", "call_" + std::to_string(i)},
                                   {"type", "function"},
                                   {"function",
                                    {{"name", "read_file"},
                                     {"arguments", {{"path", "/src/f.cpp"}, {"line", i}}}}}}})},
            });
            msgs.push_back(Json{
                {"role", "tool"},
                {"tool_call_id", "call_" + std::to_string(i)},
                {"content", output},
            });
        }
        return Json{{"messages", std::move(msgs)}, {"add_generation_prompt", true}};
    };

    // 150 turns = 302 messages; 750 turns = 1,502 messages (5x scale; quadratic would be 25x).
    const Json small_json = make_conversation(150);
    const Json large_json = make_conversation(750);

    std::size_t gen_offset_large = 0;
    const double ms_small        = median_ms([&] {
        const auto prep = tpl.prepare_context(small_json);
        const auto out  = tpl.render(prep);
        const auto next = tpl.render(
            prep.with_array_appended("messages", Json{{"role", "user"}, {"content", ""}}, true)
                .with_override("add_generation_prompt", false, false));
        check(out.generation_prompt_begin.has_value() &&
                  next.text.size() > *out.generation_prompt_begin,
              "small conversation probe failed");
    });
    const double ms_large = median_ms([&] {
        const auto prep = tpl.prepare_context(large_json);
        const auto out  = tpl.render(prep);
        const auto next = tpl.render(
            prep.with_array_appended("messages", Json{{"role", "user"}, {"content", ""}}, true)
                .with_override("add_generation_prompt", false, false));
        gen_offset_large = out.generation_prompt_begin.value_or(0);
        check(out.generation_prompt_begin.has_value() &&
                  std::string_view(next.text).substr(0, gen_offset_large) ==
                      std::string_view(out.text).substr(0, gen_offset_large),
              "large conversation prefix/probe mismatch");
    });

    // Cross-check the static generation_prompt_begin proof against a direct no-gen render.
    Json large_no_gen                     = large_json;
    large_no_gen["add_generation_prompt"] = false;
    const auto direct_no_gen              = tpl.render(large_no_gen);
    check(gen_offset_large == direct_no_gen.text.size(),
          "static generation_prompt_begin disagreed with add_generation_prompt=false render");

    const double ratio = ms_large / std::max(ms_small, 1.0);
    check(ms_large < 500.0, "tool_conversation(1502 msgs + probe) exceeded 500 ms budget: " +
                                std::to_string(ms_large) + " ms");
    check(ratio < 12.0, "tool_conversation scaling looks quadratic (5x M gave " +
                            std::to_string(ratio) + "x time: " + std::to_string(ms_small) +
                            " ms -> " + std::to_string(ms_large) + " ms)");
    std::cout << "tool_conversation: M=302 " << ms_small << " ms, M=1502 " << ms_large
              << " ms (ratio " << ratio << "x)\n";
}

} // namespace

int main() {
    try {
        test_range_early_break_scaling();
        test_string_boundary_indexing_scaling();
        test_macro_lexical_scope_scaling();
        test_tool_conversation_scaling();
    } catch (const std::exception& error) {
        std::cerr << "UNCAUGHT: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " scaling check(s) failed\n";
        return 1;
    }
    std::cout << "jinja scaling checks passed\n";
    return 0;
}
