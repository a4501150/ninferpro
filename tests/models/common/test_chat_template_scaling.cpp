// Model-agnostic scaling and boundary regression tests for common::frontend::ChatTemplate
// (src/models/common/frontend/chat_template.cpp). Verifies that rendering, layout inspection,
// tag-to-message region resolution, containing_message lookup, static generation_prompt_begin
// skipping, and next_turn probing stay linear in message count for all model families.
#include "models/common/frontend/chat_template.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using infernix::ChatRole;
namespace cf = infernix::models::common::frontend;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct RoleTag {
    std::string_view text;
    ChatRole role;
};

constexpr std::array kRoleTags{
    RoleTag{"<|sys|>", ChatRole::System},
    RoleTag{"<|usr|>", ChatRole::User},
    RoleTag{"<|asst|>", ChatRole::Assistant},
    RoleTag{"<|obs|>", ChatRole::Tool},
};

cf::PromptLayout inspect_generic_layout(const infernix::text::TemplateOutput& output,
                                        std::span<const cf::Modality>) {
    cf::PromptLayout layout;
    std::array<std::size_t, kRoleTags.size()> next{};
    for (std::size_t i = 0; i < kRoleTags.size(); ++i) {
        next[i] = cf::find_template_marker(output, kRoleTags[i].text, 0);
    }
    auto find_next = [&](std::size_t begin) -> std::optional<std::pair<std::size_t, std::size_t>> {
        std::optional<std::pair<std::size_t, std::size_t>> best;
        for (std::size_t i = 0; i < kRoleTags.size(); ++i) {
            if (next[i] != std::string::npos && next[i] < begin) {
                next[i] = cf::find_template_marker(output, kRoleTags[i].text, begin);
            }
            if (next[i] != std::string::npos && (!best || next[i] < best->first)) {
                best = {next[i], i};
            }
        }
        return best;
    };

    const std::string_view source = output.text;
    for (auto cur = find_next(0); cur;) {
        const auto [pos, idx]    = *cur;
        const auto& marker       = kRoleTags[idx];
        const auto content_begin = pos + marker.text.size();
        const auto nxt           = find_next(content_begin);
        const bool closed        = nxt.has_value();
        const auto end           = closed ? nxt->first : source.size();
        layout.messages.push_back({marker.role, pos, content_begin, end, end, closed});
        if (marker.role == ChatRole::Assistant && !closed) {
            const auto body = source.substr(content_begin, end - content_begin);
            const bool opens =
                body.starts_with("<think>") && cf::template_bytes(output, content_begin, content_begin + 7);
            const auto close =
                opens ? cf::find_template_marker(output, "</think>", content_begin + 7, end)
                      : std::string::npos;
            layout.starts_in_reasoning = opens && close == std::string::npos;
        }
        cur = nxt;
    }
    return layout;
}

constexpr cf::ChatTemplateDialect kGenericDialect{
    .inspect_layout                 = &inspect_generic_layout,
    .tool_response_close            = "</resp>",
    .image_end_tag                  = "</img/>",
    .video_end_tag                  = "</vid/>",
    .stripped_continuation_fallback = false,
};

constexpr std::string_view kGenericTemplate =
    "{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}"
    "{%- set ns = namespace(last_user=-1) -%}"
    "{%- for m in messages -%}{%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 "
    "-%}{%- endif -%}{%- endfor -%}"
    "{%- for m in messages -%}"
    "  {%- if m.role == 'system' -%}<|sys|>{{ m.content }}"
    "  {%- elif m.role == 'user' -%}<|usr|>{{ m.content }}"
    "  {%- elif m.role == 'assistant' -%}<|asst|>"
    "    {%- if (not clear_thinking or loop.index0 > ns.last_user) and m.reasoning_content is "
    "string -%}<think>{{ m.reasoning_content }}</think>{%- else -%}<think></think>{%- endif -%}"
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
    "        <resp>{{ messages[k].content }}</resp>"
    "      {%- endfor -%}"
    "    {%- endif -%}"
    "  {%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|asst|><think>{%- endif -%}";

std::vector<cf::ChatMessage> make_tool_session(int turns, bool trailing_user) {
    std::vector<cf::ChatMessage> msgs;
    msgs.reserve(static_cast<std::size_t>(turns) * 2U + 3U);
    cf::ChatMessage sys;
    sys.role = ChatRole::System;
    sys.parts.push_back(cf::ChatPart::text_part(std::string(1000, 's')));
    msgs.push_back(std::move(sys));
    cf::ChatMessage usr;
    usr.role = ChatRole::User;
    usr.parts.push_back(cf::ChatPart::text_part("investigate"));
    msgs.push_back(std::move(usr));

    const std::string reasoning(256, 'r');
    const std::string tool_out(1500, 't');
    for (int i = 0; i < turns; ++i) {
        cf::ChatMessage asst;
        asst.role              = ChatRole::Assistant;
        asst.reasoning_content = reasoning;
        asst.parts.push_back(cf::ChatPart::text_part(""));
        asst.tool_calls.push_back(cf::ToolCall{
            .id             = "c_" + std::to_string(i),
            .name           = "inspect",
            .arguments_json = R"({"file":"a.cpp","line":)" + std::to_string(i) + "}",
        });
        msgs.push_back(std::move(asst));
        cf::ChatMessage tool;
        tool.role         = ChatRole::Tool;
        tool.tool_call_id = "c_" + std::to_string(i);
        tool.parts.push_back(cf::ChatPart::text_part(tool_out));
        msgs.push_back(std::move(tool));
    }
    if (trailing_user) {
        cf::ChatMessage next;
        next.role = ChatRole::User;
        next.parts.push_back(cf::ChatPart::text_part("continue"));
        msgs.push_back(std::move(next));
    }
    return msgs;
}

template <typename Fn>
double median_ms(Fn&& fn) {
    fn();
    std::array<double, 3> samples{};
    for (double& s : samples) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        s             = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[1];
}

} // namespace

int main() {
    try {
        const auto tpl = cf::ChatTemplate::resolve(kGenericTemplate, kGenericDialect, "generic.jinja");

        // Verify linear scaling for both tool-loop tails (next_turn probe active) and user tails.
        for (const bool trailing_user : {false, true}) {
            const auto small_msgs = make_tool_session(150, trailing_user);
            const auto large_msgs = make_tool_session(750, trailing_user);
            cf::ChatRenderOptions opts;
            opts.add_generation_prompt = true;

            cf::RenderedChat large_rendered;
            const double ms_small = median_ms([&] { (void)tpl.render(small_msgs, opts); });
            const double ms_large = median_ms([&] { large_rendered = tpl.render(large_msgs, opts); });
            const double ratio    = ms_large / std::max(ms_small, 1.0);

            constexpr std::string_view kOpener = "<|asst|><think>";
            const std::size_t expected_gen     = large_rendered.text.size() - kOpener.size();
            check(large_rendered.starts_in_reasoning && large_rendered.text.ends_with(kOpener),
                  "generic ChatTemplate lost trailing generation opener");
            check(large_rendered.rewrite_checkpoint.has_value() &&
                      large_rendered.rewrite_checkpoint->offset == expected_gen,
                  "generic ChatTemplate lost rewrite checkpoint at generation opener");
            check(large_rendered.message_boundaries.size() == large_msgs.size() + 1 &&
                      large_rendered.message_boundaries.back() == expected_gen,
                  "generic ChatTemplate lost final message boundary");
            // Every message boundary must be present and strictly monotonic.
            std::size_t prev = 0;
            for (std::size_t i = 1; i < large_rendered.message_boundaries.size(); ++i) {
                const auto b = large_rendered.message_boundaries[i];
                if (!b || *b <= prev) {
                    check(false, "non-monotonic or missing message boundary at index " +
                                     std::to_string(i));
                    break;
                }
                prev = *b;
            }
            const char* mode = trailing_user ? "user_turn" : "tool_loop";
            check(ms_large < 500.0,
                  std::string(mode) + " M=1502 exceeded 500 ms budget: " + std::to_string(ms_large) +
                      " ms");
            check(ratio < 12.0, std::string(mode) + " scaling looks quadratic (5x M gave " +
                                    std::to_string(ratio) + "x: " + std::to_string(ms_small) +
                                    " ms -> " + std::to_string(ms_large) + " ms)");
            std::cout << "chat_template_" << mode << ": M=" << small_msgs.size() << " " << ms_small
                      << " ms, M=" << large_msgs.size() << " " << ms_large << " ms (ratio " << ratio
                      << "x)\n";
        }

        // Verify next_turn probe still detects TurnClosure when clear_thinking=true rewrites history.
        {
            const auto msgs = make_tool_session(10, false);
            cf::ChatRenderOptions clearing;
            clearing.add_generation_prompt     = true;
            clearing.chat_template_kwargs_json = R"({"clear_thinking": true})";
            const auto out                     = tpl.render(msgs, clearing);
            const auto first_asst              = out.text.find("<|asst|>");
            check(first_asst != std::string::npos && out.rewrite_checkpoint.has_value() &&
                      out.rewrite_checkpoint->kind == cf::RewriteCheckpointKind::TurnClosure &&
                      out.rewrite_checkpoint->offset == first_asst,
                  "clear_thinking=true failed to detect TurnClosure via next_turn probe");
        }
    } catch (const std::exception& error) {
        std::cerr << "UNCAUGHT: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " ChatTemplate scaling check(s) failed\n";
        return 1;
    }
    std::cout << "chat template scaling checks passed\n";
    return 0;
}
