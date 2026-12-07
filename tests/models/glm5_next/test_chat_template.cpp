// Renders representative conversations through the glm5_next chat template and compares the
// output against a Python jinja2 oracle (chat_template_oracle.json, generated from the same
// template source with the transformers JSON conventions). Covers the reasoning-effort
// preamble, thinking preservation and clearing, tool declarations, tool calls with object
// arguments, tool responses in their sorted and tolerant forms, and assistant continuation.
// Tool outputs are text here: the engine's ChatMessage carries no structured tool output.
#include "models/glm5_next/frontend/chat_template.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fi = infernix::models::glm5_next::frontend;
using infernix::ChatRole;
using infernix::PromptContinuationMode;
using infernix::ReasoningEffort;
using Json = nlohmann::ordered_json;

int failures = 0;

void check(bool ok, const std::string& message) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

std::string read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::invalid_argument("cannot read " + path); }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

fi::ChatMessage message_from_json(const Json& value) {
    fi::ChatMessage message;
    const std::string role = value.at("role").get<std::string>();
    if (role == "system") {
        message.role = ChatRole::System;
    } else if (role == "user") {
        message.role = ChatRole::User;
    } else if (role == "assistant") {
        message.role = ChatRole::Assistant;
    } else {
        message.role = ChatRole::Tool;
    }
    message.parts.push_back(fi::ChatPart::text_part(value.at("content").get<std::string>()));
    if (value.contains("reasoning_content")) {
        message.reasoning_content = value.at("reasoning_content").get<std::string>();
    }
    if (value.contains("tool_call_id")) {
        message.tool_call_id = value.at("tool_call_id").get<std::string>();
    }
    if (value.contains("tool_calls")) {
        for (const auto& call : value.at("tool_calls")) {
            message.tool_calls.push_back(fi::ToolCall{
                .id             = call.at("id").get<std::string>(),
                .name           = call.at("function").at("name").get<std::string>(),
                .arguments_json = call.at("function").at("arguments").dump(),
            });
        }
    }
    return message;
}

fi::ChatRenderOptions options_from_json(const Json& value) {
    fi::ChatRenderOptions options;
    options.add_generation_prompt = value.value("add_generation_prompt", false);
    if (value.value("continue_final_message", false)) {
        options.continuation = PromptContinuationMode::ContinueFinalAssistant;
    }
    if (value.contains("reasoning_effort")) {
        const std::string name = value.at("reasoning_effort").get<std::string>();
        if (name == "low") {
            options.reasoning_effort = ReasoningEffort::Low;
        } else if (name == "high") {
            options.reasoning_effort = ReasoningEffort::High;
        } else if (name == "medium") {
            options.reasoning_effort = ReasoningEffort::Medium;
        } else if (name == "max") {
            options.reasoning_effort = ReasoningEffort::Max;
        }
    }
    // The template reads clear_thinking from its context; the product passes it as a chat
    // template keyword argument.
    if (value.contains("clear_thinking")) {
        options.chat_template_kwargs_json = Json{{"clear_thinking", value.at("clear_thinking")}}.dump();
    }
    if (value.contains("tools")) {
        for (const auto& tool : value.at("tools")) { options.tool_jsons.push_back(tool.dump()); }
    }
    return options;
}

} // namespace

int main() {
    const std::string source =
        read_file(INFERNIX_SOURCE_DIR "/tests/models/glm5_next/chat_template.jinja");
    const Json fixture =
        Json::parse(read_file(INFERNIX_SOURCE_DIR "/tests/models/glm5_next/chat_template_oracle.json"));
    const Json special_tokens{{"eos_token", "\n"}, {"pad_token", "\n"}};
    const auto compiled = fi::CompiledChatTemplate::resolve(source, "chat_template.jinja", special_tokens);

    for (const auto& item : fixture.at("cases")) {
        std::vector<fi::ChatMessage> messages;
        for (const auto& entry : item.at("messages")) {
            messages.push_back(message_from_json(entry));
        }
        const auto rendered = compiled.render(messages, options_from_json(item.at("options")));
        const std::string expected = item.at("text").get<std::string>();
        check(rendered.text == expected,
              item.value("name", "") + ": rendered text differs; expected " +
                  Json(expected).dump() + " got " + Json(rendered.text).dump());
        check(rendered.starts_in_reasoning == expected.ends_with("<think>"),
              item.value("name", "") + ": reasoning start state differs");
        if (item.contains("continuation_content")) {
            check(rendered.continuation_content ==
                      item.at("continuation_content").get<std::string>(),
                  item.value("name", "") + ": continuation content differs");
        }
    }

    // Regression check for large agentic tool-call sessions (matching ~1,467-message contexts):
    // must scale linearly and produce exact generation/message boundaries without O(M^2) blowup.
    {
        std::vector<fi::ChatMessage> large;
        large.reserve(1468);
        fi::ChatMessage sys;
        sys.role = ChatRole::System;
        sys.parts.push_back(fi::ChatPart::text_part(std::string(1200, 's')));
        large.push_back(std::move(sys));
        fi::ChatMessage usr;
        usr.role = ChatRole::User;
        usr.parts.push_back(fi::ChatPart::text_part("investigate the repo"));
        large.push_back(std::move(usr));
        const std::string reasoning(300, 'r');
        const std::string tool_body(1600, 't');
        for (int i = 0; i < 732; ++i) {
            fi::ChatMessage asst;
            asst.role              = ChatRole::Assistant;
            asst.reasoning_content = reasoning;
            asst.parts.push_back(fi::ChatPart::text_part(""));
            asst.tool_calls.push_back(fi::ToolCall{
                .id             = "call_" + std::to_string(i),
                .name           = "read_file",
                .arguments_json = R"({"path":"/src/file.cpp","offset":)" + std::to_string(i) + "}",
            });
            large.push_back(std::move(asst));
            fi::ChatMessage tool;
            tool.role         = ChatRole::Tool;
            tool.tool_call_id = "call_" + std::to_string(i);
            tool.parts.push_back(fi::ChatPart::text_part(tool_body));
            large.push_back(std::move(tool));
        }
        fi::ChatRenderOptions opts;
        opts.add_generation_prompt = true;
        opts.reasoning_effort      = ReasoningEffort::High;
        for (int k = 0; k < 17; ++k) {
            opts.tool_jsons.push_back(
                R"({"type":"function","function":{"name":"tool_)" + std::to_string(k) +
                R"(","description":"desc","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}})");
        }
        const auto t0              = std::chrono::steady_clock::now();
        const auto tool_loop_out   = compiled.render(large, opts);
        const auto t1              = std::chrono::steady_clock::now();
        const double tool_loop_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
        check(tool_loop_out.starts_in_reasoning && tool_loop_out.text.ends_with("<|assistant|><think>"),
              "large tool-loop render lost trailing generation opener");
        check(tool_loop_out.rewrite_checkpoint.has_value() &&
                  tool_loop_out.rewrite_checkpoint->offset ==
                      tool_loop_out.text.size() - std::string_view("<|assistant|><think>").size(),
              "large tool-loop render lost rewrite checkpoint at generation opener");
        check(tool_loop_out.message_boundaries.size() == large.size() + 1 &&
                  tool_loop_out.message_boundaries.back() ==
                      tool_loop_out.text.size() - std::string_view("<|assistant|><think>").size(),
              "large tool-loop render lost final message boundary");
        check(tool_loop_ms < 2000.0,
              "large 1,466-message tool-loop render regressed to quadratic latency (" +
                  std::to_string(tool_loop_ms) + " ms)");

        fi::ChatMessage next_user;
        next_user.role = ChatRole::User;
        next_user.parts.push_back(fi::ChatPart::text_part("continue"));
        large.push_back(std::move(next_user));
        const auto t2             = std::chrono::steady_clock::now();
        const auto user_turn_out  = compiled.render(large, opts);
        const auto t3             = std::chrono::steady_clock::now();
        const double user_turn_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        check(user_turn_out.starts_in_reasoning && user_turn_out.text.ends_with("<|assistant|><think>"),
              "large user-turn render lost trailing generation opener");
        check(user_turn_ms < 2000.0,
              "large 1,467-message user-turn render regressed to quadratic latency (" +
                  std::to_string(user_turn_ms) + " ms)");
        std::cout << "large GLM-5.3-Flash render: tool_loop=" << tool_loop_ms
                  << " ms, user_turn=" << user_turn_ms << " ms\n";
    }

    if (failures == 0) {
        std::cout << "chat template oracle passed\n";
        return 0;
    }
    std::cout << failures << " failures\n";
    return 1;
}
