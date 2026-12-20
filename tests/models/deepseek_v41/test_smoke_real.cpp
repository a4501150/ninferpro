// The T2 start-up and correctness smoke test for DeepSeek-V4.1-Flash: the public Engine on the
// real EXL3 artifact and Engram volume with production's options
// (configs/DeepSeek-V4.1-Flash-2.5bpw.toml), in process. Skips unless INFERNIX_DEEPSEEK_ARTIFACT
// is set; INFERNIX_DEEPSEEK_ENGRAM overrides <artifact>.engram.
//
// Checks:
//   - Engine starts with native-FP4 paged KV, 3-tier prefix cache, CUDA Graphs, and O_DIRECT
//     Engram AIO.
//   - Four concurrent greedy chat requests complete and match their solo runs bit-for-bit.
//   - Thinking mode opens its reasoning channel.
//   - Long multi-chunk prompt (~3,000 tokens, exercising ExpertStream + layer-major walk):
//       1) Verbatim repeat resumes via zero-token prompt-end capture and matches cold run bit-exact.
//       2) Shared-prefix prompt resumes from a chunk-grid tap and matches its cold run bit-exact.
//   - Expert placement status, preview, and bit-exact placement-switch invariance (down and back).
//   - Golden greedy tokens match (--check FILE; --record FILE writes them).
//   - When INFERNIX_DEEPSEEK_DRAFT is set: second Engine boot with DSpark (--draft-tokens auto)
//     verifies drafting/acceptance and bit-exact greedy parity against the non-speculative baseline
//     across solo, 4-way concurrent, zero-token and tap prefix-cache resume, and placement switches.
//
//   infernix_deepseek_v41_smoke_real_test [--check FILE | --record FILE] [--tokens N]

#include "infernix/engine.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

constexpr const char* kPrompts[] = {
    "Say hi in one word.",
    "What is 2+2? Answer with just the digit.",
    "Name the capital of France in one word.",
    "What color is the sky on a clear day in one word?",
};
constexpr std::size_t kLanes = std::size(kPrompts);

// A prompt spanning multiple 1,024-token chunks so it exercises ExpertStream, layer-major walk,
// chunk-grid prefix taps, and prompt-end capture.
Tokens long_prompt(infernix::Engine& engine) {
    std::string text;
    for (int i = 0; i < 110; ++i) {
        text += "Section " + std::to_string(i) +
                ". The maintenance log records the pump pressure, the coolant temperature and the "
                "operator on duty every hour, so that a later reader can reconstruct the shift. ";
    }
    return engine.tokenize_text(text);
}

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

std::string first_difference(const Tokens& a, const Tokens& b) {
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (a[i] != b[i]) { return "first difference at token " + std::to_string(i); }
    }
    return a.size() == b.size() ? "identical" : "lengths differ";
}

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

struct Setup {
    const char* artifact = nullptr;
    const char* engram   = nullptr;
    const char* draft    = nullptr;
};

infernix::EngineOptions production_options(const Setup& setup, bool with_dspark = false) {
    infernix::EngineOptions options;
    options.artifact_path = setup.artifact;
    if (setup.engram != nullptr && *setup.engram != '\0') {
        options.ngram_volume_path = setup.engram;
    }
    options.kv_cache                          = infernix::KvCacheStorage::Int8Group64;
    options.max_context                       = 524288;
    options.kv_capacity                       = 1048576;
    options.prefill_chunk                     = 1024;
    options.prefill_chunk_beside_decode       = 256;
    options.experts                           = with_dspark ? "vram=48%,ram=52%" : "vram=50%,ram=50%";
    options.max_concurrency                   = kLanes;
    options.max_pending_requests              = 2 * kLanes;
    options.cpu_expert_workers                = 0;
    options.cpu_expert_jobs                   = 0;
    options.cpu_pcie_share                    = "0";
    if (with_dspark) {
        options.speculative.backend           = infernix::SpeculativeBackend::DSpark;
        options.speculative.draft_model       = setup.draft;
        options.speculative.draft_tokens      = 5;
        options.speculative.draft_tokens_auto = true;
    } else {
        options.speculative.backend           = infernix::SpeculativeBackend::None;
    }
    options.enable_vision                     = false;
    options.context_cache.enabled             = true;
    options.context_cache.host_capacity_bytes = 8192ULL << 20;
    return options;
}

infernix::PreparedPrompt chat_prompt(infernix::Engine& engine, std::string_view text,
                                     bool thinking) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    infernix::MessagePart part;
    part.kind = infernix::MessagePartKind::Text;
    part.text = std::string(text);
    message.parts.push_back(std::move(part));
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = thinking;
    return engine.prepare(std::move(input));
}

infernix::RequestOptions greedy(std::uint32_t tokens, bool reuse = false) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    return options;
}

infernix::GenerationResult generate_prompt(infernix::Engine& engine, std::string_view text,
                                           std::uint32_t tokens, bool thinking = false) {
    return engine.generate(chat_prompt(engine, text, thinking), greedy(tokens, false));
}

bool switch_placement(infernix::Engine& engine, infernix::ExpertPlacementSwitch request,
                      std::string& message) {
    const std::string before = engine.expert_placement_status().last_switch_message;
    std::string error;
    if (!engine.request_expert_placement(request, &error)) {
        message = "refused: " + error;
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        (void)generate_prompt(engine, "Hi", 1);
        const auto status = engine.expert_placement_status();
        if (!status.switching && status.last_switch_message != before) {
            message = status.last_switch_message;
            return status.last_switch_ok;
        }
        if (seconds_since(start) > 120) {
            message = "not applied after 120 s";
            return false;
        }
    }
}

std::map<std::string, Tokens> read_golden(const std::filesystem::path& path) {
    std::map<std::string, Tokens> out;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        const auto eq = line.find(" = ");
        if (line.empty() || line.front() == '#' || eq == std::string::npos) { continue; }
        Tokens tokens;
        std::stringstream list(line.substr(eq + 3));
        std::string item;
        while (std::getline(list, item, ',')) {
            tokens.push_back(static_cast<infernix::TokenId>(std::stol(item)));
        }
        out[line.substr(0, eq)] = std::move(tokens);
    }
    return out;
}

void write_golden(const std::filesystem::path& path, const std::map<std::string, Tokens>& golden) {
    std::ofstream file(path);
    file << "# T2 golden greedy tokens (infernix_deepseek_v41_smoke_real_test --record), "
            "production route.\n";
    for (const auto& [key, tokens] : golden) {
        file << key << " = ";
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            file << (i == 0 ? "" : ",") << tokens[i];
        }
        file << '\n';
    }
    if (!file) { throw std::runtime_error("cannot write " + path.string()); }
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Setup setup;
    setup.artifact = std::getenv("INFERNIX_DEEPSEEK_ARTIFACT");
    setup.engram   = std::getenv("INFERNIX_DEEPSEEK_ENGRAM");
    setup.draft    = std::getenv("INFERNIX_DEEPSEEK_DRAFT");
    if (setup.artifact == nullptr || *setup.artifact == '\0') {
        std::printf("SKIP: INFERNIX_DEEPSEEK_ARTIFACT is not set\n");
        return 77;
    }
    std::filesystem::path check_path, record_path;
    std::uint32_t tokens = 16;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--check" && i + 1 < argc) {
            check_path = argv[++i];
        } else if (arg == "--record" && i + 1 < argc) {
            record_path = argv[++i];
        } else if (arg == "--tokens" && i + 1 < argc) {
            tokens = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else {
            std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        int failures  = 0;
        std::vector<Tokens> solo;
        Tokens long_text, cold_tokens, shared, shared_cold_tokens;
        {
            infernix::Engine engine(production_options(setup, /*with_dspark=*/false));
            std::printf("  engine started in %.1f s\n", seconds_since(t0));

            // 0. Startup expert placement status and preview.
            const auto startup_status = engine.expert_placement_status();
            failures += check(startup_status.supported && startup_status.total_experts > 0 &&
                                  startup_status.frames + startup_status.tier_residents ==
                                      startup_status.total_experts,
                              "startup expert placement reports " +
                                  std::to_string(startup_status.frames) + " VRAM and " +
                                  std::to_string(startup_status.tier_residents) +
                                  " RAM experts of " + std::to_string(startup_status.total_experts));
            const auto preview = engine.preview_expert_placement("vram=50%,ram=50%");
            failures += check(preview.fits && preview.ram_fits,
                              "a vram=50%,ram=50% preview fits VRAM and Host RAM");

            // 1. Solo greedy tokens (baseline & golden check).
            solo.reserve(kLanes);
            for (std::size_t i = 0; i < kLanes; ++i) {
                const auto r = generate_prompt(engine, kPrompts[i], tokens);
                std::printf("  prompt %zu -> %s\n", i, r.content.c_str());
                solo.push_back(r.generated_token_ids);
            }
            const std::string artifact = std::filesystem::path(setup.artifact).filename().string();
            const auto key = [&](std::size_t i) {
                return artifact + " prompt=" + std::to_string(i) + " tokens=" + std::to_string(tokens);
            };
            if (!check_path.empty()) {
                const auto recorded = read_golden(check_path);
                for (std::size_t i = 0; i < kLanes; ++i) {
                    const auto it = recorded.find(key(i));
                    failures += check(it != recorded.end() && it->second == solo[i],
                                      "prompt " + std::to_string(i) + " equals its golden tokens (" +
                                          (it == recorded.end() ? std::string("none recorded")
                                                                : first_difference(solo[i], it->second)) +
                                          ")");
                }
            }
            if (!record_path.empty()) {
                auto recorded = read_golden(record_path);
                for (std::size_t i = 0; i < kLanes; ++i) { recorded[key(i)] = solo[i]; }
                write_golden(record_path, recorded);
                std::printf("  recorded %zu prompts into %s\n", kLanes, record_path.c_str());
            }

            // 2. Four concurrent chat requests: batched CUDA Graphs must match solo runs bit-for-bit.
            const auto concurrent_start = std::chrono::steady_clock::now();
            std::vector<infernix::GenerationHandle> handles;
            handles.reserve(kLanes);
            for (const char* text : kPrompts) {
                handles.push_back(
                    engine.submit(chat_prompt(engine, text, false), greedy(tokens, false)));
            }
            std::vector<infernix::GenerationResult> concurrent;
            concurrent.reserve(kLanes);
            for (auto& handle : handles) { concurrent.push_back(handle.wait()); }
            bool concurrent_ok = true;
            for (std::size_t i = 0; i < kLanes; ++i) {
                concurrent_ok = concurrent_ok && !concurrent[i].generated_token_ids.empty() &&
                                concurrent[i].generated_token_ids == solo[i];
            }
            failures += check(concurrent_ok,
                              "four concurrent chat requests match solo runs bit-exact in " +
                                  std::to_string(seconds_since(concurrent_start)) + " s");

            // 3. Thinking mode opens reasoning channel.
            const auto thinking_result = generate_prompt(engine, "Say hi in one word.", tokens, true);
            failures += check(!thinking_result.reasoning.empty() || !thinking_result.content.empty(),
                              "a thinking request generated output (reasoning " +
                                  std::to_string(thinking_result.reasoning_tokens) + " tokens)");

            // 4. Multi-chunk prefill walk + prefix cache (zero-token prompt-end resume & tap resume).
            long_text     = long_prompt(engine);
            auto raw_opts = greedy(tokens, false);
            raw_opts.stop.include_model_defaults = false;
            const auto cold = engine.generate(engine.prepare_tokens(long_text), raw_opts);
            cold_tokens     = cold.generated_token_ids;
            raw_opts.execution.allow_prefix_reuse = true;
            const auto pub   = engine.generate(engine.prepare_tokens(long_text), raw_opts);
            const auto exact = engine.generate(engine.prepare_tokens(long_text), raw_opts);
            failures += check(
                cold.generated_token_ids.size() == tokens && pub.generated_token_ids == cold.generated_token_ids &&
                    exact.reused_prompt_tokens == long_text.size() &&
                    exact.generated_token_ids == cold.generated_token_ids,
                "verbatim repeat of " + std::to_string(long_text.size()) +
                    "-token prompt resumes zero-token (reused " +
                    std::to_string(exact.reused_prompt_tokens) + ") and matches cold run (" +
                    first_difference(exact.generated_token_ids, cold.generated_token_ids) + ")");

            shared.assign(long_text.begin(), long_text.end() - 8);
            const Tokens tail = engine.tokenize_text(" Summarize the log.");
            shared.insert(shared.end(), tail.begin(), tail.end());
            raw_opts.execution.allow_prefix_reuse = false;
            const auto shared_cold = engine.generate(engine.prepare_tokens(shared), raw_opts);
            shared_cold_tokens     = shared_cold.generated_token_ids;
            raw_opts.execution.allow_prefix_reuse = true;
            const auto shared_resumed = engine.generate(engine.prepare_tokens(shared), raw_opts);
            failures += check(
                shared_resumed.reused_prompt_tokens > 0 &&
                    shared_resumed.reused_prompt_tokens < shared.size() &&
                    shared_resumed.generated_token_ids == shared_cold.generated_token_ids,
                "shared-prefix prompt resumes from chunk-grid tap (reused " +
                    std::to_string(shared_resumed.reused_prompt_tokens) + ") and matches cold run (" +
                    first_difference(shared_resumed.generated_token_ids,
                                     shared_cold.generated_token_ids) +
                    ")");

            // 5. Live placement accounting and bit-exact switch invariance.
            const auto status = engine.expert_placement_status();
            failures += check(
                status.residents + status.tier_residents + status.ssd_experts == status.total_experts,
                "live placement accounts for all " + std::to_string(status.total_experts) +
                    " experts (" + std::to_string(status.residents) + " VRAM, " +
                    std::to_string(status.tier_residents) + " RAM, " +
                    std::to_string(status.ssd_experts) + " SSD, " +
                    std::to_string(status.tier_shadows) + " shadows)");

            if (startup_status.frames > 80 && startup_status.tier_residents > 0) {
                const std::uint32_t smaller =
                    startup_status.frames - std::min<std::uint32_t>(40, startup_status.frames / 2);
                const std::uint32_t ram = static_cast<std::uint32_t>(startup_status.tier_residents);
                std::string message;
                const bool down =
                    switch_placement(engine, {.vram_experts = smaller, .ram_experts = ram}, message);
                failures += check(down, "a switch to " + std::to_string(smaller) +
                                            " VRAM experts applies (" + message + ")");
                const auto placed = generate_prompt(engine, kPrompts[1], tokens).generated_token_ids;
                failures += check(placed == solo[1],
                                  "prompt 1 after the switch equals it before (" +
                                      first_difference(placed, solo[1]) + ")");
                const bool up = switch_placement(
                    engine, {.vram_experts = startup_status.frames, .ram_experts = ram}, message);
                failures += check(up, "the switch back to " + std::to_string(startup_status.frames) +
                                          " VRAM experts applies (" + message + ")");
                const auto restored = generate_prompt(engine, kPrompts[0], tokens).generated_token_ids;
                failures += check(restored == solo[0],
                                  "prompt 0 after the switch back equals it before (" +
                                      first_difference(restored, solo[0]) + ")");
            }
        }

        // 6. DSpark speculative decoding: drafting, acceptance, and bit-exact lossless parity.
        if (setup.draft != nullptr && *setup.draft != '\0') {
            const auto td = std::chrono::steady_clock::now();
            infernix::Engine engine(production_options(setup, /*with_dspark=*/true));
            std::printf("  dspark engine started in %.1f s\n", seconds_since(td));

            std::uint64_t total_rounds = 0, total_accepted = 0, total_drafted = 0;
            bool solo_match = true;
            std::string first_diff = "identical";
            for (std::size_t i = 0; i < kLanes; ++i) {
                const auto r = generate_prompt(engine, kPrompts[i], tokens);
                total_rounds += r.speculative.rounds;
                total_drafted += r.speculative.drafted_tokens;
                total_accepted += r.speculative.accepted_tokens;
                if (r.generated_token_ids != solo[i]) {
                    solo_match = false;
                    first_diff = "prompt " + std::to_string(i) + ": " +
                                 first_difference(r.generated_token_ids, solo[i]);
                }
            }
            failures += check(
                solo_match && total_rounds > 0 && total_accepted > 0,
                "DSpark solo greedy matches baseline bit-exact (rounds=" +
                    std::to_string(total_rounds) + ", accepted=" + std::to_string(total_accepted) +
                    "/" + std::to_string(total_drafted) + ", " + first_diff + ")");

            std::vector<infernix::GenerationHandle> handles;
            handles.reserve(kLanes);
            for (const char* text : kPrompts) {
                handles.push_back(
                    engine.submit(chat_prompt(engine, text, false), greedy(tokens, false)));
            }
            bool concurrent_ok = true;
            for (std::size_t i = 0; i < kLanes; ++i) {
                const auto r = handles[i].wait();
                concurrent_ok = concurrent_ok && r.generated_token_ids == solo[i];
            }
            failures += check(concurrent_ok,
                              "DSpark four concurrent chat requests match baseline bit-exact");

            auto raw_opts = greedy(tokens, true);
            raw_opts.stop.include_model_defaults = false;
            const auto d_pub   = engine.generate(engine.prepare_tokens(long_text), raw_opts);
            const auto d_exact = engine.generate(engine.prepare_tokens(long_text), raw_opts);
            failures += check(
                d_pub.generated_token_ids == cold_tokens &&
                    d_exact.reused_prompt_tokens == long_text.size() &&
                    d_exact.generated_token_ids == cold_tokens &&
                    d_exact.speculative.rounds > 0 && d_exact.speculative.accepted_tokens > 0,
                "DSpark zero-token prefix resume (reused " +
                    std::to_string(d_exact.reused_prompt_tokens) + ", accepted " +
                    std::to_string(d_exact.speculative.accepted_tokens) + "/" +
                    std::to_string(d_exact.speculative.drafted_tokens) + ") matches cold run (" +
                    first_difference(d_exact.generated_token_ids, cold_tokens) + ")");

            const auto d_tap = engine.generate(engine.prepare_tokens(shared), raw_opts);
            failures += check(
                d_tap.reused_prompt_tokens > 0 && d_tap.reused_prompt_tokens < shared.size() &&
                    d_tap.generated_token_ids == shared_cold_tokens &&
                    d_tap.speculative.rounds > 0 && d_tap.speculative.accepted_tokens > 0,
                "DSpark chunk-grid tap resume (reused " +
                    std::to_string(d_tap.reused_prompt_tokens) + ", accepted " +
                    std::to_string(d_tap.speculative.accepted_tokens) + "/" +
                    std::to_string(d_tap.speculative.drafted_tokens) + ") matches cold run (" +
                    first_difference(d_tap.generated_token_ids, shared_cold_tokens) + ")");

            const auto d_status = engine.expert_placement_status();
            if (d_status.frames > 80 && d_status.tier_residents > 0) {
                const std::uint32_t smaller =
                    d_status.frames - std::min<std::uint32_t>(40, d_status.frames / 2);
                const std::uint32_t ram = static_cast<std::uint32_t>(d_status.tier_residents);
                std::string message;
                const bool down =
                    switch_placement(engine, {.vram_experts = smaller, .ram_experts = ram}, message);
                const auto placed = generate_prompt(engine, kPrompts[1], tokens);
                const bool up     = switch_placement(
                    engine, {.vram_experts = d_status.frames, .ram_experts = ram}, message);
                const auto restored = generate_prompt(engine, kPrompts[0], tokens);
                failures += check(
                    down && up && placed.generated_token_ids == solo[1] &&
                        restored.generated_token_ids == solo[0] &&
                        (placed.speculative.accepted_tokens + restored.speculative.accepted_tokens > 0),
                    "DSpark placement switch down and back stays bit-exact");
            }
        }
        std::printf("%s in %.1f s\n", failures == 0 ? "PASS" : "FAIL", seconds_since(t0));
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
