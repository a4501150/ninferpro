// The GLM-5.3-Flash prefix cache on the real converted artifact, through the public Engine
// (INFERNIX_GLM_ARTIFACT; without it the test skips, 77). Prompts of about 7,700 tokens prefill in
// 1,024-token calls, so their layer walk captures the ladder's taps in place. A request with
// prefix reuse off neither reads nor writes the cache: it is the cold reference on the same Engine.
//
// - Shared prefix: a prompt that leaves a cached one late resumes from a tap on the chunk grid and
//   generates its cold greedy tokens.
// - Exact repeat: the prompt-end snapshot regenerates the first token with no prefill, and the
//   continuation is the first run's.
// - Two requests resuming from the cache at once each give their cold tokens.
// - With INFERNIX_GLM_DRAFT: the same shared-prefix resume on a DFlash2 Engine (the taps carry the
//   drafter's context ring) whose Host tier holds only a few snapshots, so the first prompt's own
//   taps evict each other; the resumed prompt's tokens equal its cold drafting run's.

#include "infernix/engine.h"
#include "test_temp_path.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

constexpr std::uint32_t kTokens = 32;

infernix::RequestOptions greedy(bool reuse) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = kTokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return options;
}

std::mutex log_mutex;
int walk_spans = 0;

infernix::EngineOptions engine_options(const char* artifact) {
    infernix::EngineOptions options;
    options.artifact_path        = artifact;
    options.max_context          = 16384;
    options.max_concurrency      = 2;
    options.max_pending_requests = 4;
    options.prefill_chunk        = infernix::PolicyValue<std::uint32_t>::explicit_value(1024);
    options.kv_capacity          = infernix::KvCapacityPolicy::automatic();
    options.experts              = infernix::PolicyValue<std::string>::explicit_value("vram=40%,ram=60%"); // production's split (no SSD-only experts)
    options.diagnostic_observer.callback = [](const infernix::Diagnostic& d) {
        const bool walk = d.message.rfind("prefill layer walk:", 0) == 0;
        if (walk || d.level != infernix::DiagnosticLevel::Debug) {
            const std::lock_guard<std::mutex> lock(log_mutex);
            walk_spans += walk ? 1 : 0;
            std::printf("  [engine] %s\n", d.message.c_str());
        }
    };
    return options;
}

// A long user turn: numbered lines of words, then `question`.
infernix::PreparedPrompt prompt_of(infernix::Engine& engine, const std::string& question) {
    static const char* kWords[] = {"lighthouse", "harbor", "keeper", "lens",   "beam",
                                   "storm",      "coast",  "rock",   "signal", "night",
                                   "ship",       "tide",   "wave",   "fog"};
    std::string text;
    for (int line = 0; line < 760; ++line) {
        text += std::to_string(line) + ". ";
        for (int w = 0; w < 6; ++w) { text += std::string(kWords[(line * 7 + w * 3) % 14]) + " "; }
        text += "\n";
    }
    text += question;
    infernix::PromptInput input;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = text}}});
    return engine.prepare(std::move(input));
}

struct Run {
    Tokens tokens;
    std::uint32_t reused = 0, computed = 0;
};

Run run(infernix::Engine& engine, const std::string& question, bool reuse, const char* what) {
    const infernix::GenerationResult r =
        engine.generate(prompt_of(engine, question), greedy(reuse));
    std::printf("%s: %u reused, %u computed, prefill %.2f s\n", what, r.reused_prompt_tokens,
                r.computed_prefill_tokens, r.timings.prefill_seconds);
    return {r.generated_token_ids, r.reused_prompt_tokens, r.computed_prefill_tokens};
}

const std::string kFirst  = "Question: which word ends line 300? Answer in one word.";
const std::string kSecond = "Question: which word starts line 500? Answer in one word.";

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* artifact = std::getenv("INFERNIX_GLM_ARTIFACT");
    if (artifact == nullptr) {
        std::printf("SKIP: set INFERNIX_GLM_ARTIFACT\n");
        return 77;
    }
    const char* draft = std::getenv("INFERNIX_GLM_DRAFT");
    try {
        {
            infernix::Engine engine(engine_options(artifact));
            const Run cold = run(engine, kSecond, false, "second prompt, cold reference");
            check(cold.reused == 0 && cold.tokens.size() == kTokens,
                  "the cold reference prefills from the root");
            const Run a = run(engine, kFirst, true, "first prompt");
            check(a.reused == 0 && a.tokens.size() == kTokens,
                  "the first prompt prefills from the root");
            check(walk_spans > 0, "the long prompts prefill through the layer walk");

            const Run b = run(engine, kSecond, true, "second prompt, after the first");
            check(b.reused > 0 && b.reused % 1024 == 0,
                  "the second prompt resumes from a tap on the chunk grid");
            check(b.tokens == cold.tokens, "the resumed prompt generates its cold greedy tokens");

            const Run repeat = run(engine, kFirst, true, "first prompt, repeated");
            check(repeat.computed == 0, "an exact repeat prefills nothing");
            check(repeat.tokens == a.tokens, "an exact repeat generates the first run's tokens");

            infernix::GenerationHandle h1 = engine.submit(prompt_of(engine, kFirst), greedy(true));
            infernix::GenerationHandle h2 = engine.submit(prompt_of(engine, kSecond), greedy(true));
            const infernix::GenerationResult r1 = h1.wait(), r2 = h2.wait();
            check(r1.generated_token_ids == a.tokens && r2.generated_token_ids == cold.tokens,
                  "two cached prompts at once each generate their cold tokens");
        }
        if (draft != nullptr) {
            infernix::EngineOptions options  = engine_options(artifact);
            options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
            options.speculative.draft_model  = draft;
            options.speculative.draft_tokens = 7;
            // About three snapshot images: the first prompt's taps evict each other.
            options.context_cache.host_capacity =
                infernix::PolicyValue<std::size_t>::explicit_value(512ULL << 20);
            infernix::Engine engine(options);
            const Run cold = run(engine, kSecond, false, "drafting: second prompt, cold reference");
            const Run a    = run(engine, kFirst, true, "drafting: first prompt");
            check(a.reused == 0 && a.tokens.size() == kTokens,
                  "drafting: the first prompt prefills from the root");
            const Run b = run(engine, kSecond, true, "drafting: second prompt, after the first");
            check(b.reused > 0 && b.reused % 1024 == 0,
                  "drafting: the second prompt resumes on the chunk grid");
            check(b.tokens == cold.tokens,
                  "drafting: the resumed prompt generates its cold drafting tokens");

            // Regression: under a tight Host pool (~2-3 snapshots), several follow-up turns
            // capturing off-grid prompt-end snapshots plus an unrelated short prompt must not
            // supersede or evict the active chunk-grid tap (`b.reused`).
            for (int turn = 0; turn < 3; ++turn) {
                const Run t = run(engine,
                                  "Question " + std::to_string(turn) + ": reply in one word.",
                                  true, "drafting: follow-up turn");
                check(t.reused >= b.reused,
                      "drafting: follow-up turn keeps reusing the deepest chunk-grid tap");
            }
            {
                infernix::PromptInput noise;
                noise.messages.push_back(
                    {.role  = infernix::ChatRole::User,
                     .parts = {{.kind = infernix::MessagePartKind::Text,
                                .text = "Count from one to forty in words, separated by commas, "
                                        "and then stop immediately without adding extra text."}}});
                const auto nr = engine.generate(engine.prepare(std::move(noise)), greedy(true));
                check(nr.generated_token_ids.size() == kTokens,
                      "drafting: unrelated short prompt completes");
            }
            const Run after_noise =
                run(engine, "Question after noise: which word ends line 400?", true,
                    "drafting: follow-up after unrelated short prompt");
            check(after_noise.reused >= b.reused,
                  "drafting: active chunk-grid tap survives unrelated short prompt under Host pressure");
        }
        // Oversubscribed unified KV pool: max_context = 4096, max_concurrency = 4, explicit
        // kv_capacity = 4096 (64 pages shared across 4 lanes). Tests both incremental KV growth
        // with large requested_output_tokens and genuine KV saturation triggering pause + Replay.
        {
            infernix::EngineOptions options = engine_options(artifact);
            options.max_context             = 4096;
            options.max_concurrency         = 4;
            options.max_pending_requests    = 8;
            options.prefill_chunk = infernix::PolicyValue<std::uint32_t>::explicit_value(1024);
            options.kv_capacity   = infernix::KvCapacityPolicy::explicit_capacity(4096);
            options.kv_cache      = infernix::KvCacheStorage::Int8Group64;
            options.context_cache.host_capacity =
                infernix::PolicyValue<std::size_t>::explicit_value(512ULL << 20);
            infernix::Engine engine(options);

            // 1. Four concurrent requests whose combined prompt + requested_output_tokens exceeds
            //    the 4096-token pool; incremental reservation admits them without upfront stalls
            //    and grows KV pages across 64-token boundaries during decode.
            auto make_prompt = [&](int lines, const std::string& tag) {
                std::string text = tag + "\n";
                for (int i = 0; i < lines; ++i) {
                    text += "line " + std::to_string(i) + ": alpha beta gamma delta epsilon zeta eta theta.\n";
                }
                text += "Reply concisely.";
                infernix::PromptInput input;
                input.messages.push_back(
                    {.role  = infernix::ChatRole::User,
                     .parts = {{.kind = infernix::MessagePartKind::Text, .text = std::move(text)}}});
                return engine.prepare(std::move(input));
            };
            {
                std::vector<infernix::GenerationHandle> handles;
                for (int i = 0; i < 4; ++i) {
                    infernix::RequestOptions req = greedy(true);
                    req.execution.requested_output_tokens = 128;
                    handles.push_back(engine.submit(make_prompt(8, "inc-" + std::to_string(i)), req));
                }
                bool all_ok = true;
                for (auto& h : handles) {
                    const auto r = h.wait();
                    all_ok       = all_ok && r.generated_token_ids.size() == 128;
                }
                check(all_ok, "oversubscribed KV: four concurrent requests grow incrementally and complete");
            }

            // 2. Two distinct ~1840-token prompts (~29 pages each = 58 <= 64 pages, so both admit
            //    together) each generating 384 tokens (+6 pages each -> 70 > 64 pages): must
            //    trigger mid-decode preemption pause and Replay recovery and finish both cleanly.
            {
                auto p0 = make_prompt(130, "pause-alpha-0");
                auto p1 = make_prompt(130, "pause-beta-1");
                const auto p0_toks = p0.summary().prompt_tokens;
                const auto p1_toks = p1.summary().prompt_tokens;
                std::printf("oversubscribed pause prompts: %u + %u tokens in 4096-token pool\n",
                            p0_toks, p1_toks);
                check(p0_toks + p1_toks < 4096 && p0_toks + p1_toks + 768 > 4096,
                      "oversubscribed KV: both prompts fit initially and exceed pool during decode");
                infernix::RequestOptions req0 = greedy(true);
                req0.execution.requested_output_tokens = 384;
                infernix::RequestOptions req1 = greedy(true);
                req1.execution.requested_output_tokens   = 384;
                req1.execution.sampling.presence_penalty = 0.5F;
                auto h0 = engine.submit(std::move(p0), req0);
                auto h1 = engine.submit(std::move(p1), req1);
                const auto r0 = h0.wait();
                const auto r1 = h1.wait();
                const auto m  = engine.runtime_stats();
                std::printf("oversubscribed pause metrics: preemptions=%llu replay_restores=%llu "
                            "snapshot_restores=%llu replayed_tokens=%llu\n",
                            static_cast<unsigned long long>(m.preemptions),
                            static_cast<unsigned long long>(m.replay_restores),
                            static_cast<unsigned long long>(m.snapshot_restores),
                            static_cast<unsigned long long>(m.replayed_tokens));
                check(r0.generated_token_ids.size() == 384 && r1.generated_token_ids.size() == 384,
                      "oversubscribed KV: both requests complete after pause/replay");
                check(m.preemptions > 0 && (m.replay_restores > 0 || m.snapshot_restores > 0),
                      "oversubscribed KV: KV saturation triggered preemption and replay/snapshot restore");
            }
        }
        // Centralized 3-tier prefix cache: Disk-only write-through (host=0) + GPU idle-lane
        // residency, followed by RAM+Disk restart reload from the persistent Disk tier.
        {
            const std::filesystem::path disk_dir =
                infernix::test::unique_temp_path("glm5_next_prefix_disk");
            std::error_code ignored;
            std::filesystem::remove_all(disk_dir, ignored);
            Tokens first_tokens;
            Tokens second_cold_tokens;
            {
                infernix::EngineOptions options = engine_options(artifact);
                options.context_cache.host_capacity =
                    infernix::PolicyValue<std::size_t>::explicit_value(0);
                options.context_cache.hybrid.disk_directory = disk_dir;
                options.context_cache.hybrid.disk_capacity_bytes =
                    infernix::PolicyValue<std::uint64_t>::explicit_value(4ULL << 30);
                options.context_cache.hybrid.persistent_identity = "glm5-prefix-real-test";
                infernix::Engine engine(options);
                const auto disk = engine.load_summary().prefix_disk;
                check(disk.attached && disk.snapshots == 0,
                      "disk-only: new Disk tier attaches empty with host_capacity_bytes=0");
                const Run cold = run(engine, kSecond, false, "disk-only: second prompt cold");
                second_cold_tokens = cold.tokens;
                const Run first = run(engine, kFirst, true, "disk-only: first prompt");
                first_tokens = first.tokens;
                check(first.reused == 0 && first.tokens.size() == kTokens,
                      "disk-only: first prompt prefills from the root");

                // Chunk-grid tap is retained in the idle GPU lane (Tier 1); exact-only prompt-end
                // snapshot is written through to Disk (Tier 2).
                const Run second = run(engine, kSecond, true, "disk-only: second prompt");
                check(second.reused > 0 && second.reused % 1024 == 0 && second.tokens == second_cold_tokens,
                      "disk-only: second prompt resumes on the chunk grid with identical tokens");
                const Run repeat = run(engine, kFirst, true, "disk-only: repeat first prompt");
                const auto stats = engine.runtime_stats();
                std::printf("disk-only stats: writes=%llu images/%llu blocks, fetches=%llu, failures=%llu\n",
                            static_cast<unsigned long long>(stats.hybrid_disk_image_writes),
                            static_cast<unsigned long long>(stats.hybrid_disk_block_writes),
                            static_cast<unsigned long long>(stats.hybrid_disk_fetches),
                            static_cast<unsigned long long>(stats.hybrid_disk_failures));
                check(repeat.computed == 0 && repeat.tokens == first_tokens,
                      "disk-only: exact repeat prefills nothing and matches cold tokens");
                check(stats.hybrid_disk_image_writes > 0 && stats.hybrid_disk_fetches > 0 &&
                          stats.hybrid_disk_failures == 0,
                      "disk-only: snapshot wrote through to Disk and fetched back cleanly");
            }
            {
                infernix::EngineOptions options = engine_options(artifact);
                options.context_cache.host_capacity =
                    infernix::PolicyValue<std::size_t>::explicit_value(512ULL << 20);
                options.context_cache.hybrid.disk_directory = disk_dir;
                options.context_cache.hybrid.disk_capacity_bytes =
                    infernix::PolicyValue<std::uint64_t>::explicit_value(4ULL << 30);
                options.context_cache.hybrid.persistent_identity = "glm5-prefix-real-test";
                infernix::Engine engine(options);
                const auto disk = engine.load_summary().prefix_disk;
                std::printf("disk-restart rebuilt: snapshots=%llu blocks=%llu damaged=%d\n",
                            static_cast<unsigned long long>(disk.snapshots),
                            static_cast<unsigned long long>(disk.blocks), disk.damaged ? 1 : 0);
                check(disk.attached && disk.reset_reason.empty() && disk.snapshots > 0 && !disk.damaged,
                      "disk-restart: restarted RAM+Disk Engine rebuilds Disk catalog cleanly");
                const Run repeat = run(engine, kFirst, true, "disk-restart: repeat first prompt");
                const auto stats = engine.runtime_stats();
                check(repeat.computed == 0 && repeat.tokens == first_tokens && stats.hybrid_disk_fetches > 0,
                      "disk-restart: exact repeat fetches from Disk and reproduces cold tokens");
                const Run second = run(engine, kSecond, true, "disk-restart: repeat second prompt");
                check(second.computed == 0 && second.tokens == second_cold_tokens,
                      "disk-restart: second prompt exact repeat reproduces cold tokens from Disk");
                const std::string kThird = "Question: which word starts line 200? Answer in one word.";
                const Run third_cold = run(engine, kThird, false, "disk-restart: third prompt cold");
                const Run third      = run(engine, kThird, true, "disk-restart: third prompt");
                check(third.reused > 0 && third.reused % 1024 == 0 && third.tokens == third_cold.tokens,
                      "disk-restart: new shared prefix resumes on the chunk grid from Disk");
            }
            std::filesystem::remove_all(disk_dir, ignored);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "all checks passed\n" : "%d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
