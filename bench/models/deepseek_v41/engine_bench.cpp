// The in-process speed check between T1 and T3 (AGENTS.md "Iteration tiers") for DeepSeek-V4.1:
// the public Engine on the real EXL3 artifact and Engram volume with production's options
// (configs/DeepSeek-V4.1-Flash-2.5bpw.toml), running C concurrent chat requests of N output tokens
// with unique prefixes so the prefix cache does not hide prefill. One warm-up set, then --repeat
// sets. Reads INFERNIX_DEEPSEEK_ARTIFACT (and optional INFERNIX_DEEPSEEK_ENGRAM).
//
//   infernix_deepseek_v41_engine_bench [--concurrency C] [--tokens N] [--repeat R]
//       [--experts SPEC] [--prefill-chunk N] [--temperature T]
//       [--cpu-expert-workers N] [--cpu-expert-jobs N] [--cpu-pcie-share SPEC]
//       [--route-trace FILE] [--profile]

#include "infernix/engine.h"

#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kMaxConcurrency = 8;

infernix::EngineOptions production_options(const char* artifact, const char* engram,
                                           std::uint32_t lanes, const std::string& experts,
                                           std::uint32_t prefill_chunk,
                                           const std::string& route_trace,
                                           std::optional<std::uint32_t> cpu_workers,
                                           std::optional<std::uint32_t> cpu_jobs,
                                           const std::string& cpu_pcie_share) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (engram != nullptr && *engram != '\0') { options.ngram_volume_path = engram; }
    options.kv_cache                          = infernix::KvCacheStorage::Int8Group64;
    options.max_context                       = 262144;
    options.kv_capacity                       = 524288;
    options.prefill_chunk                     = prefill_chunk;
    options.prefill_chunk_beside_decode       = 256;
    options.max_concurrency                   = lanes;
    options.max_pending_requests              = 2 * lanes;
    if (!experts.empty()) { options.experts = experts; }
    options.route_trace_path = route_trace;
    if (cpu_workers) { options.cpu_expert_workers = *cpu_workers; }
    if (cpu_jobs) { options.cpu_expert_jobs = *cpu_jobs; }
    options.cpu_pcie_share                    = !cpu_pcie_share.empty() ? cpu_pcie_share : "0";
    options.context_cache.enabled             = true;
    options.context_cache.host_capacity_bytes = 8192ULL << 20;
    return options;
}

infernix::PreparedPrompt chat_prompt(infernix::Engine& engine, const std::string& text) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = text});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return engine.prepare(std::move(input));
}

infernix::RequestOptions request(std::uint32_t tokens, float temperature, std::uint64_t seed) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = temperature;
    if (temperature > 0.0F) {
        options.execution.sampling.top_p = 0.95F;
        options.execution.sampling.seed  = seed;
    }
    return options;
}

struct SetResult {
    double seconds = 0.0, tokens_per_second = 0.0;
    std::uint64_t tokens = 0, decode_hits = 0, decode_routed = 0;
};

SetResult run_set(infernix::Engine& engine, std::uint32_t concurrency, std::uint32_t tokens,
                  float temperature, std::mt19937_64& rng, const char* tag) {
    std::vector<infernix::PreparedPrompt> prompts;
    for (std::uint32_t i = 0; i < concurrency; ++i) {
        char nonce[17];
        std::snprintf(nonce, sizeof nonce, "%08llx",
                      static_cast<unsigned long long>(rng() & 0xFFFFFFFFULL));
        prompts.push_back(chat_prompt(
            engine, "[bench-" + std::string(tag) + "-c" + std::to_string(concurrency) + "-" +
                        std::to_string(i) + "-" + nonce +
                        "] Write a detailed technical essay of at least 800 words on distributed "
                        "systems topic " +
                        std::to_string(i) +
                        ": consensus, replication, partitioning and failure handling."));
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<infernix::GenerationHandle> handles;
    for (auto& prompt : prompts) {
        handles.push_back(engine.submit(std::move(prompt), request(tokens, temperature, rng())));
    }
    SetResult out;
    for (auto& handle : handles) {
        const infernix::GenerationResult r = handle.wait();
        out.tokens += r.generated_token_ids.size();
        if (r.expert_cache) {
            out.decode_hits   = std::max(out.decode_hits, r.expert_cache->decode_hits);
            out.decode_routed = std::max(out.decode_routed, r.expert_cache->decode_routed);
        }
    }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out.tokens_per_second = static_cast<double>(out.tokens) / out.seconds;
    return out;
}

void print_set(const char* what, const SetResult& r) {
    std::printf("  %-8s %7.1f tok/s  %5llu tokens in %.2f s  hit %.1f%%\n", what,
                r.tokens_per_second, static_cast<unsigned long long>(r.tokens), r.seconds,
                r.decode_routed
                    ? 100.0 * static_cast<double>(r.decode_hits) / static_cast<double>(r.decode_routed)
                    : 0.0);
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("INFERNIX_DEEPSEEK_ARTIFACT");
    const char* engram   = std::getenv("INFERNIX_DEEPSEEK_ENGRAM");
    if (artifact == nullptr || *artifact == '\0') {
        std::fprintf(stderr, "INFERNIX_DEEPSEEK_ARTIFACT must be set\n");
        return 2;
    }
    std::uint32_t concurrency = 6, tokens = 256, repeat = 3, prefill_chunk = 1024;
    float temperature   = 0.0F;
    std::string experts = "vram=50%,ram=50%";
    std::string route_trace;
    std::optional<std::uint32_t> cpu_workers = 0, cpu_jobs = 0;
    std::string cpu_pcie_share = "0";
    bool profile               = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--profile") {
            profile = true;
            continue;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s needs a value\n", arg.c_str());
            return 2;
        }
        if (arg == "--experts") {
            experts = argv[++i];
            continue;
        }
        if (arg == "--route-trace") {
            route_trace = argv[++i];
            continue;
        }
        if (arg == "--cpu-pcie-share") {
            cpu_pcie_share = argv[++i];
            if (cpu_pcie_share == "auto") { cpu_pcie_share.clear(); }
            continue;
        }
        if (arg == "--cpu-expert-workers") {
            const std::string v = argv[++i];
            if (v == "auto") { cpu_workers.reset(); }
            else { cpu_workers = static_cast<std::uint32_t>(std::stoul(v)); }
            continue;
        }
        if (arg == "--cpu-expert-jobs") {
            const std::string v = argv[++i];
            if (v == "auto") { cpu_jobs.reset(); }
            else { cpu_jobs = static_cast<std::uint32_t>(std::stoul(v)); }
            continue;
        }
        if (arg == "--temperature") {
            temperature = std::stof(argv[++i]);
            continue;
        }
        const auto value = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        if (arg == "--concurrency") {
            concurrency = value;
        } else if (arg == "--tokens") {
            tokens = value;
        } else if (arg == "--repeat") {
            repeat = value;
        } else if (arg == "--prefill-chunk") {
            prefill_chunk = value;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    if (concurrency < 1 || concurrency > kMaxConcurrency || tokens < 1 || repeat < 1) {
        std::fprintf(stderr, "--concurrency 1..8, --tokens and --repeat at least 1\n");
        return 2;
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        infernix::Engine engine(production_options(artifact, engram, concurrency, experts,
                                                   prefill_chunk, route_trace, cpu_workers,
                                                   cpu_jobs, cpu_pcie_share));
        std::printf("engine started in %.1f s; %u concurrent requests of %u tokens; experts %s; "
                    "temperature %g\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                    concurrency, tokens, experts.c_str(), static_cast<double>(temperature));
        std::mt19937_64 rng(std::random_device{}());
        print_set("warm-up", run_set(engine, concurrency, tokens, temperature, rng, "warm"));
        std::vector<double> speeds;
        if (profile && cudaProfilerStart() != cudaSuccess) {
            throw std::runtime_error("cudaProfilerStart failed");
        }
        for (std::uint32_t r = 0; r < repeat; ++r) {
            const SetResult set = run_set(engine, concurrency, tokens, temperature, rng, "set");
            print_set(("set " + std::to_string(r + 1)).c_str(), set);
            speeds.push_back(set.tokens_per_second);
        }
        if (profile) { cudaProfilerStop(); }
        std::sort(speeds.begin(), speeds.end());
        std::printf("aggregate: median %.1f tok/s, range %.1f-%.1f (%u sets)\n",
                    speeds[speeds.size() / 2], speeds.front(), speeds.back(), repeat);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
