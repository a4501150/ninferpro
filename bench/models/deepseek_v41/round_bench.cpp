// The T1 round harness for DeepSeek-V4.1-Flash (AGENTS.md "Iteration tiers",
// docs/maintainer/round-bench.md): decode rounds of a chosen shape on the real EXL3 artifact and
// Engram volume through the production Program and its CUDA Graphs, without the Engine or server.
//
// DeepSeek-V4.1's routed EXL3 experts (158.8 GiB) span VRAM frames and pinned Host RAM, so this
// harness builds the family's instance with production's options (`--experts`, CPU-served misses,
// O_DIRECT Engram volume, native-FP4 paged KV), prefills each row's context, then times whole
// rounds (`Program::decode` and `Program::commit`).
//
//   infernix_deepseek_v41_round_bench [--artifact PATH] [--engram PATH] [--shape RxW[,RxW...]]
//       [--context N] [--prefill-chunk N] [--rounds N] [--warm N] [--experts SPEC]
//       [--cpu-expert-workers N] [--cpu-expert-jobs N] [--cpu-pcie-share SPEC]
//       [--no-cuda-graph] [--check FILE | --record FILE] [--determinism N | --replays N]
//       [--report FILE] [--profile]

#include "core/device.h"
#include "infernix/types.h"
#include "models/deepseek_v41/instance.h"
#include "models/registry.h"
#include "runtime/engine/engine_options.h"

#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
namespace ds = infernix::models::deepseek_v41;

namespace {

struct Shape {
    std::uint32_t rows = 1, width = 1;

    [[nodiscard]] std::string name() const {
        return std::to_string(rows) + "x" + std::to_string(width);
    }
};

struct Settings {
    std::filesystem::path artifact =
        std::filesystem::path(std::getenv("HOME") ? std::getenv("HOME") : "") /
        "models/infernix/DeepSeek-V4.1-Flash-2.5bpw.infernix";
    std::filesystem::path engram;
    std::vector<Shape> shapes{{1, 1}, {2, 1}, {4, 1}, {6, 1}};
    std::uint32_t context = 1024, chunk = 1024, rounds = 64, warm = 16, determinism = 2;
    std::string experts = "vram=50%,ram=50%";
    std::optional<std::uint32_t> cpu_workers = 0, cpu_jobs = 0;
    std::string cpu_pcie_share = "0";
    bool cuda_graph            = true;
    bool no_fork               = false;
    std::filesystem::path check, record, report;
    bool profile = false;
};

std::vector<Shape> parse_shapes(const std::string& text) {
    std::vector<Shape> out;
    std::stringstream list(text);
    std::string item;
    while (std::getline(list, item, ',')) {
        const auto x = item.find('x');
        if (x == std::string::npos) { throw std::invalid_argument("a shape is RxW: " + item); }
        Shape s{static_cast<std::uint32_t>(std::stoul(item.substr(0, x))),
                static_cast<std::uint32_t>(std::stoul(item.substr(x + 1)))};
        if (s.rows < 1 || s.rows > 8 || s.width != 1) {
            throw std::invalid_argument("shape " + item + ": DeepSeek-V4.1 supports 1..8 rows of width 1");
        }
        out.push_back(s);
    }
    return out;
}

std::uint64_t fnv(std::uint64_t h, std::int32_t v) {
    for (int b = 0; b < 4; ++b) {
        h ^= static_cast<std::uint64_t>((static_cast<std::uint32_t>(v) >> (8 * b)) & 0xFFU);
        h *= 1099511628211ULL;
    }
    return h;
}

std::map<std::string, std::string> read_hashes(const std::filesystem::path& path) {
    std::map<std::string, std::string> out;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        const auto eq = line.find(" = ");
        if (line.empty() || line.front() == '#' || eq == std::string::npos) { continue; }
        out[line.substr(0, eq)] = line.substr(eq + 3);
    }
    return out;
}

void write_hashes(const std::filesystem::path& path,
                  const std::map<std::string, std::string>& hashes) {
    std::ofstream file(path);
    file << "# T1 golden token hashes (infernix_deepseek_v41_round_bench --record): FNV-1a of every "
            "row's greedy tokens.\n";
    for (const auto& [key, value] : hashes) { file << key << " = " << value << '\n'; }
    if (!file) { throw std::runtime_error("cannot write " + path.string()); }
}

std::vector<TokenId> context_text(const ds::Frontend& frontend) {
    static const char* kWords[] = {"lighthouse", "harbor", "keeper", "lens",   "beam",
                                   "storm",      "coast",  "rock",   "signal", "night",
                                   "ship",       "tide",   "wave",   "fog"};
    std::string text;
    for (int line = 0; line < 1600; ++line) {
        text += std::to_string(line) + ". ";
        for (int w = 0; w < 6; ++w) { text += std::string(kWords[(line * 7 + w * 3) % 14]) + " "; }
        text += "\n";
    }
    return frontend.tokenize_text(text);
}

runtime::ResolvedExecutionOptions greedy(std::uint32_t tokens) {
    runtime::ResolvedExecutionOptions out;
    out.requested_output_tokens = tokens;
    out.allow_prefix_reuse      = false;
    out.sampling.temperature    = 0.0F;
    return out;
}

double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(q * static_cast<double>(v.size() - 1) + 0.5)];
}

struct RunResult {
    std::uint64_t hash = 14695981039346656037ULL;
    std::vector<TokenId> tokens;
    std::vector<double> round_us;
    double prefill_s        = 0.0;
    std::uint64_t committed = 0, hits = 0, routed = 0;
};

RunResult run_shape(runtime::DeepSeekV41Instance& instance, const Settings& settings,
                    const Shape& shape, const std::vector<TokenId>& text) {
    ds::Program& program       = *instance.program;
    const std::uint32_t output = (settings.warm + settings.rounds) * shape.width + 2;
    RunResult out;
    std::vector<ds::SequenceHandle> rows;
    const auto prefill_t0 = std::chrono::steady_clock::now();
    for (std::uint32_t r = 0; r < shape.rows; ++r) {
        std::vector<TokenId> prompt;
        prompt.reserve(settings.context);
        const std::size_t start = static_cast<std::size_t>(r) * 4099 % text.size();
        for (std::uint32_t i = 0; i < settings.context; ++i) {
            prompt.push_back(text[(start + i) % text.size()]);
        }
        ds::RequestBasePlan base =
            program.plan_request(instance.frontend.prepare_tokens(prompt, false), greedy(output));
        const auto sources = program.hybrid_sources(base, UINT32_MAX);
        if (!program.start_binding(base, runtime::LaneId{r}, sources.front()).reserved) {
            throw std::runtime_error("the binding of row " + std::to_string(r) + " was refused");
        }
        const ds::ContextProgress bound = program.poll_context({});
        if (!bound.sequence) { throw std::runtime_error("a binding did not complete"); }
        for (;;) {
            ds::PrefillProgress progress = program.advance_prefill(*bound.sequence);
            if (!progress.complete) { continue; }
            out.hash = fnv(out.hash, progress.pending->tokens()[0]);
            out.tokens.push_back(progress.pending->tokens()[0]);
            const runtime::CommitDecision commit[] = {{.accepted_tokens = 1}};
            (void)program.commit(std::move(*progress.pending), commit);
            break;
        }
        rows.push_back(*bound.sequence);
    }
    out.prefill_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_t0).count();

    std::vector<runtime::RoundBudget> budgets(shape.rows);
    std::vector<ds::ExecutionUnit> units(shape.rows);
    std::uint32_t produced = 1;
    for (std::uint32_t round = 0; round < settings.warm + settings.rounds; ++round) {
        const bool timed = round >= settings.warm;
        if (timed && round == settings.warm && settings.profile) { (void)cudaProfilerStart(); }
        for (std::uint32_t r = 0; r < shape.rows; ++r) {
            budgets[r] = {output - produced};
            units[r]   = {rows[r], ds::ExecutionUnitKind::Decode, 1};
        }
        if (!program.reserve_units(units)) {
            throw std::runtime_error("KV reservation failed on round " + std::to_string(round));
        }
        const auto t0            = std::chrono::steady_clock::now();
        ds::PendingBatch pending = program.decode(rows, budgets);
        std::vector<runtime::CommitDecision> commit(shape.rows);
        for (std::uint32_t r = 0; r < shape.rows; ++r) {
            out.hash = fnv(out.hash, pending.tokens()[r]);
            out.tokens.push_back(pending.tokens()[r]);
            commit[r].accepted_tokens = 1;
            commit[r].terminal        = round + 1 == settings.warm + settings.rounds;
            if (timed) { ++out.committed; }
        }
        (void)program.commit(std::move(pending), commit);
        if (timed) {
            out.round_us.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                    .count());
        }
        ++produced;
    }
    if (settings.profile) { (void)cudaProfilerStop(); }
    for (const ds::SequenceHandle& row : rows) {
        const ds::FinishResult finished = program.finish(row);
        if (finished.expert_cache) {
            out.hits += finished.expert_cache->decode_hits;
            out.routed += finished.expert_cache->decode_routed;
        }
    }
    return out;
}

EngineOptions engine_options(const Settings& settings, std::uint32_t lanes) {
    EngineOptions options;
    options.artifact_path   = settings.artifact;
    options.ngram_volume_path = settings.engram;
    options.kv_cache        = KvCacheStorage::Int8Group64;
    options.max_concurrency = lanes;
    options.max_context =
        (settings.context + (settings.warm + settings.rounds) + 64 + 4095) / 4096 * 4096;
    options.kv_capacity                       = options.max_context * lanes;
    options.prefill_chunk                     = settings.chunk != 0 ? settings.chunk : 1024U;
    options.use_cuda_graph                    = settings.cuda_graph;
    if (!settings.experts.empty()) { options.experts = settings.experts; }
    if (settings.cpu_workers) { options.cpu_expert_workers = *settings.cpu_workers; }
    if (settings.cpu_jobs) { options.cpu_expert_jobs = *settings.cpu_jobs; }
    options.cpu_pcie_share = settings.cpu_pcie_share;
    options.context_cache.enabled             = false;
    options.context_cache.host_capacity_bytes = 0;
    options.diagnostic_observer.callback = [](const Diagnostic& d) {
        if (d.level >= DiagnosticLevel::Warning || d.message.find("VRAM:") != std::string::npos ||
            d.message.find("expert placement:") != std::string::npos ||
            d.message.find("CPU expert offload:") != std::string::npos) {
            std::printf("  [engine] %s\n", d.message.c_str());
        }
    };
    const runtime::FamilyOptionRules& family =
        models::family_option_rules(models::Architecture::DeepSeekV41);
    runtime::validate_engine_options(options, family);
    return runtime::normalize_engine_options(std::move(options), family);
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Settings settings;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--profile") {
                settings.profile = true;
                continue;
            }
            if (arg == "--no-cuda-graph") {
                settings.cuda_graph = false;
                continue;
            }
            if (arg == "--no-fork") {
                settings.no_fork = true;
                continue;
            }
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            const std::string value = argv[++i];
            if (arg == "--artifact") {
                settings.artifact = value;
            } else if (arg == "--engram") {
                settings.engram = value;
            } else if (arg == "--shape") {
                settings.shapes = parse_shapes(value);
            } else if (arg == "--context") {
                settings.context = static_cast<std::uint32_t>(std::stoul(value));
            } else if (arg == "--prefill-chunk") {
                settings.chunk = static_cast<std::uint32_t>(std::stoul(value));
            } else if (arg == "--rounds") {
                settings.rounds = static_cast<std::uint32_t>(std::stoul(value));
            } else if (arg == "--warm") {
                settings.warm = static_cast<std::uint32_t>(std::stoul(value));
            } else if (arg == "--determinism" || arg == "--replays") {
                settings.determinism = std::max(1U, static_cast<std::uint32_t>(std::stoul(value)));
            } else if (arg == "--experts") {
                settings.experts = value;
            } else if (arg == "--cpu-expert-workers") {
                if (value == "auto") { settings.cpu_workers.reset(); }
                else { settings.cpu_workers = static_cast<std::uint32_t>(std::stoul(value)); }
            } else if (arg == "--cpu-expert-jobs") {
                if (value == "auto") { settings.cpu_jobs.reset(); }
                else { settings.cpu_jobs = static_cast<std::uint32_t>(std::stoul(value)); }
            } else if (arg == "--cpu-pcie-share") {
                settings.cpu_pcie_share = value == "auto" ? std::string{} : value;
            } else if (arg == "--check") {
                settings.check = value;
            } else if (arg == "--record") {
                settings.record = value;
            } else if (arg == "--report") {
                settings.report = value;
            } else {
                throw std::invalid_argument("unknown argument " + arg);
            }
        }
        if (settings.context < 1 || settings.rounds < 1) {
            throw std::invalid_argument("--context and --rounds must be at least 1");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    try {
        DeviceContext device(0);
        const auto golden = settings.check.empty() ? std::map<std::string, std::string>{}
                                                   : read_hashes(settings.check);
        auto recorded     = settings.record.empty() ? std::map<std::string, std::string>{}
                                                    : read_hashes(settings.record);
        int failures      = 0;
        std::uint32_t lanes = 1;
        for (const Shape& s : settings.shapes) { lanes = std::max(lanes, s.rows); }
        const auto t0 = std::chrono::steady_clock::now();
        auto instance = runtime::construct_deepseek_v41_instance(engine_options(settings, lanes), device);
        if (settings.no_fork) { instance->program->set_fork_experts(false); }
        std::printf("instance: %u lanes, started in %.1f s\n", lanes,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        const auto text = context_text(instance->frontend);
        for (const Shape& shape : settings.shapes) {
            std::vector<RunResult> runs;
            for (std::uint32_t d = 0; d < settings.determinism; ++d) {
                runs.push_back(run_shape(*instance, settings, shape, text));
            }
            const RunResult& r  = runs.front();
            const double median = percentile(r.round_us, 0.5);
            const double prefill_toks =
                static_cast<double>(settings.context) * shape.rows / std::max(r.prefill_s, 1e-9);
            std::printf("shape %s (context %u, chunk %u, fp4 KV, experts %s)\n",
                        shape.name().c_str(), settings.context, settings.chunk,
                        settings.experts.c_str());
            std::printf("  prefill: %.1f tok/s (%.2f s for %u tokens)\n", prefill_toks, r.prefill_s,
                        settings.context * shape.rows);
            std::printf("  round median %.1f us (p10 %.1f, p90 %.1f) over %u rounds\n", median,
                        percentile(r.round_us, 0.1), percentile(r.round_us, 0.9), settings.rounds);
            std::printf("  decode: %.1f tok/s a row, %.1f in aggregate\n", 1.0 / (median * 1e-6),
                        shape.rows / (median * 1e-6));
            std::printf("  expert cache: %.1f %% of decode routed experts in VRAM\n",
                        r.routed ? 100.0 * static_cast<double>(r.hits) /
                                       static_cast<double>(r.routed)
                                 : 0.0);
            char hash[32];
            std::snprintf(hash, sizeof hash, "%016llx", static_cast<unsigned long long>(r.hash));
            std::printf("  hash %s\n", hash);
            for (std::size_t d = 1; d < runs.size(); ++d) {
                if (runs[d].hash != r.hash) {
                    ++failures;
                    std::size_t diff = 0;
                    while (diff < r.tokens.size() && diff < runs[d].tokens.size() &&
                           r.tokens[diff] == runs[d].tokens[diff]) {
                        ++diff;
                    }
                    const std::size_t round_idx = diff / shape.rows;
                    const std::size_t row_idx   = diff % shape.rows;
                    std::printf(
                        "  FAIL: replay %zu of %s diverged at round %zu row %zu (got %d vs %d)\n", d,
                        shape.name().c_str(), round_idx, row_idx,
                        diff < runs[d].tokens.size() ? runs[d].tokens[diff] : -1,
                        diff < r.tokens.size() ? r.tokens[diff] : -1);
                }
            }
            const std::string key =
                settings.artifact.filename().string() + " shape=" + shape.name() +
                " context=" + std::to_string(settings.context) +
                " chunk=" + std::to_string(settings.chunk) + " kv=fp4" +
                " experts=" + settings.experts + " rounds=" + std::to_string(settings.warm) + "+" +
                std::to_string(settings.rounds);
            if (!settings.check.empty()) {
                const auto it = golden.find(key);
                const bool ok = it != golden.end() && it->second == hash;
                failures += ok ? 0 : 1;
                std::printf("  %s golden hash (%s)\n",
                            ok ? "matches its" : "FAIL: differs from its",
                            it == golden.end() ? "none recorded" : it->second.c_str());
            }
            if (!settings.record.empty()) { recorded[key] = hash; }
            if (!settings.report.empty()) {
                std::ofstream file(settings.report, std::ios::app);
                file << "{\"bench\":\"deepseek_v41\",\"shape\":\"" << shape.name()
                     << "\",\"rows\":" << shape.rows << ",\"width\":" << shape.width
                     << ",\"prefill\":0,\"contexts\":[" << settings.context
                     << "],\"kv\":\"fp4\",\"route\":\"default\",\"accept\":1.0,\"round_us\":"
                     << median << ",\"prefill_toks\":" << prefill_toks << ",\"expert_hit\":"
                     << (r.routed ? static_cast<double>(r.hits) / static_cast<double>(r.routed)
                                  : 0.0)
                     << "}\n";
            }
        }
        if (!settings.record.empty()) {
            write_hashes(settings.record, recorded);
            std::printf("recorded %zu shapes into %s\n", settings.shapes.size(),
                        settings.record.c_str());
        }
        std::printf(failures == 0 ? "PASS\n" : "FAIL: %d checks\n", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
