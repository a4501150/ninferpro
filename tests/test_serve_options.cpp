#include "serve/serve_options.h"
#include "serve/translate.h"
#include "test_temp_path.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse_raw(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

std::string parse_raw_error(std::vector<std::string> arguments) {
    try {
        (void)parse_raw(std::move(arguments));
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

// Complete explicit baseline required for serve option tests; later arguments override earlier ones.
std::vector<std::string> base_serve_args(std::initializer_list<std::string> extra = {},
                                         bool include_host_context                = true) {
    std::vector<std::string> args{
        "infernix-serve",
        "model.ninfer",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--max-concurrency",
        "1",
        "--kv-dtype",
        "int8",
        "--max-context",
        "8192",
        "--kv-capacity",
        "auto",
        "--experts",
        "auto",
        "--prefill-chunk",
        "auto",
        "--prefill-chunk-beside-decode",
        "auto",
        "--cpu-expert-workers",
        "auto",
        "--cpu-expert-jobs",
        "auto",
        "--cpu-pcie-share",
        "auto",
        "--spec",
        "none",
        "--no-vision",
    };
    if (include_host_context) {
        args.emplace_back("--host-context-mib");
        args.emplace_back("auto");
    }
    args.insert(args.end(), extra.begin(), extra.end());
    return args;
}

ServeOptions parse(std::initializer_list<std::string> extra = {}) {
    return parse_raw(base_serve_args(extra));
}

std::string parse_error(std::initializer_list<std::string> extra) {
    return parse_raw_error(base_serve_args(extra));
}

std::string write_config(const std::string& text) {
    const std::filesystem::path path =
        infernix::test::unique_temp_path("infernix-serve-options-config.toml");
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
    return path.string();
}

std::string base_serve_toml() {
    return "model = \"from-file.infernix\"\n"
           "kv-dtype = \"int8\"\n"
           "max-context = 4096\n"
           "kv-capacity = \"auto\"\n"
           "experts = \"auto\"\n"
           "prefill-chunk = \"auto\"\n"
           "cpu-expert-workers = \"auto\"\n"
           "cpu-expert-jobs = \"auto\"\n"
           "cpu-pcie-share = \"auto\"\n"
           "spec = \"none\"\n"
           "vision = false\n"
           "[serve]\n"
           "host = \"127.0.0.1\"\n"
           "port = 9000\n"
           "max-concurrency = 1\n"
           "prefill-chunk-beside-decode = \"auto\"\n"
           "host-context-mib = \"auto\"\n";
}

} // namespace

int main() {
    int failures = 0;

    // Fail-fast: omitting any required core engine or server parameter throws and names it.
    {
        const std::vector<std::pair<std::string, std::string>> required_flags{
            {"--host", "--host"},
            {"--port", "--port"},
            {"--max-concurrency", "--max-concurrency"},
            {"--kv-dtype", "--kv-dtype"},
            {"--max-context", "--max-context"},
            {"--kv-capacity", "--kv-capacity"},
            {"--experts", "--experts"},
            {"--prefill-chunk", "--prefill-chunk"},
            {"--prefill-chunk-beside-decode", "--prefill-chunk-beside-decode"},
            {"--cpu-expert-workers", "--cpu-expert-workers"},
            {"--cpu-expert-jobs", "--cpu-expert-jobs"},
            {"--cpu-pcie-share", "--cpu-pcie-share"},
            {"--host-context-mib", "--host-context-mib"},
            {"--spec", "--spec"},
            {"--no-vision", "--vision/--no-vision"},
        };
        for (const auto& [drop_flag, expected_name] : required_flags) {
            std::vector<std::string> base = base_serve_args();
            std::vector<std::string> filtered;
            for (std::size_t i = 0; i < base.size(); ++i) {
                if (base[i] == drop_flag) {
                    if (drop_flag != "--no-vision") { ++i; }
                    continue;
                }
                filtered.push_back(base[i]);
            }
            const std::string err = parse_raw_error(std::move(filtered));
            failures += check(err.find("missing required") != std::string::npos &&
                                  err.find(expected_name) != std::string::npos,
                              ("serve failed to reject missing " + drop_flag).c_str());
        }
        failures += check(parse_error({"--spec", "dflash2"}).find("--draft-tokens") !=
                              std::string::npos,
                          "serve accepted --spec dflash2 without --draft-tokens");
        failures += check(parse_error({"--vision"}).find("--vision-offload") != std::string::npos,
                          "serve accepted --vision without --vision-offload");
        failures += check(parse_error({"--ngram-volume", "m.ngram"}).find("--ngram-residency") !=
                              std::string::npos,
                          "serve accepted --ngram-volume without --ngram-residency");
    }

    failures += check(parse().rope_yarn_factor == 1.0F, "serving YaRN must default off");
    for (const auto* host : {"127.0.0.1", "127.1.2.3", "localhost", "::1", "[::1]"}) {
        failures += check(is_loopback_host(host), "a loopback --host warned of external reach");
    }
    for (const auto* host : {"0.0.0.0", "::", "192.168.1.20", "myhost", "128.0.0.1", ""}) {
        failures += check(!is_loopback_host(host),
                          "a --host reachable beyond this machine passed as loopback");
    }
    for (const auto* factor : {"1", "2.5", "4"}) {
        const auto yarn = parse({"--rope-yarn-factor", factor});
        failures += check(yarn.rope_yarn_factor == std::stof(factor) && yarn.max_context == 8192 &&
                              yarn.kv_capacity.mode == infernix::KvCapacityMode::Automatic &&
                              yarn.vram_headroom_bytes.is_auto(),
                          "YaRN must not grow serving context or KV settings");
    }
    for (const auto* factor : {"0", "0.99", "4.01", "-1", "nan", "inf", "-inf", "1e999", "2x", ""}) {
        failures += check(!parse_error({"--rope-yarn-factor", factor}).empty(),
                          "invalid serving YaRN factor accepted");
    }
    failures += check(!parse_error({"--rope-yarn-factor"}).empty(),
                      "missing serving YaRN factor accepted");
    failures += check(serve_usage_text("infernix-serve").find("--rope-yarn-factor") !=
                          std::string::npos,
                      "serving help omits YaRN");

    // --log-file
    failures += check(parse().log_file.empty(), "--log-file must default to console-only");
    failures += check(parse({"--log-file", "logs/console.log"}).log_file == "logs/console.log",
                      "--log-file must set the duplicate path");
    failures += check(!parse_error({"--log-file", ""}).empty(),
                      "an empty --log-file path must be refused");
    failures += check(!parse_error({"--log-file"}).empty(),
                      "a missing --log-file value must be refused");
    failures += check(serve_usage_text("infernix-serve").find("--log-file") != std::string::npos,
                      "serving help must list --log-file");

    // --end-in-thinking
    failures += check(!parse().end_turn_in_thinking &&
                          parse({"--end-in-thinking", "allow"}).end_turn_in_thinking &&
                          !parse({"--end-in-thinking", "allow", "--end-in-thinking", "refuse"})
                               .end_turn_in_thinking,
                      "--end-in-thinking must default to refuse and parse allow and refuse");
    failures += check(!parse_error({"--end-in-thinking", "off"}).empty(),
                      "--end-in-thinking must reject another value");
    failures += check(serve_usage_text("infernix-serve").find("--end-in-thinking") !=
                          std::string::npos,
                      "serving help must list --end-in-thinking");

    for (const auto* option : {"--max-http-clients", "--pending-timeout-ms", "--max-pending-requests"}) {
        failures += check(!parse_error({option, "99999999999"}).empty(),
                          "an integer option past int's range was accepted");
    }
    failures += check(parse({"--max-pending-requests", "1024"}).max_pending_requests == 1024,
                      "--max-pending-requests 1024 refused");
    failures += check(!parse_error({"--max-pending-requests", "1025"}).empty(),
                      "--max-pending-requests past 1024 accepted");

    const auto archive = parse({"--spec", "mtp", "--draft-tokens", "5", "--ngram-draft-tokens", "63",
                                "--ngram-archive-mib", "512", "--ngram-session-mib", "128",
                                "--ngram-native-sessions"});
    failures += check(archive.speculative.ngram_archive_bytes == (512ULL << 20) &&
                          archive.speculative.ngram_session_bytes == (128ULL << 20) &&
                          archive.ngram_native_sessions,
                      "archive capacities or native opt-in not preserved");
    for (const auto& extra : std::vector<std::vector<std::string>>{
             {"--ngram-native-sessions"},
             {"--ngram-archive-mib", "64"},
             {"--ngram-archive-mib", "512", "--ngram-session-mib", "0"},
             {"--ngram-archive-mib", "18446744073709551615"}}) {
        std::vector<std::string> args = base_serve_args(
            {"--spec", "mtp", "--draft-tokens", "5", "--ngram-draft-tokens", "63"});
        args.insert(args.end(), extra.begin(), extra.end());
        failures += check(!parse_raw_error(std::move(args)).empty(),
                          "invalid archive contract admitted");
    }

    const auto ngram = parse({"--spec", "dflash2", "--draft-tokens", "5", "--ngram-draft-tokens",
                              "15", "--ngram-min-match", "12"});
    failures +=
        check(ngram.speculative.ngram_draft_tokens == 15 && ngram.speculative.draft_tokens == 5 &&
                  ngram.speculative.ngram_min_match == 12,
              "ngram and neural widths were not kept separate");
    for (const auto& tail : std::vector<std::vector<std::string>>{
             {"--ngram-draft-tokens", "64"}, {"--ngram-min-match", "3"}, {"--spec", "bad"}}) {
        std::vector<std::string> arguments = base_serve_args(
            {"--spec", "dflash2", "--draft-tokens", "5", "--ngram-draft-tokens", "15"});
        arguments.insert(arguments.end(), tail.begin(), tail.end());
        failures += check(!parse_raw_error(std::move(arguments)).empty(),
                          "unsupported ngram configuration admitted");
    }
    for (const std::string backend : {"mtp", "dflash", "dflash2"}) {
        for (const std::string width : {"15", "31", "63"}) {
            const auto concurrent = parse({"--spec", backend, "--draft-tokens", "3",
                                           "--ngram-draft-tokens", width, "--max-concurrency", "4"});
            failures += check(concurrent.speculative.ngram_draft_tokens ==
                                      static_cast<std::uint32_t>(std::stoul(width)) &&
                                  concurrent.max_concurrency == 4,
                              "ngram with concurrency>1 was not admitted");
        }
    }

    failures += check(parse({"--expert-tail-skip", "7"}).expert_tail_skip == 7 &&
                          parse().expert_tail_skip == 0,
                      "--expert-tail-skip did not parse (default off)");

    for (const std::string backend : {"mtp", "dflash", "dflash2"}) {
        const std::uint32_t neural_limit = backend == "mtp" ? 7U : 15U;
        for (std::uint32_t neural = 1; neural <= neural_limit; ++neural) {
            const auto opts = parse({"--spec", backend, "--draft-tokens", std::to_string(neural),
                                     "--ngram-draft-tokens", "15"});
            failures += check(opts.speculative.draft_tokens == neural &&
                                  opts.speculative.ngram_draft_tokens == 15,
                              "valid neural/ngram width pair changed");
        }
        for (const auto& tail : std::vector<std::vector<std::string>>{
                 {"--draft-tokens", std::to_string(neural_limit + 1)},
                 {"--ngram-draft-tokens", "-1"},
                 {"--ngram-draft-tokens", "64"},
                 {"--ngram-min-match", "65"}}) {
            std::vector<std::string> arguments = base_serve_args(
                {"--spec", backend, "--draft-tokens", "3", "--ngram-draft-tokens", "15"});
            arguments.insert(arguments.end(), tail.begin(), tail.end());
            failures += check(!parse_raw_error(std::move(arguments)).empty(),
                              "unsupported neural/ngram pair admitted");
        }
        bool auto_rejected = false;
        try {
            const auto automatic = parse({"--spec", backend, "--draft-tokens", "auto"});
            failures += check(automatic.speculative.draft_tokens_auto &&
                                  automatic.speculative.draft_tokens == 0,
                              "--draft-tokens auto did not select the automatic length");
        } catch (const std::invalid_argument&) { auto_rejected = true; }
        failures += check(auto_rejected == (backend == "dflash"),
                          "--draft-tokens auto is accepted with --spec mtp and dflash2 only");
    }

    const auto companion = parse({"--spec", "dflash2", "--draft-tokens", "5", "--draft-model",
                                  "drafter.infernix", "--lm-head-draft"});
    failures += check(companion.speculative.draft_model == std::filesystem::path("drafter.infernix") &&
                          companion.speculative.draft_tokens == 5 &&
                          companion.speculative.proposal_head == infernix::ProposalHead::Optimized,
                      "--draft-model did not keep the companion artifact");
    failures += check(!parse_error({"--spec", "mtp", "--draft-tokens", "3", "--draft-model",
                                    "drafter.infernix"})
                           .empty(),
                      "--draft-model admitted without --spec dflash2");

    // DFlash2 tree table
    using TreeTable  = std::array<std::uint32_t, infernix::kMaximumConcurrency>;
    const auto table = parse({"--spec", "dflash2", "--draft-tokens", "7", "--draft-tree-nodes",
                              "20,12,10,0", "--max-concurrency", "8"});
    failures += check(table.speculative.draft_tree_nodes == TreeTable{20, 12, 10, 0, 0, 0, 0, 0} &&
                          table.speculative.draft_tree_paths == 8,
                      "tree table or default path cap changed");
    const auto single = parse({"--spec", "dflash2", "--draft-tokens", "7", "--draft-tree-nodes",
                               "9", "--draft-tree-paths", "2"});
    failures += check(single.speculative.draft_tree_nodes == TreeTable{9, 9, 9, 9, 9, 9, 9, 9} &&
                          single.speculative.draft_tree_paths == 2,
                      "a single tree entry did not apply to every batch size");
    const auto tree_auto =
        parse({"--spec", "dflash2", "--draft-tokens", "7", "--draft-tree-nodes", "auto"});
    failures += check(tree_auto.speculative.draft_tree_auto &&
                          tree_auto.speculative.draft_tree_nodes == TreeTable{},
                      "auto did not select automatic tree widths");
    const auto replaced = parse({"--spec", "dflash2", "--draft-tokens", "7", "--draft-tree-nodes",
                                 "auto", "--draft-tree-nodes", "12"});
    failures += check(!replaced.speculative.draft_tree_auto &&
                          replaced.speculative.draft_tree_nodes ==
                              TreeTable{12, 12, 12, 12, 12, 12, 12, 12},
                      "a later tree table did not replace auto");
    for (const auto& tail : std::vector<std::vector<std::string>>{
             {"--draft-tree-nodes", "8"},
             {"--draft-tree-nodes", "33"},
             {"--draft-tree-nodes", "12,,0"},
             {"--draft-tree-nodes", "12,12,12,12,12,12,12,12,12"},
             {"--draft-tree-nodes", "12x"},
             {"--draft-tree-nodes", "12", "--draft-tree-paths", "1"},
             {"--draft-tree-nodes", "12", "--draft-tree-paths", "9"},
             {"--draft-tree-nodes", "12", "--spec", "dflash"},
             {"--draft-tree-nodes", "auto", "--spec", "dflash"},
             {"--draft-tree-nodes", "Auto"}}) {
        std::vector<std::string> arguments =
            base_serve_args({"--spec", "dflash2", "--draft-tokens", "7"});
        arguments.insert(arguments.end(), tail.begin(), tail.end());
        failures += check(!parse_raw_error(std::move(arguments)).empty(),
                          "unsupported tree table admitted");
    }

    const ServeOptions defaults = parse();
    failures += check(defaults.speculative.ngram_draft_tokens == 0,
                      "ngram is unexpectedly enabled by default");
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures += check(!defaults.preserve_thinking, "thinking history unexpectedly preserved");
    failures += check(!defaults.enable_vision &&
                          defaults.vision_offload == infernix::VisionOffload::Off,
                      "--no-vision did not disable Vision");
    failures += check(defaults.vision_max_merged_tokens == 32768,
                      "merged Vision token default mismatch");
    failures += check(defaults.request_log_jsonl.empty(), "request JSONL logging not disabled");
    failures += check(defaults.context_cost_presets.empty(), "external context-cost presets set");
    failures += check(defaults.log_stats_interval_ms == 5000, "periodic throughput interval mismatch");
    failures += check(defaults.media_cache_bytes == infernix::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == infernix::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    failures += check(defaults.context_cache.enabled &&
                          defaults.context_cache.host_capacity.is_auto(),
                      "--host-context-mib auto did not stay automatic until Engine startup");
    failures += check(defaults.kv_capacity.mode == infernix::KvCapacityMode::Automatic &&
                          defaults.vram_headroom_bytes.is_auto(),
                      "auto KV capacity and VRAM headroom mismatch");
    failures += check(defaults.speculative.backend == infernix::SpeculativeBackend::None,
                      "--spec none mismatch");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(), "model id override unexpectedly set");
    failures += check(!defaults.default_thinking_budget, "thinking budget unexpectedly set");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    failures += check(defaults.logits_dtype == infernix::LogitsDtype::FP32,
                      "serve logits are not FP32 by default");
    failures += check(parse({"--logits-dtype", "bf16"}).logits_dtype == infernix::LogitsDtype::BF16,
                      "--logits-dtype bf16 did not select BF16 logits");

    failures += check(parse({"--kv-dtype", "fp8"}).kv_cache == infernix::KvCacheStorage::Fp8E4M3Row256,
                      "--kv-dtype fp8 mismatch");
    failures += check(parse({"--kv-dtype", "nvfp4"}).kv_cache == infernix::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 mismatch");
    failures += check(parse({"--kv-dtype", "k8v4"}).kv_cache ==
                          infernix::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 mismatch");
    failures += check(parse({"--kv-dtype", "vq2"}).kv_cache == infernix::KvCacheStorage::Vq2,
                      "--kv-dtype vq2 mismatch");
    failures += check(parse({"--kv-dtype", "k4v2"}).kv_cache == infernix::KvCacheStorage::Q4KeyVq2Value,
                      "--kv-dtype k4v2 mismatch");

    const std::string kv_help = serve_usage_text("infernix-serve");
    failures += check(kv_help.find("nvfp4") != std::string::npos &&
                          kv_help.find("k8v4") != std::string::npos &&
                          kv_help.find("vq2") != std::string::npos &&
                          kv_help.find("k4v2") != std::string::npos,
                      "serve help omits a production KV storage mode");

    const ServeOptions model_alias = parse({"--model-id", "deployment-alias"});
    failures += check(model_alias.model_id_override == "deployment-alias" &&
                          resolve_public_model_id(model_alias, "artifact-model") ==
                              "deployment-alias",
                      "explicit model id did not override the artifact identity");
    failures += check(parse({"--context-cost-presets", "local-costs.json"}).context_cost_presets ==
                          "local-costs.json",
                      "--context-cost-presets did not preserve its path");
    const ServeOptions thinking_budget = parse({"--default-thinking-budget", "37"});
    failures += check(thinking_budget.default_thinking_budget == 37,
                      "--default-thinking-budget did not preserve its positive value");
    failures += check(!parse_error({"--default-thinking-budget", "0"}).empty(),
                      "zero --default-thinking-budget was accepted");
    const ServeOptions thinking_message =
        parse({"--thinking-budget-message", "Time to stop thinking. I must act now:"});
    failures += check(thinking_message.thinking_budget_message ==
                          "Time to stop thinking. I must act now:",
                      "--thinking-budget-message did not preserve its value");
    failures += check(!parse_error({"--thinking-budget-message", ""}).empty(),
                      "empty --thinking-budget-message accepted");
    failures += check(!parse_error({"--model-id", ""}).empty(), "empty --model-id accepted");

    const ServeOptions served_names = parse({"--served-model-name", "qwen3.8-flash-next",
                                             "--served-model-name", "alias-a, alias-b",
                                             "--served-model-name", "alias-b"});
    failures += check(served_names.served_model_names ==
                          std::vector<std::string>{"qwen3.8-flash-next", "alias-a", "alias-b",
                                                   "alias-b"},
                      "--served-model-name did not accumulate values across repeats");
    failures += check(resolve_served_model_names(served_names, "artifact-model") ==
                          std::vector<std::string>{"qwen3.8-flash-next", "alias-a", "alias-b"},
                      "served model names were not de-duplicated");
    failures += check(resolve_served_model_names(
                          parse({"--served-model-name", "artifact-model,deployment-alias"}),
                          "artifact-model") == std::vector<std::string>{"deployment-alias"},
                      "a served model name equal to the public id was not removed");
    failures += check(!parse_error({"--served-model-name", ""}).empty(),
                      "empty --served-model-name was accepted");
    failures += check(!parse_error({"--served-model-name", "alias,"}).empty(),
                      "trailing comma --served-model-name was accepted");

    const ServeOptions dflash =
        parse({"--spec", "dflash", "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == infernix::SpeculativeBackend::DFlash &&
                          dflash.speculative.draft_tokens == 15 &&
                          dflash.speculative.proposal_head == infernix::ProposalHead::Optimized,
                      "--spec dflash did not preserve options");

    const ServeOptions offload =
        parse({"--vision", "--vision-offload", "on", "--vision-max-merged", "512"});
    failures += check(offload.enable_vision && offload.vision_offload == infernix::VisionOffload::On &&
                          offload.vision_max_merged_tokens == 512,
                      "--vision-offload on / --vision-max-merged did not reach serving options");
    failures += check(!parse_error({"--vision-offload", "on"}).empty(),
                      "--vision-offload on without --vision was accepted");
    failures += check(!parse_error({"--vision", "--vision-offload", "overlay"}).empty(),
                      "--vision-offload accepted invalid value");
    failures += check(!parse_error({"--vision-max-merged", "33"}).empty() &&
                          !parse_error({"--vision-max-merged", "40000"}).empty(),
                      "--vision-max-merged out-of-range was accepted");
    failures += check(!parse_error({"--draft-tokens", "3"}).empty(),
                      "--draft-tokens selected a backend implicitly");

    // --no-prefix-reuse works without --host-context-mib and sets host_capacity = Explicit(0).
    const ServeOptions configured = parse_raw(base_serve_args(
        {"--no-prefix-reuse", "--vision", "--vision-offload", "on", "--usage-chunk-choice",
         "--max-concurrency", "4", "--max-pending-requests", "12", "--pending-timeout-ms", "2500",
         "--keep-alive-timeout-sec", "90", "--max-http-clients", "32", "--max-context", "4096",
         "--kv-capacity", "8192", "--log-stats-interval-ms", "0", "--log-stats-panel", "off",
         "--preserve-thinking", "--media-cache-mib", "256", "--media-live-mib", "512",
         "--media-preprocess-threads", "6"},
        /*include_host_context=*/false));
    failures += check(!configured.allow_prefix_reuse && !configured.context_cache.enabled &&
                          configured.context_cache.host_capacity.is_explicit() &&
                          configured.context_cache.host_capacity_bytes() == 0,
                      "--no-prefix-reuse did not disable prefix cache cleanly");
    failures += check(configured.enable_vision && configured.usage_chunk_choice &&
                          configured.preserve_thinking == true && configured.max_concurrency == 4 &&
                          configured.max_context == 4096 &&
                          configured.kv_capacity.mode == infernix::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192 &&
                          configured.max_pending_requests == 12 &&
                          configured.pending_timeout_ms == 2500 &&
                          configured.keep_alive_timeout_sec == 90 &&
                          configured.max_http_clients == 32 &&
                          configured.log_stats_interval_ms == 0 && !configured.log_stats_panel &&
                          configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "configured serve options mismatch");
    failures += check(defaults.keep_alive_timeout_sec == 360 && defaults.max_http_clients == 64 &&
                          defaults.log_stats_panel,
                      "networking/panel defaults mismatch");
    for (const char* bad : {"0", "3601", "-1", "abc"}) {
        failures += check(parse_error({"--keep-alive-timeout-sec", bad})
                                  .find("keep-alive-timeout-sec") != std::string::npos,
                          "--keep-alive-timeout-sec accepted an invalid value");
    }
    for (const char* bad : {"0", "-1", "abc"}) {
        failures += check(parse_error({"--max-http-clients", bad}).find("max-http-clients") !=
                              std::string::npos,
                          "--max-http-clients accepted an invalid value");
    }
    failures += check(!parse_error({"--log-stats-panel", "yes"}).empty(),
                      "--log-stats-panel accepted invalid value");

    const ServeOptions logging = parse({"--log-level", "debug"});
    failures += check(logging.log_level == infernix::product::LogLevel::Debug &&
                          logging.debug_categories == 0,
                      "log level / debug categories mismatch");
    const ServeOptions tracing = parse({"--debug", "prefix-cache,scheduler"});
    failures += check(tracing.debug_categories ==
                          (static_cast<std::uint32_t>(infernix::DebugCategory::PrefixCache) |
                           static_cast<std::uint32_t>(infernix::DebugCategory::Scheduler)),
                      "--debug prefix-cache,scheduler mismatch");
    failures += check(parse({"--debug", "all"}).debug_categories == 0x7U, "--debug all mismatch");
    for (const char* bad : {"prefix", "disk,", ""}) {
        failures += check(!parse_error({"--debug", bad}).empty(), "--debug accepted invalid value");
    }

    // --host-context-mib: auto, 0, exact decimal MiB, max size_t, and rejections.
    const ServeOptions zero_host_context = parse({"--host-context-mib", "0"});
    failures += check(zero_host_context.context_cache.enabled &&
                          zero_host_context.context_cache.host_capacity.is_explicit() &&
                          zero_host_context.context_cache.host_capacity_bytes() == 0,
                      "zero Host context capacity was not retained as an explicit budget");
    for (const auto& [mib, bytes] : std::vector<std::pair<std::string, std::size_t>>{
             {"146.822265625", 153954304},
             {"587.2890625", 615817216},
             {"186.822265625", 195897344},
             {"0.00000095367431640625", 1},
             {"0.000000953674316406250000", 1},
             {"000146.822265625000", 153954304},
             {"64.0000", 64ULL << 20},
             {"000.0000", 0},
         }) {
        const ServeOptions exact = parse({"--host-context-mib", mib});
        failures += check(exact.context_cache.host_capacity.is_explicit() &&
                              exact.context_cache.host_capacity_bytes() == bytes,
                          ("Host context MiB did not preserve exact bytes: " + mib).c_str());
    }
    failures += check(parse({"--vram-headroom-mib", "0"}).vram_headroom_bytes.is_explicit() &&
                          parse({"--vram-headroom-mib", "0"}).vram_headroom_bytes.resolved() == 0,
                      "--vram-headroom-mib 0 must leave no sizing headroom");

    constexpr std::size_t bytes_per_mib  = 1ULL << 20;
    constexpr std::size_t max_host_bytes = std::numeric_limits<std::size_t>::max();
    std::string maximum_host_mib         = std::to_string(max_host_bytes / bytes_per_mib);
    std::size_t fractional_bytes         = max_host_bytes % bytes_per_mib;
    if (fractional_bytes != 0) { maximum_host_mib += '.'; }
    while (fractional_bytes != 0) {
        fractional_bytes *= 10;
        maximum_host_mib += static_cast<char>('0' + fractional_bytes / bytes_per_mib);
        fractional_bytes %= bytes_per_mib;
    }
    failures += check(parse({"--host-context-mib", maximum_host_mib})
                              .context_cache.host_capacity_bytes() == max_host_bytes,
                      "maximum size_t Host context capacity was not accepted exactly");
    failures += check(!parse_error({"--host-context-mib",
                                    std::to_string(std::numeric_limits<std::size_t>::max() /
                                                       (1ULL << 20) +
                                                   1)})
                           .empty(),
                      "overflowing Host context capacity was accepted");
    for (const std::string mib : {"0.1", "0.0000001", "0.000000476837158203125", "-1", "-0", "+1",
                                  "nan", "inf", "1e3", "1.", ".5", "", " 1", "1 ", "1.2.3"}) {
        failures += check(!parse_error({"--host-context-mib", mib}).empty(),
                          ("invalid Host context MiB was accepted: " + mib).c_str());
    }

    // Prefix cache options.
    const ServeOptions hybrid = parse({"--host-context-mib", "4096", "--device-snapshot-slots", "3",
                                       "--cache-taps-per-request", "5", "--cache-tap-ladder", "8192",
                                       "--cache-tap-min-gap", "512"});
    failures += check(hybrid.context_cache.enabled &&
                          hybrid.context_cache.host_capacity_bytes() == (4096ULL << 20) &&
                          hybrid.context_cache.hybrid.device_snapshot_slots.resolved() == 3 &&
                          hybrid.context_cache.hybrid.max_new_taps.resolved() == 5 &&
                          hybrid.context_cache.hybrid.tap_ladder_tokens.resolved() == 8192 &&
                          hybrid.context_cache.hybrid.tap_min_gap_tokens.resolved() == 512,
                      "prefix-cache options did not reach serving options");
    failures += check(defaults.context_cache.hybrid.device_snapshot_slots.is_auto() &&
                          defaults.context_cache.hybrid.max_new_taps.is_auto() &&
                          defaults.context_cache.hybrid.tap_ladder_tokens.is_auto() &&
                          defaults.context_cache.hybrid.tap_min_gap_tokens.is_auto() &&
                          defaults.context_cache.hybrid.queue_holds &&
                          defaults.context_cache.hybrid.tool_call_hold.is_auto() &&
                          defaults.context_cache.hybrid.host_state_precision ==
                              infernix::HybridHostStatePrecision::Fp32,
                      "hybrid prefix tuning defaults mismatch");
    failures += check(!parse({"--no-queue-holds"}).context_cache.hybrid.queue_holds,
                      "--no-queue-holds did not turn queue holds off");
    {
        const ServeOptions policies =
            parse({"--cache-tool-hold-secs", "45", "--cache-host-state", "fp24"});
        failures += check(policies.context_cache.hybrid.tool_call_hold.is_explicit() &&
                              policies.context_cache.hybrid.tool_call_hold.resolved() ==
                                  std::chrono::seconds(45) &&
                              policies.context_cache.hybrid.host_state_precision ==
                                  infernix::HybridHostStatePrecision::Fp24,
                          "prefix-cache policy flags mismatch");
        failures += check(parse({"--cache-tool-hold-secs", "0"})
                                  .context_cache.hybrid.tool_call_hold.resolved() ==
                              std::chrono::milliseconds{0},
                          "--cache-tool-hold-secs 0 mismatch");
        failures += check(parse({"--cache-host-state", "bf16"})
                                  .context_cache.hybrid.host_state_precision ==
                              infernix::HybridHostStatePrecision::Bf16,
                          "--cache-host-state bf16 mismatch");
        for (const auto& bad : std::vector<std::pair<std::string, std::string>>{
                 {"--cache-host-state", "fp16"},
                 {"--cache-tool-hold-secs", "3601"},
                 {"--cache-tool-hold-secs", "-1"}}) {
            failures += check(!parse_error({bad.first, bad.second}).empty(),
                              "malformed prefix-cache policy accepted");
        }
    }

    // Offload and CPU offload options.
    failures += check(parse({"--experts", "vram=60%,ram=25%,ssd=15%"}).experts.resolved() ==
                          "vram=60%,ram=25%,ssd=15%" &&
                          parse({"--experts", "auto"}).experts.is_auto(),
                      "--experts must parse spec and auto");
    for (const auto* bad :
         {"vram", "ram=50%", "vram=0", "vram=all,ram=5", "vram=50,ram=25%", "disk=1"}) {
        failures += check(!parse_error({"--experts", bad}).empty(),
                          ("--experts must reject " + std::string(bad)).c_str());
    }
    failures += check(parse().expert_swap && !parse({"--expert-swap", "off"}).expert_swap &&
                          parse({"--expert-swap", "on"}).expert_swap &&
                          !parse_error({"--expert-swap", "sometimes"}).empty(),
                      "--expert-swap validation failed");
    failures += check(parse({"--expert-ram-mib", "32768"}).expert_ram_bytes.resolved() ==
                          (32768ULL << 20) &&
                          parse({"--expert-ram-mib", "32768", "--expert-ram-mib", "auto"})
                              .expert_ram_bytes.is_auto(),
                      "--expert-ram-mib mismatch");
    failures += check(parse({"--expert-pin-mib", "24576"}).expert_pin_bytes.resolved() ==
                          (24576ULL << 20) &&
                          parse({"--expert-pin-mib", "24576", "--expert-pin-mib", "auto"})
                              .expert_pin_bytes.is_auto(),
                      "--expert-pin-mib mismatch");
    {
        const ServeOptions manual = parse({"--cpu-expert-workers", "14", "--cpu-expert-jobs", "24",
                                           "--cpu-pcie-share", "50%,40.6%@4"});
        failures += check(manual.cpu_expert_workers.is_explicit() &&
                              manual.cpu_expert_workers.resolved() == 14U &&
                              manual.cpu_expert_jobs.is_explicit() &&
                              manual.cpu_expert_jobs.resolved() == 24U &&
                              manual.cpu_pcie_share.is_explicit() &&
                              manual.cpu_pcie_share.resolved() == "50%,40.6%@4",
                          "CPU offload CLI options mismatch");
        const ServeOptions reset_auto =
            parse({"--cpu-expert-workers", "14", "--cpu-expert-workers", "auto",
                   "--cpu-expert-jobs", "16", "--cpu-expert-jobs", "auto", "--cpu-pcie-share",
                   "104", "--cpu-pcie-share", "auto"});
        failures += check(reset_auto.cpu_expert_workers.is_auto() &&
                              reset_auto.cpu_expert_jobs.is_auto() &&
                              reset_auto.cpu_pcie_share.is_auto(),
                          "CPU offload CLI options must reset back to auto");
    }

    // Prefix cache file / disk tier validation and --no-prefix-reuse conflicts.
    {
        const ServeOptions disk = parse({"--prefix-cache-disk", "disk-tier",
                                         "--prefix-cache-disk-gib", "32", "--host-context-mib", "0"});
        failures += check(disk.context_cache.hybrid.disk_directory ==
                                  (std::filesystem::current_path() / "disk-tier").lexically_normal() &&
                              disk.context_cache.hybrid.disk_capacity_bytes.resolved() ==
                                  (32ULL << 30U) &&
                              disk.context_cache.host_capacity_bytes() == 0U,
                          "--prefix-cache-disk / --prefix-cache-disk-gib mismatch");
        failures += check(parse({"--prefix-cache-disk", "disk-tier"})
                              .context_cache.hybrid.disk_capacity_bytes.is_auto(),
                          "--prefix-cache-disk without size must stay automatic");
        failures += check(!parse_error({"--prefix-cache-disk-gib", "8"}).empty(),
                          "--prefix-cache-disk-gib accepted without --prefix-cache-disk");
        failures += check(!parse_error({"--prefix-cache-file", "file.cache", "--host-context-mib", "0"})
                               .empty(),
                          "--prefix-cache-file accepted with --host-context-mib 0");
    }
    for (const std::vector<std::string>& cache_flag :
         std::vector<std::vector<std::string>>{{"--prefix-cache-file", "file.cache"},
                                               {"--prefix-cache-disk", "disk-tier"},
                                               {"--prefix-cache-disk-gib", "8"},
                                               {"--device-snapshot-slots", "2"},
                                               {"--cache-taps-per-request", "2"},
                                               {"--cache-tap-ladder", "2048"},
                                               {"--cache-tap-min-gap", "64"},
                                               {"--no-queue-holds"},
                                               {"--cache-tool-hold-secs", "30"},
                                               {"--cache-host-state", "bf16"},
                                               {"--host-context-mib", "64"}}) {
        std::vector<std::string> arguments = base_serve_args({}, /*include_host_context=*/false);
        arguments.push_back("--no-prefix-reuse");
        arguments.insert(arguments.end(), cache_flag.begin(), cache_flag.end());
        failures += check(!parse_raw_error(std::move(arguments)).empty(),
                          "a prefix-cache flag was accepted with --no-prefix-reuse");
    }

    // Sampling & request translation checks.
    const ServeOptions sampling = parse({"--temperature", "0", "--top-p", "0.9", "--top-k", "20",
                                         "--min-p", "0.1", "--presence-penalty", "1.25",
                                         "--frequency-penalty", "-0.5", "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 20 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags mismatch");
    failures += check(!parse_error({"--top-k", "21"}).empty(), "server accepted top-k 21");

    GenerationRequest request;
    request.max_tokens   = 1;
    const auto semantics = resolve_prompt_semantics(request, defaults);
    failures += check(!semantics.reasoning_effort && semantics.enable_thinking == true,
                      "omitted thinking did not resolve to enabled template default");
    failures += check(to_request_options(request, defaults, semantics, true)
                          .execution.allow_prefix_reuse,
                      "resolved read-write cache policy did not reach Engine options");
    failures += check(to_request_options(request, thinking_budget, semantics, true)
                          .execution.thinking.budget == 37,
                      "thinking-enabled request did not inherit server budget");

    // --request-log-jsonl redaction, --expert-state, --claude-code-prompt.
    const ServeOptions logged =
        parse({"--request-log-jsonl", "requests.jsonl", "--api-key", "do-not-log"});
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present && redaction_present, "startup argv API key redaction failed");
    failures += check(defaults.expert_state_mode == infernix::product::ExpertStateMode::Default &&
                          parse({"--expert-state", "off"}).expert_state_mode ==
                              infernix::product::ExpertStateMode::Off &&
                          parse({"--expert-state", "cache.state"}).expert_state_path == "cache.state",
                      "--expert-state modes mismatch");
    failures += check(defaults.claude_code_prompt == ClaudeCodePrompt::AsSent &&
                          parse({"--claude-code-prompt", "local"}).claude_code_prompt ==
                              ClaudeCodePrompt::Local,
                      "--claude-code-prompt mismatch");

    // --spec-min-p
    failures += check(defaults.speculative.draft_min_p.is_auto(), "--spec-min-p not auto by default");
    const ServeOptions selector = parse({"--spec", "dflash2", "--draft-tokens", "7", "--draft-model",
                                         "drafter.infernix", "--spec-min-p", "0.4"});
    failures += check(selector.speculative.draft_min_p.is_explicit() &&
                          selector.speculative.draft_min_p.resolved() == 0.4F,
                      "--spec-min-p was refused with dflash2");

    // --config FILE + checked-in configs/*.toml + infernix.example.toml
    {
        const std::string config = write_config(base_serve_toml() +
                                                "temperature = 0.7\n"
                                                "greedy = true\n"
                                                "no-thinking = true\n"
                                                "preserve-thinking = false\n"
                                                "claude-code-prompt = \"local\"\n");
        const ServeOptions from_file = parse_raw({"infernix-serve", "--config", config});
        failures += check(from_file.artifact_path == "from-file.infernix" && from_file.port == 9000 &&
                              from_file.max_context == 4096 &&
                              from_file.kv_cache == infernix::KvCacheStorage::Int8Group64 &&
                              from_file.sampling_overrides.temperature == 0.7F && from_file.greedy &&
                              from_file.enable_thinking == false &&
                              from_file.claude_code_prompt == ClaudeCodePrompt::Local,
                          "--config values did not reach serving options");

        for (const std::vector<std::string>& command : std::vector<std::vector<std::string>>{
                 {"infernix-serve", "cmd.infernix", "--port", "9100", "--claude-code-prompt",
                  "as-sent", "--config", config},
                 {"infernix-serve", "cmd.infernix", "--config", config, "--port", "9100",
                  "--claude-code-prompt", "as-sent"}}) {
            const ServeOptions overridden = parse_raw(command);
            failures += check(overridden.artifact_path == "cmd.infernix" && overridden.port == 9100 &&
                                  overridden.claude_code_prompt == ClaudeCodePrompt::AsSent &&
                                  overridden.max_context == 4096 && overridden.greedy,
                              "the command line did not override --config");
        }

        // Secret redaction in config_arguments.
        const ServeOptions secret = parse_raw(
            {"infernix-serve", "--config",
             write_config(base_serve_toml() + "api-key = \"from-file\"\n")});
        bool api_key_redacted = false;
        for (std::size_t i = 0; i + 1 < secret.config_arguments.size(); ++i) {
            if (secret.config_arguments[i] == "--api-key" &&
                secret.config_arguments[i + 1] == "<redacted>") {
                api_key_redacted = true;
            }
        }
        failures += check(secret.api_key == "from-file" && api_key_redacted,
                          "--config did not redact api-key");

        // [serve] overrides top-level; [cli] is skipped.
        const ServeOptions tabled = parse_raw(
            {"infernix-serve", "--config",
             write_config(base_serve_toml() + "max-context = 8192\n[cli]\nprompt = \"hi\"\n")});
        failures += check(tabled.max_context == 8192, "[serve]/[cli] table handling failed");

        // The repository's example file configures infernix-serve as written.
        const ServeOptions example = parse_raw(
            {"infernix-serve", "--config",
             std::string(INFERNIX_SOURCE_DIR) + "/infernix.example.toml"});
        failures += check(example.artifact_path.ends_with(".infernix") &&
                              example.max_context == 262144 && example.max_concurrency == 2 &&
                              example.kv_cache == infernix::KvCacheStorage::Int8Group64,
                          "infernix.example.toml does not configure infernix-serve as written");

        // Every checked-in serving profile in configs/*.toml parses cleanly AND supports CLI
        // overrides (--spec none, --no-vision, --experts vram=100%).
        {
            const std::filesystem::path configs_dir =
                std::filesystem::path(INFERNIX_SOURCE_DIR) / "configs";
            std::size_t checked = 0;
            for (const auto& entry : std::filesystem::directory_iterator(configs_dir)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".toml") { continue; }
                const auto profile =
                    parse_raw({"infernix-serve", "--config", entry.path().string()});
                failures += check(!profile.artifact_path.empty() && profile.port > 0,
                                  ("checked-in profile did not parse cleanly: " +
                                   entry.path().string())
                                      .c_str());
                const auto overridden = parse_raw({"infernix-serve", "--config",
                                                   entry.path().string(), "--spec", "none",
                                                   "--no-vision", "--experts", "vram=100%"});
                failures += check(overridden.speculative.backend ==
                                      infernix::SpeculativeBackend::None &&
                                      !overridden.enable_vision &&
                                      overridden.experts.resolved() == "vram=100%",
                                  "CLI override over checked-in TOML failed");
                ++checked;
            }
            failures += check(checked >= 3, "expected checked-in serving profiles under configs/");
        }

        // TOML syntax / key / type errors.
        for (const auto& [text, expected] : std::vector<std::pair<std::string, std::string>>{
                 {"prefil-chunk = 4096", "unknown option 'prefil-chunk'"},
                 {"\n\nprefil-chunk = 4096", ":3:1: unknown option 'prefil-chunk'"},
                 {"\"--port\" = 9000", "unknown option '--port'"},
                 {"help = true", "unknown option 'help'"},
                 {"max_context = 4096", "option names use dashes"},
                 {"port = true", "'port' takes a string or a number"},
                 {"port = [8080, 8081]", "'port' takes one value, not an array"},
                 {"served-model-name = [true]", "'served-model-name' takes strings or numbers"},
                 {"greedy = \"yes\"", "'greedy' is a flag"},
                 {"config = \"other.toml\"", "cannot name another"},
                 {"model = 5", "'model' takes the artifact path as a string"},
                 {"[server]\nport = 9000", "unknown table 'server'"},
                 {"serve = 1", "'serve' must be a table"},
                 {"[serve.http]\nport = 9000", "a table holds options, not other tables"},
                 {"prefill-chunk = 100", "--prefill-chunk must be a positive multiple of 128"},
                 {"port = \"http\"", "invalid port: http"}}) {
            const std::string error =
                parse_raw_error({"infernix-serve", "model.ninfer", "--config", write_config(text)});
            failures += check(error.find(expected) != std::string::npos,
                              ("--config did not reject " + text + " with: " + expected).c_str());
        }

        // Every option the help lists is a --config key with the command line's arity.
        const std::string help = serve_usage_text("infernix-serve");
        std::set<std::string> listed;
        for (std::size_t at = help.find("--"); at != std::string::npos;
             at             = help.find("--", at + 2)) {
            std::size_t end = at + 2;
            while (end < help.size() && ((help[end] >= 'a' && help[end] <= 'z') ||
                                         (help[end] >= '0' && help[end] <= '9') ||
                                         help[end] == '-')) {
                ++end;
            }
            listed.insert(help.substr(at, end - at));
        }
        listed.erase("--help");
        listed.erase("--config");
        listed.erase("--experts");
        failures += check(listed.contains("--port") && listed.contains("--greedy") &&
                              listed.contains("--claude-code-prompt"),
                          "the help lists no options to compare with --config");
        for (const std::string& option : listed) {
            const bool takes_value = parse_raw_error({"infernix-serve", "model.ninfer", option})
                                         .ends_with(option + " needs a value");
            const std::string key   = option.substr(2);
            const std::string error = parse_raw_error(
                {"infernix-serve", "model.ninfer", "--config",
                 write_config(takes_value ? key + " = \"1\"\n" : key + " = true\n")});
            failures += check(error.find("unknown option") == std::string::npos &&
                                  error.find("is a flag") == std::string::npos &&
                                  error.find("takes a string") == std::string::npos &&
                                  error.find("invalid TOML") == std::string::npos &&
                                  error.find("has no parser") == std::string::npos,
                              ("--config does not accept the serve option " + option).c_str());
        }
        std::error_code ignored;
        std::filesystem::remove(config, ignored);
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
