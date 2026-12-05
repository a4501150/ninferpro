#include "options.h"
#include "test_temp_path.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// Replaces the scratch --config file's contents and returns its path.
std::string write_config(const std::string& text) {
    const std::filesystem::path path =
        infernix::test::unique_temp_path("infernix-cli-options-config.toml");
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
    return path.string();
}

infernix::cli::Options parse_raw(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return infernix::cli::parse_options(static_cast<int>(argv.size()), argv.data());
}

// Complete explicit baseline required for CLI option tests; later arguments override earlier ones.
std::vector<std::string> base_cli_args(std::initializer_list<std::string> extra = {},
                                       bool include_experts                     = true) {
    std::vector<std::string> args{
        "infernix",
        "model.ninfer",
        "--prompt",
        "hello",
        "--kv-dtype",
        "int8",
        "--max-context",
        "2048",
        "--kv-capacity",
        "2048",
        "--prefill-chunk",
        "4096",
        "--cpu-expert-workers",
        "14",
        "--cpu-expert-jobs",
        "16",
        "--cpu-pcie-share",
        "128",
        "--spec",
        "none",
        "--no-vision",
    };
    if (include_experts) {
        args.emplace_back("--experts");
        args.emplace_back("vram=all");
    }
    args.insert(args.end(), extra.begin(), extra.end());
    return args;
}

infernix::cli::Options parse(std::initializer_list<std::string> extra = {}) {
    return parse_raw(base_cli_args(extra));
}

std::string parse_raw_error(std::vector<std::string> arguments) {
    try {
        (void)parse_raw(std::move(arguments));
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

bool rejects(const std::function<void()>& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::string base_cli_toml() {
    return "model = \"from-file.infernix\"\n"
           "kv-dtype = \"int8\"\n"
           "max-context = 4096\n"
           "kv-capacity = 4096\n"
           "experts = \"vram=all\"\n"
           "prefill-chunk = 4096\n"
           "cpu-expert-workers = 14\n"
           "cpu-expert-jobs = 16\n"
           "cpu-pcie-share = \"128\"\n"
           "spec = \"none\"\n"
           "vision = false\n";
}

} // namespace

int run_tests() {
    int failures = 0;

    // Fail-fast: omitting any required core parameter is rejected and names the missing flag.
    {
        const std::vector<std::pair<std::string, std::string>> required_flags{
            {"--kv-dtype", "--kv-dtype"},
            {"--max-context", "--max-context"},
            {"--kv-capacity", "--kv-capacity"},
            {"--experts", "--experts"},
            {"--prefill-chunk", "--prefill-chunk"},
            {"--cpu-expert-workers", "--cpu-expert-workers"},
            {"--cpu-expert-jobs", "--cpu-expert-jobs"},
            {"--cpu-pcie-share", "--cpu-pcie-share"},
            {"--spec", "--spec"},
            {"--no-vision", "--vision/--no-vision"},
        };
        for (const auto& [drop_flag, expected_name] : required_flags) {
            std::vector<std::string> base = base_cli_args();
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
                              ("CLI failed to reject missing " + drop_flag).c_str());
        }
        // Conditional required parameters: --draft-tokens with --spec != none, --vision-offload
        // with --vision, and --ngram-residency with --ngram-volume.
        failures += check(parse_raw_error(base_cli_args({"--spec", "mtp"})).find("--draft-tokens") !=
                              std::string::npos,
                          "CLI accepted --spec mtp without --draft-tokens");
        failures += check(parse_raw_error(base_cli_args({"--vision"})).find("--vision-offload") !=
                              std::string::npos,
                          "CLI accepted --vision without --vision-offload");
        failures += check(parse_raw_error(base_cli_args({"--ngram-volume", "m.ngram"}))
                                  .find("--ngram-residency") != std::string::npos,
                          "CLI accepted --ngram-volume without --ngram-residency");
    }

    const auto choice = parse({"--choice", "", "--choice", "a|b", "--choice", "你好"});
    failures += check(choice.choices == std::vector<std::string>{"", "a|b", "你好"},
                      "choice flags changed literal text or order");
    failures += check(parse({"--regex", ""}).regex == "",
                      "empty regex must be distinct from no regex");
    failures += check(rejects([] { (void)parse({"--regex", "", "--choice", "yes"}); }),
                      "regex and choice were accepted together");
    failures += check(rejects([] { (void)parse({"--regex", "a", "--json-object"}); }),
                      "regex and JSON were accepted together");
    failures += check(parse({"--expert-tail-skip", "8"}).expert_tail_skip == 8,
                      "--expert-tail-skip did not parse");
    const auto cpu_offload = parse({"--cpu-expert-workers", "14", "--cpu-expert-jobs", "16",
                                    "--cpu-pcie-share", "128,104@4"});
    failures += check(cpu_offload.cpu_expert_workers == 14U && cpu_offload.cpu_expert_jobs == 16U &&
                          cpu_offload.cpu_pcie_share == "128,104@4",
                      "CPU offload CLI options did not parse");
    failures += check(rejects([] { (void)parse({"--cpu-pcie-share", "300"}); }),
                      "--cpu-pcie-share accepted an out-of-range value");
    // Static options reject "auto" everywhere except --draft-tokens.
    for (const char* flag : {"--kv-capacity", "--prefill-chunk", "--experts", "--expert-ram-mib",
                             "--cpu-expert-workers", "--cpu-expert-jobs", "--cpu-pcie-share",
                             "--vram-headroom-mib", "--spec-min-p"}) {
        failures += check(rejects([&] { (void)parse({flag, "auto"}); }),
                          (std::string("CLI accepted legacy 'auto' for ") + flag).c_str());
    }
    failures += check(rejects([] { (void)parse({"--ngram-volume", "m.ngram", "--ngram-residency", "auto"}); }),
                      "CLI accepted legacy 'auto' for --ngram-residency");
    // Shared engine placement options now reach CLI identically to infernix-serve.
    const auto placement = parse({"--experts", "vram=60%,ram=25%,ssd=15%", "--expert-swap", "off",
                                  "--prefill-expert-stream", "off"});
    failures += check(placement.experts == "vram=60%,ram=25%,ssd=15%" && !placement.expert_swap &&
                          !placement.prefill_expert_stream,
                      "shared expert placement flags did not reach CLI options");
    const auto gated = parse({"--spec", "mtp", "--draft-tokens", "3", "--spec-min-p", "0.7"});
    failures += check(gated.speculative.draft_min_p == 0.7F,
                      "--spec-min-p lost its probability");
    failures += check(
        rejects([] { (void)parse({"--spec", "dflash", "--draft-tokens", "3", "--spec-min-p", "0.5"}); }),
        "--spec-min-p was accepted without MTP");
    failures += check(
        rejects([] { (void)parse({"--spec", "mtp", "--draft-tokens", "3", "--spec-min-p", "2"}); }),
        "--spec-min-p accepted a value above 1");
    failures += check(infernix::cli::usage_text("infernix").find("--spec-min-p") != std::string::npos,
                      "CLI help omits --spec-min-p");
    const auto looped = parse({"--loop-adapter", "ckpt.safetensors", "--loop-passes", "3",
                               "--loop-cd-omega", "-0.2"});
    failures += check(looped.loop_adapter_path == std::filesystem::path("ckpt.safetensors") &&
                          looped.loop_passes == 3U && looped.loop_cd_omega.has_value() &&
                          (*looped.loop_cd_omega > -0.21F && *looped.loop_cd_omega < -0.19F),
                      "--loop-adapter / --loop-passes / --loop-cd-omega did not parse");
    failures += check(rejects([] { (void)parse({"--loop-passes", "2"}); }),
                      "--loop-passes accepted without --loop-adapter");
    failures += check(rejects([] { (void)parse({"--loop-cd-omega", "0.2"}); }),
                      "--loop-cd-omega accepted without --loop-adapter");
    failures += check(rejects([] { (void)parse({"--loop-adapter", "a.safetensors", "--loop-passes", "1"}); }),
                      "--loop-passes accepted value below 2");
    failures += check(rejects([] { (void)parse({"--loop-adapter", "a.safetensors", "--loop-passes", "9"}); }),
                      "--loop-passes accepted value above 8");
    failures += check(infernix::cli::usage_text("infernix").find("--loop-adapter") != std::string::npos,
                      "CLI help omits --loop-adapter");
    failures += check(parse({"--grammar-file", "answer.gbnf"}).grammar_path == "answer.gbnf",
                      "grammar file argument was lost");
    failures += check(parse({"--json-object"}).json_object, "JSON object CLI option lost");
    failures += check(parse({"--json-schema-file", "answer.json"}).json_schema_path == "answer.json",
                      "schema file CLI option lost");
    failures += check(rejects([] { (void)parse({"--json-object", "--grammar-file", "a.gbnf"}); }),
                      "conflicting CLI constraints accepted");
    failures += check(infernix::EngineOptions{}.rope_yarn_factor == 1.0F,
                      "Engine YaRN must default off");
    failures += check(parse().rope_yarn_factor == 1.0F, "CLI YaRN must default off");
    for (const auto* factor : {"1", "2.5", "4"}) {
        const auto yarn = parse({"--rope-yarn-factor", factor});
        failures += check(yarn.rope_yarn_factor == std::stof(factor) && yarn.max_context == 2048 &&
                              yarn.kv_capacity == 2048,
                          "YaRN must preserve factor without growing context or KV");
    }
    for (const auto* factor : {"0", "0.99", "4.01", "-1", "nan", "inf", "-inf", "1e999", "2x", ""}) {
        failures += check(rejects([&] { (void)parse({"--rope-yarn-factor", factor}); }),
                          "invalid YaRN factor accepted");
    }
    failures += check(rejects([] { (void)parse({"--rope-yarn-factor"}); }),
                      "missing YaRN factor accepted");
    failures += check(infernix::cli::usage_text("infernix").find("--rope-yarn-factor") !=
                          std::string::npos,
                      "CLI help omits YaRN");
    for (const auto* backend : {"mtp", "dflash", "dflash2"}) {
        for (unsigned width = 0; width <= 63; ++width) {
            const auto mixed = parse({"--spec", backend, "--draft-tokens", "5",
                                      "--ngram-draft-tokens", std::to_string(width)});
            failures += check(mixed.speculative.draft_tokens == 5 &&
                                  mixed.speculative.ngram_draft_tokens == width,
                              "CLI failed to preserve independent neural/ngram widths");
        }
        failures += check(rejects([&] {
                              (void)parse({"--spec", backend, "--draft-tokens", "5",
                                           "--ngram-draft-tokens", "64"});
                          }),
                          "CLI admitted unsupported ngram width");
    }
    failures += check(infernix::cli::usage_text("infernix-cli").find("--ngram-draft-tokens 1..63") !=
                          std::string::npos,
                      "CLI help has a stale ngram width limit");
    failures += check(parse({"--ngram-draft-tokens", "0"}).speculative.ngram_draft_tokens == 0,
                      "explicit ngram-off must not require a neural backend");
    const auto ngram =
        parse({"--spec", "dflash2", "--draft-tokens", "5", "--ngram-draft-tokens", "15"});
    failures +=
        check(ngram.speculative.ngram_draft_tokens == 15 && ngram.speculative.draft_tokens == 5,
              "CLI ngram widths changed");
    const auto mtp_ngram =
        parse({"--spec", "mtp", "--draft-tokens", "5", "--ngram-draft-tokens", "1"});
    failures += check(mtp_ngram.speculative.draft_tokens == 5 &&
                          mtp_ngram.speculative.ngram_draft_tokens == 1,
                      "CLI narrow ngram/wide MTP pair changed");
    failures += check(rejects([] {
                          (void)parse({"--spec", "mtp", "--draft-tokens", "8",
                                       "--ngram-draft-tokens", "15"});
                      }),
                      "CLI admitted unsupported MTP neural width");
    const auto mtp_auto = parse({"--spec", "mtp", "--draft-tokens", "auto"});
    failures += check(mtp_auto.speculative.draft_tokens_auto && mtp_auto.speculative.draft_tokens == 0,
                      "CLI did not select the automatic MTP draft length");
    const auto mtp_fixed = parse({"--spec", "mtp", "--draft-tokens", "7"});
    failures += check(!mtp_fixed.speculative.draft_tokens_auto && mtp_fixed.speculative.draft_tokens == 7,
                      "CLI did not keep a fixed MTP draft length of 7");
    for (const auto* rejected : {"dflash", "Auto"}) {
        const std::string backend = std::string(rejected) == "Auto" ? "mtp" : rejected;
        const std::string tokens  = std::string(rejected) == "Auto" ? "Auto" : "auto";
        failures += check(rejects([&] {
                              (void)parse({"--spec", backend, "--draft-tokens", tokens});
                          }),
                          ("CLI admitted --draft-tokens " + tokens + " with --spec " + backend).c_str());
    }
    const auto companion = parse({"--spec", "dflash2", "--draft-tokens", "auto", "--draft-model",
                                  "drafter.infernix", "--lm-head-draft"});
    failures += check(companion.speculative.draft_model == std::filesystem::path("drafter.infernix") &&
                          companion.speculative.draft_tokens_auto &&
                          companion.speculative.proposal_head == infernix::ProposalHead::Optimized,
                      "CLI did not keep --draft-model, --draft-tokens auto and --lm-head-draft");
    failures += check(rejects([] {
                          (void)parse({"--spec", "mtp", "--draft-tokens", "3", "--draft-model",
                                       "drafter.infernix"});
                      }),
                      "CLI admitted --draft-model without --spec dflash2");
    failures += check(infernix::cli::usage_text("infernix-cli").find("--draft-model FILE") !=
                          std::string::npos,
                      "CLI help omits --draft-model");
    const infernix::cli::Options configured = parse({"--thinking-budget", "37"});
    failures += check(configured.thinking_budget == 37,
                      "--thinking-budget did not preserve its positive value");
    failures += check(infernix::cli::usage_text("infernix-cli").find("--thinking-budget") !=
                          std::string::npos,
                      "CLI help omits --thinking-budget");
    failures += check(rejects([] { (void)parse({"--thinking-budget", "0"}); }),
                      "zero --thinking-budget was accepted");
    failures += check(rejects([] { (void)parse({"--thinking-budget", "8", "--no-thinking"}); }),
                      "--thinking-budget was accepted with --no-thinking");
    const infernix::cli::Options with_effort =
        parse({"--thinking-budget", "8", "--reasoning-effort", "medium"});
    failures += check(with_effort.thinking_budget == 8 && with_effort.reasoning_effort,
                      "thinking budget did not coexist with reasoning effort");
    const infernix::cli::Options dflash_vision = parse(
        {"--vision", "--vision-offload", "on", "--spec", "dflash", "--draft-tokens", "7"});
    failures += check(dflash_vision.enable_vision &&
                          dflash_vision.speculative.backend == infernix::SpeculativeBackend::DFlash &&
                          dflash_vision.speculative.draft_tokens == 7,
                      "CLI did not preserve the combined DFlash and Vision startup features");
    const infernix::cli::Options offload =
        parse({"--vision", "--vision-offload", "on", "--vision-max-merged", "512"});
    failures += check(offload.enable_vision && offload.vision_offload,
                      "--vision-offload on did not reach CLI options");
    failures += check(offload.vision_max_merged_tokens == 512,
                      "--vision-max-merged did not preserve its value");
    failures += check(!parse({"--vision", "--vision-offload", "on", "--vision-offload", "off"})
                           .vision_offload,
                      "--vision-offload off did not reach CLI options");
    failures += check(rejects([] { (void)parse({"--vision", "--vision-offload", "auto"}); }),
                      "--vision-offload accepted legacy auto");
    failures += check(infernix::cli::usage_text("infernix-cli").find("--vision-offload") !=
                          std::string::npos,
                      "CLI help omits --vision-offload");
    failures += check(rejects([] { (void)parse({"--vision", "--vision-offload", "overlay"}); }),
                      "--vision-offload accepted a value other than on or off");
    failures += check(rejects([] { (void)parse({"--vision-max-merged", "33"}); }),
                      "--vision-max-merged below 64 was accepted");
    failures += check(rejects([] { (void)parse({"--vision-max-merged", "40000"}); }),
                      "--vision-max-merged above 32768 was accepted");
    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto dflash2 = parse({"--spec", "dflash2", "--draft-tokens", std::to_string(k)});
        failures += check(dflash2.speculative.backend == infernix::SpeculativeBackend::DFlash2 &&
                              dflash2.speculative.draft_tokens == k,
                          "CLI did not preserve the DFlash2 draft count");
    }
    for (const auto k : {0U, 16U}) {
        failures += check(rejects([&] {
                              (void)parse({"--spec", "dflash2", "--draft-tokens", std::to_string(k)});
                          }),
                          "CLI accepted an unsupported DFlash2 draft count");
    }
    const infernix::cli::Options nvfp4 = parse({"--kv-dtype", "nvfp4"});
    failures += check(parse().logits_dtype == infernix::LogitsDtype::FP32,
                      "CLI logits are not FP32 by default");
    failures += check(parse({"--logits-dtype", "bf16"}).logits_dtype == infernix::LogitsDtype::BF16,
                      "--logits-dtype bf16 did not select BF16 logits");
    failures += check(rejects([] { (void)parse({"--logits-dtype", "fp16"}); }),
                      "CLI accepted --logits-dtype fp16");
    failures += check(nvfp4.kv_cache == infernix::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const infernix::cli::Options k8v4 = parse({"--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == infernix::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    failures += check(parse({"--kv-dtype", "vq2"}).kv_cache == infernix::KvCacheStorage::Vq2,
                      "--kv-dtype vq2 did not select 2-bit vector KV");
    failures += check(parse({"--kv-dtype", "k4v2"}).kv_cache == infernix::KvCacheStorage::Q4KeyVq2Value,
                      "--kv-dtype k4v2 did not select 4-bit K / 2-bit V KV");
    const std::string help = infernix::cli::usage_text("infernix-cli");
    failures +=
        check(help.find("nvfp4") != std::string::npos && help.find("k8v4") != std::string::npos &&
                  help.find("vq2") != std::string::npos && help.find("k4v2") != std::string::npos,
              "CLI help omits a production KV storage mode");
    failures += check(help.find("prefill-8bit-pv") == std::string::npos,
                      "CLI help still lists the removed 8-bit prefill P*V flags");
    failures += check(k8v4.prefill_split_workspace_mib == infernix::kDefaultPrefillSplitWorkspaceMiB,
                      "the CLI prompt split workspace must default to its product default");
    failures += check(parse({"--prefill-split-workspace-mib", "384"}).prefill_split_workspace_mib == 384,
                      "--prefill-split-workspace-mib was not parsed");
    failures += check(rejects([] { (void)parse({"--prefill-split-workspace-mib", "16385"}); }),
                      "a CLI prompt split workspace above 16384 MiB was accepted");
    failures += check(help.find("--prefill-split-workspace-mib") != std::string::npos,
                      "CLI help omits --prefill-split-workspace-mib");
    const infernix::cli::Options logging = parse({"--log-level", "debug"});
    failures += check(logging.log_level == infernix::product::LogLevel::Debug,
                      "CLI log level was not parsed");
    failures += check(help.find("--log-level") != std::string::npos,
                      "CLI help omits the log-level control");
    failures += check(help.find("--log-colours") != std::string::npos,
                      "CLI help omits the log-colours control");
    failures += check(help.find("--vram-headroom-mib") != std::string::npos,
                      "CLI help omits the VRAM headroom control");
    failures += check(help.find("--expert-ram-mib") != std::string::npos,
                      "CLI help omits the expert RAM control");
    failures += check(parse_raw(base_cli_args({"--expert-ram-mib", "40960"},
                                              /*include_experts=*/false))
                              .expert_ram_bytes == (40960ULL << 20),
                      "--expert-ram-mib must parse a MiB count");
    failures += check(rejects([] { (void)parse({"--expert-ram-mib", "40960"}); }),
                      "--expert-ram-mib must conflict with --experts");
    failures += check(rejects([] { (void)parse({"--expert-ram-mib", "0"}); }),
                      "--expert-ram-mib must reject zero");
    const char* const cli_help_sections[] = {"CONTEXT", "KV CACHE", "SPECULATIVE DECODING",
                                             "SAMPLING", "VISION", "LOGGING"};
    for (const char* section : cli_help_sections) {
        failures += check(help.find(section) != std::string::npos, "CLI help omits a category");
    }
    failures += check(rejects([] { (void)parse({"--log-level", "verbose"}); }),
                      "CLI accepted an unknown log level");
    failures += check(rejects([] { (void)parse({"--top-k", "21"}); }),
                      "CLI accepted top_k beyond the executable candidate domain");

    // --expert-state: Default uses artifact + .expert-state, "off" disables, explicit names path.
    failures += check(parse().expert_state_mode == infernix::product::ExpertStateMode::Default,
                      "CLI expert state must default to ExpertStateMode::Default");
    const auto state_off = parse({"--expert-state", "off"});
    failures += check(state_off.expert_state_mode == infernix::product::ExpertStateMode::Off &&
                          state_off.expert_state_path.empty(),
                      "CLI --expert-state off must disable the saved state");
    const auto state_file = parse({"--expert-state", "cache.state"});
    failures += check(state_file.expert_state_mode == infernix::product::ExpertStateMode::Explicit &&
                          state_file.expert_state_path == "cache.state",
                      "CLI --expert-state FILE must name the file");
    failures += check(parse().expert_stripe_path.empty(), "CLI expert stripe must default to none");
    failures += check(parse({"--expert-stripe", "D:/m.stripe"}).expert_stripe_path == "D:/m.stripe",
                      "CLI --expert-stripe FILE must name the file");

    // --config FILE: the model and options from a TOML file; [cli] overrides the top level, [serve]
    // is infernix-serve's and is not read here, repeatable options take arrays, and the command
    // line overrides the file.
    {
        const std::string config = write_config(base_cli_toml() +
                                                "stop = [\"END\", \"STOP\"]\n"
                                                "choice = [\"yes\", \"no\"]\n"
                                                "greedy = true\n"
                                                "[cli]\n"
                                                "prompt = \"hello there\"\n"
                                                "max-context = 8192\n"
                                                "kv-capacity = 8192\n"
                                                "[serve]\n"
                                                "port = 9000\n");
        const auto from_file = parse_raw({"infernix", "--config", config});
        failures += check(from_file.artifact_path == "from-file.infernix" &&
                              from_file.prompt == "hello there" && from_file.max_context == 8192 &&
                              from_file.kv_cache == infernix::KvCacheStorage::Int8Group64 &&
                              from_file.stop_strings.size() == 2 &&
                              from_file.stop_strings[1].text == "STOP" &&
                              from_file.choices == std::vector<std::string>{"yes", "no"} &&
                              from_file.greedy && from_file.sampling_overrides.temperature == 0.0F &&
                              from_file.config_path == config,
                          "CLI --config values did not reach the options");
        const auto example = parse_raw(
            {"infernix", "--config", std::string(INFERNIX_SOURCE_DIR) + "/infernix.example.toml"});
        failures += check(std::filesystem::path(example.artifact_path).extension() == ".infernix" &&
                              example.max_context == 32768 && example.max_new == 1024 &&
                              !example.prompt.empty(),
                          "infernix.example.toml does not configure infernix as written");
        // Every checked-in profile under configs/*.toml also configures infernix CLI directly.
        {
            const std::filesystem::path configs_dir =
                std::filesystem::path(INFERNIX_SOURCE_DIR) / "configs";
            std::size_t checked = 0;
            for (const auto& entry : std::filesystem::directory_iterator(configs_dir)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".toml") { continue; }
                const auto profile =
                    parse_raw({"infernix", "--config", entry.path().string(), "--prompt", "hi"});
                failures += check(!profile.artifact_path.empty() && profile.max_context > 0,
                                  ("checked-in profile did not configure infernix CLI: " +
                                   entry.path().string())
                                      .c_str());
                // CLI overrides --spec none and --no-vision cleanly tear down TOML spec/vision.
                const auto no_spec_vision = parse_raw({"infernix", "--config", entry.path().string(),
                                                       "--prompt", "hi", "--spec", "none",
                                                       "--no-vision"});
                failures += check(no_spec_vision.speculative.backend == infernix::SpeculativeBackend::None &&
                                      !no_spec_vision.enable_vision,
                                  "CLI --spec none / --no-vision did not override TOML cleanly");
                ++checked;
            }
            failures += check(checked >= 3, "expected checked-in profiles under configs/");
        }
        const auto overridden = parse_raw(
            {"infernix", "cmd.infernix", "--config", config, "--max-context", "1024", "--stop", "HALT"});
        failures += check(overridden.artifact_path == "cmd.infernix" && overridden.max_context == 1024 &&
                              overridden.stop_strings.size() == 3,
                          "the CLI command line did not override --config, or repeated values replaced");
        if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
            const std::string expected_home(home);
            const auto expanded = parse_raw(
                {"infernix", "--config",
                 write_config("model = \"~/models/a.infernix\"\n"
                              "chat-template = \"~/tpl.jinja\"\n"
                              "kv-dtype = \"int8\"\n"
                              "max-context = 2048\n"
                              "kv-capacity = 2048\n"
                              "experts = \"vram=all\"\n"
                              "prefill-chunk = 4096\n"
                              "cpu-expert-workers = 14\n"
                              "cpu-expert-jobs = 16\n"
                              "cpu-pcie-share = \"128\"\n"
                              "spec = \"none\"\n"
                              "vision = false\n"
                              "[cli]\n"
                              "prompt = \"~/literal-prompt\"\n")});
            failures += check(expanded.artifact_path == expected_home + "/models/a.infernix" &&
                                  expanded.chat_template_path == expected_home + "/tpl.jinja" &&
                                  expanded.prompt == "~/literal-prompt",
                              "leading ~/ expansion failed on CLI path options or touched prompt");
        }
        for (const auto& [text, expected] : std::vector<std::pair<std::string, std::string>>{
                 {"prompt = \"x\"\nport = 9000", "unknown option 'port'"},
                 {"prompt = \"x\"\nmax-new = [1, 2]", "'max-new' takes one value, not an array"},
                 {"prompt = \"x\"\n[cli]\nmodel = 1", "'model' takes the artifact path as a string"},
                 {"prompt = \"x\"", "a model path (.infernix or .ninfer) is required"}}) {
            const std::string error = parse_raw_error({"infernix", "--config", write_config(text)});
            failures += check(error.find(expected) != std::string::npos,
                              ("CLI --config did not reject \"" + text + "\" with: " + expected).c_str());
        }

        // Every option the help lists is a --config key with the command line's arity.
        const std::string usage = infernix::cli::usage_text("infernix");
        std::set<std::string> listed;
        for (std::size_t at = usage.find("--"); at != std::string::npos;
             at             = usage.find("--", at + 2)) {
            std::size_t end = at + 2;
            while (end < usage.size() && ((usage[end] >= 'a' && usage[end] <= 'z') ||
                                          (usage[end] >= '0' && usage[end] <= '9') ||
                                          usage[end] == '-')) {
                ++end;
            }
            listed.insert(usage.substr(at, end - at));
        }
        listed.erase("--config");
        listed.erase("--experts");
        failures += check(listed.contains("--prompt") && listed.contains("--greedy") &&
                              listed.contains("--stop"),
                          "the CLI help lists no options to compare with --config");
        for (const std::string& option : listed) {
            const std::string direct = parse_raw_error({"infernix", "model.ninfer", option});
            const bool takes_value   = direct.ends_with(option + " needs a value");
            const std::string key    = option.substr(2);
            const std::string error  = parse_raw_error(
                {"infernix", "model.ninfer", "--config",
                  write_config(takes_value ? key + " = \"1\"\n" : key + " = true\n")});
            failures += check(error.find("unknown option") == std::string::npos &&
                                  error.find("is a flag") == std::string::npos &&
                                  error.find("takes a string") == std::string::npos &&
                                  error.find("invalid TOML") == std::string::npos &&
                                  error.find("has no parser") == std::string::npos,
                              ("CLI --config does not accept the option " + option).c_str());
        }
        std::error_code ignored;
        std::filesystem::remove(config, ignored);
    }
    return failures == 0 ? 0 : 1;
}

int main() {
    try {
        return run_tests();
    } catch (const std::exception& error) {
        std::cerr << "Unexpected CLI test exception: " << error.what() << '\n';
        return 1;
    }
}
