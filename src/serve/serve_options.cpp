#include "serve/serve_options.h"

#include "product/config/config_file.h"
#include "product/config/engine_config.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

using ServeOptionArity = product::ConfigOption;

// Serve-only options; shared engine options live in product::find_engine_config_option().
constexpr std::array kServeOnlyOptions{
    ServeOptionArity{"--host"},
    ServeOptionArity{"--port"},
    ServeOptionArity{"--api-key"},
    ServeOptionArity{"--model-id"},
    ServeOptionArity{"--served-model-name", true, true},
    ServeOptionArity{"--claude-code-prompt"},
    ServeOptionArity{"--max-concurrency"},
    ServeOptionArity{"--max-pending-requests"},
    ServeOptionArity{"--pending-timeout-ms"},
    ServeOptionArity{"--keep-alive-timeout-sec"},
    ServeOptionArity{"--max-http-clients"},
    ServeOptionArity{"--prefill-chunk-beside-decode"},
    ServeOptionArity{"--context-cost-presets"},
    ServeOptionArity{"--log-stats-interval-ms"},
    ServeOptionArity{"--log-colours"},
    ServeOptionArity{"--log-stats-panel"},
    ServeOptionArity{"--log-file"},
    ServeOptionArity{"--max-request-mib"},
    ServeOptionArity{"--media-cache-mib"},
    ServeOptionArity{"--media-live-mib"},
    ServeOptionArity{"--media-preprocess-threads"},
    ServeOptionArity{"--device-snapshot-slots"},
    ServeOptionArity{"--cache-taps-per-request"},
    ServeOptionArity{"--cache-tap-ladder"},
    ServeOptionArity{"--prefix-cache-file"},
    ServeOptionArity{"--prefix-cache-save-mins"},
    ServeOptionArity{"--prefix-cache-disk"},
    ServeOptionArity{"--prefix-cache-disk-gib"},
    ServeOptionArity{"--no-queue-holds", false},
    ServeOptionArity{"--cache-tool-hold-secs"},
    ServeOptionArity{"--cache-host-state"},
    ServeOptionArity{"--cache-tap-min-gap"},
    ServeOptionArity{"--host-context-mib"},
    ServeOptionArity{"--request-log-jsonl"},
    ServeOptionArity{"--request-log-max-mib"},
    ServeOptionArity{"--request-log-keep"},
    ServeOptionArity{"--route-trace"},
    ServeOptionArity{"--response-store-max-records"},
    ServeOptionArity{"--response-store-max-mib"},
    ServeOptionArity{"--ngram-archive-mib"},
    ServeOptionArity{"--ngram-session-mib"},
    ServeOptionArity{"--ngram-native-sessions", false},
    ServeOptionArity{"--default-max-tokens"},
    ServeOptionArity{"--default-thinking-budget"},
    ServeOptionArity{"--thinking-budget-message"},
    ServeOptionArity{"--end-in-thinking"},
    ServeOptionArity{"--no-prefix-reuse", false},
    ServeOptionArity{"--preserve-thinking", false},
    ServeOptionArity{"--tolerant-tool-calls", false},
    ServeOptionArity{"--cors", false},
    ServeOptionArity{"--usage-chunk-choice", false},
    ServeOptionArity{"--debug"},
};

const ServeOptionArity* find_option(std::string_view name) noexcept {
    if (const ServeOptionArity* shared = product::find_engine_config_option(name)) { return shared; }
    const auto found =
        std::find_if(kServeOnlyOptions.begin(), kServeOnlyOptions.end(),
                     [&](const ServeOptionArity& option) { return option.name == name; });
    return found == kServeOnlyOptions.end() ? nullptr : &*found;
}

// infernix-serve's --config: top-level keys and the [serve] table; [cli] is infernix's.
const product::ConfigProgram& serve_config_program() {
    static const product::ConfigProgram program{
        .table       = "serve",
        .other_table = "cli",
        .find_option = [](std::string_view name) { return find_option(name); },
    };
    return program;
}

// --debug: comma-separated DebugCategory names, or "all".
std::uint32_t parse_debug_categories(const char* text) {
    std::uint32_t mask = 0;
    std::string_view rest(text);
    for (;;) {
        const std::size_t comma     = rest.find(',');
        const std::string_view name = rest.substr(0, comma);
        const auto* found           = std::find_if(
            std::begin(kDebugCategories), std::end(kDebugCategories),
            [&](DebugCategory category) { return name == debug_category_name(category); });
        if (name == "all") {
            for (const DebugCategory category : kDebugCategories) {
                mask |= static_cast<std::uint32_t>(category);
            }
        } else if (found != std::end(kDebugCategories)) {
            mask |= static_cast<std::uint32_t>(*found);
        } else {
            throw std::invalid_argument("invalid --debug category '" + std::string(name) +
                                        "' (prefix-cache, disk, scheduler, all)");
        }
        if (comma == std::string_view::npos) { return mask; }
        rest = rest.substr(comma + 1);
    }
}

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.infernix> [options]\n"
           "       " +
           argv0 +
           " --config FILE [options]   (FILE gives the model and core parameters)\n"
           "\n"
           "Serves the OpenAI Responses/Chat Completions and Anthropic Messages APIs.\n"
           "Core engine, memory, offload, and networking parameters are required and must be\n"
           "passed explicitly (or as \"auto\" where supported) via --config TOML or CLI flags.\n"
           "  --help, -h                 show this help and exit\n"
           "  --config FILE              read options from a TOML file keyed by the long option\n"
           "                             names without the dashes, e.g. port = 8000,\n"
           "                             kv-dtype = \"int8\", vision = true (a flag takes true or\n"
           "                             false; a repeatable option an array); model = \"PATH\"\n"
           "                             names the artifact; keys in a [serve] table apply only\n"
           "                             here, [cli] only to infernix. Options on the command\n"
           "                             line override the file\n"
           "\n"
           "MODEL & CONTEXT\n"
           "  --max-context N            max context tokens per request (REQUIRED)\n"
           "  --max-concurrency N        max concurrent sequences, 1-8 (REQUIRED)\n"
           "  --prefill-chunk N|auto     prefill chunk size in tokens, multiple of 128 or auto\n"
           "                             (REQUIRED; auto: family tuned default)\n"
           "  --prefill-chunk-beside-decode N|auto\n"
           "                             prefill call size while another request decodes,\n"
           "                             multiple of 128 or auto (REQUIRED)\n"
           "  --prefill-split-workspace-mib N\n"
           "                             memory for splitting prompt attention across SMs\n"
           "                             (default " +
           std::to_string(kDefaultPrefillSplitWorkspaceMiB) +
           "; 128-384 recommended; 0: no splitting)\n"
           "  --no-cuda-graph            disable CUDA-graph decode rounds (on by default)\n"
           "  --default-max-tokens N     default max_tokens when a request omits it\n"
           "                             (default " +
           std::to_string(kDefaultMaxTokens) +
           ")\n"
           "  --default-thinking-budget N  cap model-origin thinking for enabled requests\n"
           "  --thinking-budget-message S  message fed to the model when it hits its thinking\n"
           "                             budget, replacing the built-in end-of-thinking notice\n"
           "  --reasoning-loop MODE      off (default), stop or conclude\n"
           "  --end-in-thinking MODE     refuse (default) or allow\n"
           "  --model-id ID              override the artifact metadata.name reported by\n"
           "                             /v1/models and required in request model fields\n"
           "  --served-model-name NAME   accept NAME beside the public model id in request model\n"
           "                             fields and list it in /v1/models; repeatable, comma-sep\n"
           "  --chat-template FILE       replace the artifact frontend chat template at startup\n"
           "  --claude-code-prompt as-sent|local\n"
           "                             Anthropic Messages from Claude Code system prompt mode\n"
           "  --ngram-volume FILE        Qwen3.8-Flash-Next n-gram embedding volume\n"
           "  --ngram-residency auto|ram|volume\n"
           "                             where the n-gram table lives (REQUIRED when\n"
           "                             --ngram-volume is set)\n"
           "  --expert-state FILE|off    expert-cache state file (default <artifact>.expert-state)\n"
           "  --expert-stripe FILE       expert stripe on a second drive for SSD reads\n"
           "  --context-cost-presets F   runtime context-cost preset file\n"
           "  --rope-yarn-factor F       runtime YaRN context extension factor, finite [1,4]\n"
           "                             (default 1)\n"
           "  --device N                 CUDA device ordinal (default 0)\n"
           "  --ram-headroom-mib N       physical Host RAM in MiB left free for the system\n"
           "                             (default " +
           std::to_string(kDefaultRamHeadroomBytes >> 20) +
           ")\n"
           "  --experts SPEC|auto        offloaded MoE three-tier expert placement (REQUIRED\n"
           "                             unless --expert-placement or --expert-ram-mib is set):\n"
           "                               auto | vram=60%,ram=25%,ssd=15% | vram=all\n"
           "  --expert-placement FILE    explicit (layer, expert) -> vram|ram|ssd placement file\n"
           "  --expert-swap on|off       adaptive LFRU-Blend expert swapping (default on)\n"
           "  --prefill-expert-stream on|off\n"
           "                             stream prefill non-resident experts by CE DMA (default on)\n"
           "  --expert-ram-mib N|auto    Host RAM cap in MiB for routed experts (default auto)\n"
           "  --expert-pin-mib N|auto    page-locked expert RAM cap in MiB (default auto)\n"
           "  --cpu-expert-workers N|auto\n"
           "                             CPU expert worker threads, 0 disables (REQUIRED)\n"
           "  --cpu-expert-jobs N|auto   max CPU-served misses per layer call, 0-512 (REQUIRED)\n"
           "  --cpu-pcie-share SPEC|auto host-memory misses kept on PCIe staging (REQUIRED:\n"
           "                             auto, N in 0..256, P%, or narrow,wide[@cols])\n"
           "\n"
           "KV CACHE\n"
           "  --kv-capacity N|auto       KV-cache capacity in tokens or auto (REQUIRED)\n"
           "  --vram-headroom-mib N|auto VRAM in MiB startup sizing leaves free (default auto)\n"
           "  --vram-past-budget         Windows: allow expert cache into OS budget reserve\n"
           "  --expert-tail-skip R       Qwen3.8-Flash-Next approximate tail skip rank 1-9 (0 off)\n"
           "  --kv-dtype T               KV storage (REQUIRED): bf16 | int8 | fp8 | nvfp4 | k8v4 |\n"
           "                             vq2 | k4v2\n"
           "  --logits-dtype T           fp32 (default) | bf16\n"
           "  --no-prefix-reuse          disable the prefix cache (cannot combine with options below)\n"
           "\n"
           "PREFIX CACHE\n"
           "  --host-context-mib N|auto  pinned Host pool in decimal MiB or auto (REQUIRED unless\n"
           "                             --no-prefix-reuse; auto scales with max-context & KV pool\n"
           "                             clamped to spare Host RAM; 0 = GPU/Disk only)\n"
           "  --prefix-cache-disk DIR    SSD tier directory (cuFile, Linux only)\n"
           "  --prefix-cache-disk-gib N|auto\n"
           "                             size of the SSD tier in GiB (auto: 64)\n"
           "  --prefix-cache-file PATH   Qwen3.5 Host tier persistence file\n"
           "  --prefix-cache-save-mins N periodic Host tier save interval in minutes\n"
           "  --device-snapshot-slots N|auto\n"
           "                             device state snapshot slots\n"
           "  --cache-taps-per-request N|auto\n"
           "                             new prefill snapshots per request\n"
           "  --cache-tap-ladder N|auto  ladder base in tokens for history snapshots\n"
           "  --cache-tap-min-gap N|auto minimum tokens between ladder snapshots\n"
           "  --no-queue-holds           disable queued-request prefix eviction holds\n"
           "  --cache-tool-hold-secs N|auto\n"
           "                             tool-call prefix hold duration in seconds (0-3600)\n"
           "  --cache-host-state fp32|fp24|bf16\n"
           "                             host tier recurrent state precision (default fp32)\n"
           "\n"
           "SPECULATIVE DECODING\n"
           "  --spec none|mtp|dflash|dflash2\n"
           "                             speculative decoding backend (REQUIRED)\n"
           "  --draft-tokens N|auto      drafts per round (REQUIRED when --spec != none)\n"
           "  --draft-model FILE         DFlash2 companion artifact\n"
           "  --lm-head-draft            use the optimized proposal head\n"
           "  --spec-min-p P|auto        minimum draft probability 0-1 or auto\n"
           "  --draft-tree-nodes auto|LIST\n"
           "                             dflash2 tree verification widths\n"
           "  --draft-tree-paths N       most branches per tree, 2-8 (default 8)\n"
           "  --ngram-draft-tokens N     propose N verified ngram copies per round, 1-63 (0 off)\n"
           "  --ngram-min-match N        minimum ngram match length, 4-64\n"
           "  --ngram-archive-mib N      MiB of retained source archive for ngram proposals\n"
           "  --ngram-session-mib N      MiB session-scoped ngram source budget (default 128)\n"
           "  --ngram-native-sessions    retain ngram sources across compaction\n"
           "\n"
           "VISION\n"
           "  --vision | --no-vision     explicitly enable or disable vision (REQUIRED; in TOML:\n"
           "                             vision = true | false)\n"
           "  --vision-offload auto|on|off\n"
           "                             keep the vision tower in pinned Host RAM (REQUIRED when\n"
           "                             --vision is set)\n"
           "  --vision-max-merged N      bound merged vision tokens, 64-32768 (default 32768)\n"
           "  --media-cache-mib N        retained decoded-media cache (default 1024; 0 disables)\n"
           "  --media-live-mib N         cap on live BF16 patch payloads (default 2048)\n"
           "  --media-preprocess-threads N  decode/preprocess workers (default 0 = auto, max 64)\n"
           "\n"
           "SAMPLING\n"
           "  --temperature F            sampling temperature (0-2)\n"
           "  --top-p F                  nucleus probability (0-1)\n"
           "  --top-k N                  keep the top N tokens (0-20)\n"
           "  --min-p F                  minimum token probability (0-1)\n"
           "  --presence-penalty F       -2 to 2\n"
           "  --frequency-penalty F      -2 to 2\n"
           "  --seed N                   fixed random seed\n"
           "  --greedy                   force temperature 0 (exact argmax)\n"
           "  --no-thinking              disable the thinking mode\n"
           "  --preserve-thinking        retain closed-turn assistant reasoning in later prompts\n"
           "  --tolerant-tool-calls      recover complete Qwen calls with malformed wrappers\n"
           "\n"
           "NETWORKING & RESOURCES\n"
           "  --host H                   listen address (REQUIRED)\n"
           "  --port P                   listen port, 1-65535 (REQUIRED)\n"
           "  --api-key KEY              require this key on every request (default: none)\n"
           "  --max-request-mib N        max request body in MiB (default 384)\n"
           "  --max-pending-requests N   max queued requests (default 16)\n"
           "  --pending-timeout-ms N     queue timeout in ms (default 30000)\n"
           "  --keep-alive-timeout-sec N HTTP keep-alive timeout in seconds, 1-3600 (default 360)\n"
           "  --max-http-clients N       ceiling on simultaneous open HTTP connections (default 64)\n"
           "  --request-log-jsonl FILE   append full-precision server/request records\n"
           "  --request-log-max-mib N    rotate FILE when it reaches N MiB\n"
           "  --request-log-keep N       rotated files kept, 0-1000 (default 4)\n"
           "  --route-trace FILE         write internal per-round expert route trace\n"
           "  --response-store-max-records N Responses-state record cap (default 1024)\n"
           "  --response-store-max-mib N Responses-state byte cap in MiB (default 256)\n"
           "  --log-stats-interval-ms N  throughput-log interval in ms (default 5000; 0 disables)\n"
           "  --log-colours on|off       colour console stats lines (default off)\n"
           "  --log-stats-panel on|off   pin session averages beneath console log (default on)\n"
           "  --log-level L              stderr verbosity (trace|debug|info|warning|error|critical|off)\n"
           "  --log-file PATH            also append timestamped log records to PATH\n"
           "  --debug LIST               Engine trace categories (prefix-cache,disk,scheduler,all)\n"
           "  --cors                     send permissive CORS headers for browser UIs\n"
           "  --usage-chunk-choice       emit zero-delta choice in streaming usage chunk\n";
}

const char* reasoning_loop_name(infernix::ReasoningLoopAction action) noexcept {
    switch (action) {
    case infernix::ReasoningLoopAction::Stop: return "stop";
    case infernix::ReasoningLoopAction::Conclude: return "conclude";
    case infernix::ReasoningLoopAction::Off: break;
    }
    return "off";
}

bool is_loopback_host(std::string_view host) noexcept {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        host = host.substr(1, host.size() - 2);
    }
    return host == "localhost" || host == "::1" || host.starts_with("127.");
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    options.context_cache.host_capacity = PolicyValue<std::size_t>::unset();
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key";
    }
    if (argc >= 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }

    product::ProgramArguments program =
        product::read_program_arguments(argc, argv, serve_config_program());
    if (program.model.empty()) {
        throw std::invalid_argument("artifact path is required: give it first on the command line or "
                                    "as `model` in the --config file");
    }
    options.artifact_path = product::expand_user_path(program.model);
    options.config_path   = std::move(program.config_path);
    options.config_arguments =
        product::redact_option_values(std::move(program.config_arguments), {"--api-key"});

    bool host_explicit               = false;
    bool port_explicit               = false;
    bool max_concurrency_explicit    = false;
    bool default_max_tokens_explicit = false;
    bool request_log_keep_explicit   = false;
    const char* cache_option_flag    = nullptr;

    const std::vector<std::string>& arguments = program.arguments;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string arg    = arguments[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= arguments.size()) {
                throw std::invalid_argument(std::string(flag) + " needs a value");
            }
            return arguments[i].c_str();
        };
        if (find_option(arg) == nullptr) { throw std::invalid_argument("unknown argument: " + arg); }
        if (product::parse_engine_config_option(options, arg, require_value)) { continue; }

        if (arg == "--host") {
            options.host  = require_value("--host");
            host_explicit = true;
            if (options.host.empty()) { throw std::invalid_argument("--host must not be empty"); }
        } else if (arg == "--port") {
            options.port  = product::parse_nonnegative_int(require_value("--port"), "port");
            port_explicit = true;
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--served-model-name") {
            const std::string value(require_value("--served-model-name"));
            std::size_t begin = 0;
            while (begin <= value.size()) {
                const std::size_t comma = value.find(',', begin);
                const std::size_t end   = comma == std::string::npos ? value.size() : comma;
                std::size_t first = begin, last = end;
                while (first < end && value[first] == ' ') { ++first; }
                while (last > first && value[last - 1] == ' ') { --last; }
                const std::string name = value.substr(first, last - first);
                if (name.empty()) {
                    throw std::invalid_argument("--served-model-name must not be empty");
                }
                options.served_model_names.push_back(name);
                if (comma == std::string::npos) { break; }
                begin = comma + 1;
            }
        } else if (arg == "--claude-code-prompt") {
            const std::string_view value = require_value("--claude-code-prompt");
            if (value == "as-sent") {
                options.claude_code_prompt = ClaudeCodePrompt::AsSent;
            } else if (value == "local") {
                options.claude_code_prompt = ClaudeCodePrompt::Local;
            } else {
                throw std::invalid_argument("--claude-code-prompt accepts as-sent or local");
            }
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                product::parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
            max_concurrency_explicit = true;
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(product::parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(product::parse_nonnegative_int(
                require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--keep-alive-timeout-sec") {
            options.keep_alive_timeout_sec = static_cast<std::uint32_t>(
                product::parse_nonnegative_int(require_value("--keep-alive-timeout-sec"),
                                               "keep-alive-timeout-sec"));
        } else if (arg == "--max-http-clients") {
            options.max_http_clients = static_cast<std::uint32_t>(
                product::parse_nonnegative_int(require_value("--max-http-clients"), "max-http-clients"));
        } else if (arg == "--prefill-chunk-beside-decode") {
            options.prefill_chunk_beside_decode = product::parse_prefill_chunk_policy(
                require_value("--prefill-chunk-beside-decode"), "--prefill-chunk-beside-decode");
        } else if (arg == "--context-cost-presets") {
            options.context_cost_presets =
                product::expand_user_path(require_value("--context-cost-presets"));
            if (options.context_cost_presets.empty()) {
                throw std::invalid_argument("--context-cost-presets must not be empty");
            }
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(product::parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--log-colours") {
            const std::string_view value = require_value("--log-colours");
            if (value == "on") {
                options.log_colours = true;
            } else if (value == "off") {
                options.log_colours = false;
            } else {
                throw std::invalid_argument("--log-colours accepts on or off");
            }
        } else if (arg == "--log-stats-panel") {
            const std::string_view value = require_value("--log-stats-panel");
            if (value == "on") {
                options.log_stats_panel = true;
            } else if (value == "off") {
                options.log_stats_panel = false;
            } else {
                throw std::invalid_argument("--log-stats-panel accepts on or off");
            }
        } else if (arg == "--log-file") {
            options.log_file = product::expand_user_path(require_value("--log-file"));
            if (options.log_file.empty()) {
                throw std::invalid_argument("--log-file needs a path");
            }
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                product::parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                product::parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                product::parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = product::parse_nonnegative_int(
                require_value("--media-preprocess-threads"), "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--device-snapshot-slots") {
            const char* raw = require_value("--device-snapshot-slots");
            options.context_cache.hybrid.device_snapshot_slots =
                std::string_view(raw) == "auto"
                    ? PolicyValue<std::uint32_t>::automatic()
                    : PolicyValue<std::uint32_t>::explicit_value(static_cast<std::uint32_t>(
                          product::parse_nonnegative_int(raw, "device-snapshot-slots")));
            cache_option_flag = "--device-snapshot-slots";
        } else if (arg == "--cache-taps-per-request") {
            const char* raw = require_value("--cache-taps-per-request");
            options.context_cache.hybrid.max_new_taps =
                std::string_view(raw) == "auto"
                    ? PolicyValue<std::uint32_t>::automatic()
                    : PolicyValue<std::uint32_t>::explicit_value(static_cast<std::uint32_t>(
                          product::parse_nonnegative_int(raw, "cache-taps-per-request")));
            cache_option_flag = "--cache-taps-per-request";
        } else if (arg == "--cache-tap-ladder") {
            const char* raw = require_value("--cache-tap-ladder");
            options.context_cache.hybrid.tap_ladder_tokens =
                std::string_view(raw) == "auto"
                    ? PolicyValue<std::uint32_t>::automatic()
                    : PolicyValue<std::uint32_t>::explicit_value(static_cast<std::uint32_t>(
                          product::parse_nonnegative_int(raw, "cache-tap-ladder")));
            cache_option_flag = "--cache-tap-ladder";
        } else if (arg == "--prefix-cache-file") {
            options.context_cache.hybrid.persistent_file =
                product::expand_user_path(require_value("--prefix-cache-file"));
            if (options.context_cache.hybrid.persistent_file.empty()) {
                throw std::invalid_argument("--prefix-cache-file must not be empty");
            }
            cache_option_flag = "--prefix-cache-file";
        } else if (arg == "--prefix-cache-disk") {
            options.context_cache.hybrid.disk_directory =
                product::expand_user_path(require_value("--prefix-cache-disk"));
            if (options.context_cache.hybrid.disk_directory.empty()) {
                throw std::invalid_argument("--prefix-cache-disk must not be empty");
            }
            cache_option_flag = "--prefix-cache-disk";
        } else if (arg == "--prefix-cache-disk-gib") {
            const char* raw = require_value("--prefix-cache-disk-gib");
            if (std::string_view(raw) == "auto") {
                options.context_cache.hybrid.disk_capacity_bytes =
                    PolicyValue<std::uint64_t>::automatic();
            } else {
                const int gib = product::parse_nonnegative_int(raw, "prefix-cache-disk-gib");
                if (gib == 0) {
                    throw std::invalid_argument("--prefix-cache-disk-gib must be positive");
                }
                options.context_cache.hybrid.disk_capacity_bytes =
                    PolicyValue<std::uint64_t>::explicit_value(static_cast<std::uint64_t>(gib)
                                                               << 30U);
            }
            cache_option_flag = "--prefix-cache-disk-gib";
        } else if (arg == "--prefix-cache-save-mins") {
            const int minutes = product::parse_nonnegative_int(
                require_value("--prefix-cache-save-mins"), "prefix-cache-save-mins");
            if (minutes == 0) {
                throw std::invalid_argument("--prefix-cache-save-mins must be positive");
            }
            options.context_cache.hybrid.persistent_save_interval = std::chrono::minutes(minutes);
            cache_option_flag                                     = "--prefix-cache-save-mins";
        } else if (arg == "--no-queue-holds") {
            options.context_cache.hybrid.queue_holds = false;
            cache_option_flag                        = "--no-queue-holds";
        } else if (arg == "--cache-tool-hold-secs") {
            const char* raw = require_value("--cache-tool-hold-secs");
            if (std::string_view(raw) == "auto") {
                options.context_cache.hybrid.tool_call_hold =
                    PolicyValue<std::chrono::milliseconds>::automatic();
            } else {
                const int seconds = product::parse_nonnegative_int(raw, "cache-tool-hold-secs");
                if (seconds > 3600) {
                    throw std::invalid_argument("--cache-tool-hold-secs must be in [0,3600]");
                }
                options.context_cache.hybrid.tool_call_hold =
                    PolicyValue<std::chrono::milliseconds>::explicit_value(
                        std::chrono::seconds(seconds));
            }
            cache_option_flag = "--cache-tool-hold-secs";
        } else if (arg == "--cache-host-state") {
            const std::string value = require_value("--cache-host-state");
            if (value == "fp32") {
                options.context_cache.hybrid.host_state_precision = HybridHostStatePrecision::Fp32;
            } else if (value == "fp24") {
                options.context_cache.hybrid.host_state_precision = HybridHostStatePrecision::Fp24;
            } else if (value == "bf16") {
                options.context_cache.hybrid.host_state_precision = HybridHostStatePrecision::Bf16;
            } else {
                throw std::invalid_argument("--cache-host-state must be fp32, fp24 or bf16");
            }
            cache_option_flag = "--cache-host-state";
        } else if (arg == "--cache-tap-min-gap") {
            const char* raw = require_value("--cache-tap-min-gap");
            options.context_cache.hybrid.tap_min_gap_tokens =
                std::string_view(raw) == "auto"
                    ? PolicyValue<std::uint32_t>::automatic()
                    : PolicyValue<std::uint32_t>::explicit_value(static_cast<std::uint32_t>(
                          product::parse_nonnegative_int(raw, "cache-tap-min-gap")));
            cache_option_flag = "--cache-tap-min-gap";
        } else if (arg == "--host-context-mib") {
            options.context_cache.host_capacity =
                product::parse_host_context_mib_policy(require_value("--host-context-mib"));
            cache_option_flag = "--host-context-mib";
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl =
                product::expand_user_path(require_value("--request-log-jsonl"));
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--request-log-max-mib") {
            const std::uint64_t mib =
                product::parse_u64(require_value("--request-log-max-mib"), "request-log-max-mib");
            if (mib == 0 || mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
                throw std::invalid_argument("--request-log-max-mib is out of range");
            }
            options.request_log_rotation.max_bytes = mib << 20;
        } else if (arg == "--request-log-keep") {
            const int keep = product::parse_nonnegative_int(require_value("--request-log-keep"),
                                                            "request-log-keep");
            if (keep > static_cast<int>(kMaximumRequestLogKeep)) {
                throw std::invalid_argument("--request-log-keep must be in [0,1000]");
            }
            options.request_log_rotation.keep = static_cast<std::uint32_t>(keep);
            request_log_keep_explicit         = true;
        } else if (arg == "--route-trace") {
            options.route_trace = product::expand_user_path(require_value("--route-trace"));
            if (options.route_trace.empty()) {
                throw std::invalid_argument("--route-trace must not be empty");
            }
        } else if (arg == "--response-store-max-records") {
            const int records = product::parse_nonnegative_int(
                require_value("--response-store-max-records"), "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib = product::parse_u64(require_value("--response-store-max-mib"),
                                                         "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--ngram-archive-mib" || arg == "--ngram-session-mib") {
            const auto mib = product::parse_u64(require_value(arg.c_str()), arg.c_str());
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("ngram archive capacity is out of range");
            }
            auto& bytes = arg == "--ngram-archive-mib" ? options.speculative.ngram_archive_bytes
                                                       : options.speculative.ngram_session_bytes;
            bytes       = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--ngram-native-sessions") {
            options.ngram_native_sessions = true;
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens = product::parse_nonnegative_int(
                require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--default-thinking-budget") {
            const std::uint64_t budget = product::parse_u64(
                require_value("--default-thinking-budget"), "default-thinking-budget");
            if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--default-thinking-budget is out of range");
            }
            options.default_thinking_budget = static_cast<std::uint32_t>(budget);
        } else if (arg == "--thinking-budget-message") {
            options.thinking_budget_message = require_value("--thinking-budget-message");
            if (options.thinking_budget_message.empty()) {
                throw std::invalid_argument("--thinking-budget-message must not be empty");
            }
        } else if (arg == "--end-in-thinking") {
            const std::string_view value = require_value("--end-in-thinking");
            if (value == "refuse") {
                options.end_turn_in_thinking = false;
            } else if (value == "allow") {
                options.end_turn_in_thinking = true;
            } else {
                throw std::invalid_argument("--end-in-thinking must be refuse or allow");
            }
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--tolerant-tool-calls") {
            options.tolerant_tool_calls = true;
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--usage-chunk-choice") {
            options.usage_chunk_choice = true;
        } else if (arg == "--debug") {
            options.debug_categories = parse_debug_categories(require_value("--debug"));
        } else {
            throw std::logic_error("serve option " + arg + " has no parser");
        }
    }

    // Fail-fast check: every required core engine and server parameter must be explicitly passed.
    std::vector<std::string> missing;
    product::collect_missing_engine_config(options, missing);
    if (!host_explicit) { missing.emplace_back("--host"); }
    if (!port_explicit) { missing.emplace_back("--port"); }
    if (!max_concurrency_explicit) { missing.emplace_back("--max-concurrency"); }
    if (options.prefill_chunk_beside_decode.is_unset()) {
        missing.emplace_back("--prefill-chunk-beside-decode");
    }
    if (options.allow_prefix_reuse && options.context_cache.host_capacity.is_unset()) {
        missing.emplace_back("--host-context-mib");
    }
    product::throw_if_missing_required(missing);

    product::validate_engine_config_constraints(options);

    if (!options.allow_prefix_reuse) {
        if (cache_option_flag != nullptr) {
            throw std::invalid_argument(std::string(cache_option_flag) +
                                        " configures the prefix cache and cannot be combined "
                                        "with --no-prefix-reuse");
        }
        options.context_cache.host_capacity = PolicyValue<std::size_t>::explicit_value(0);
    } else {
        std::filesystem::path& directory = options.context_cache.hybrid.disk_directory;
        if (directory.empty() && options.context_cache.hybrid.disk_capacity_bytes.is_explicit()) {
            throw std::invalid_argument(
                "--prefix-cache-disk-gib sizes --prefix-cache-disk, which is not set");
        }
        if (!directory.empty()) {
            directory = std::filesystem::absolute(directory).lexically_normal();
            std::error_code error;
            if (std::filesystem::exists(directory, error) &&
                !std::filesystem::is_directory(directory, error)) {
                throw std::invalid_argument("--prefix-cache-disk " + directory.string() +
                                            " is not a directory");
            }
            if (!std::filesystem::is_directory(directory.parent_path(), error)) {
                throw std::invalid_argument("--prefix-cache-disk " + directory.string() +
                                            ": the directory " + directory.parent_path().string() +
                                            " does not exist");
            }
        }
        std::filesystem::path& file = options.context_cache.hybrid.persistent_file;
        if (file.empty() && options.context_cache.hybrid.persistent_save_interval.count() != 0) {
            throw std::invalid_argument(
                "--prefix-cache-save-mins saves to --prefix-cache-file, which is not set");
        }
        if (!file.empty()) {
            if (options.context_cache.host_capacity.is_explicit() &&
                options.context_cache.host_capacity.resolved() == 0) {
                throw std::invalid_argument(
                    "--prefix-cache-file saves the Host tier, which --host-context-mib 0 removes");
            }
            file = std::filesystem::absolute(file).lexically_normal();
            std::error_code error;
            if (std::filesystem::is_directory(file, error)) {
                throw std::invalid_argument("--prefix-cache-file " + file.string() +
                                            " is a directory; name a file in it");
            }
            if (!std::filesystem::is_directory(file.parent_path(), error)) {
                throw std::invalid_argument("--prefix-cache-file " + file.string() +
                                            ": the directory " + file.parent_path().string() +
                                            " does not exist");
            }
        }
    }
    options.context_cache.enabled = options.allow_prefix_reuse;
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0 ||
        options.max_pending_requests > kMaximumPendingRequests) {
        throw std::invalid_argument("--max-pending-requests must be in [1," +
                                    std::to_string(kMaximumPendingRequests) + "]");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.keep_alive_timeout_sec == 0 || options.keep_alive_timeout_sec > 3600) {
        throw std::invalid_argument("--keep-alive-timeout-sec must be in [1,3600]");
    }
    if (options.max_http_clients == 0) {
        throw std::invalid_argument("--max-http-clients must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.ngram_native_sessions && options.speculative.ngram_archive_bytes == 0) {
        throw std::invalid_argument("--ngram-native-sessions requires --ngram-archive-mib");
    }
    if (options.request_log_rotation.max_bytes != 0 && options.request_log_jsonl.empty()) {
        throw std::invalid_argument("--request-log-max-mib requires --request-log-jsonl");
    }
    if (request_log_keep_explicit && options.request_log_rotation.max_bytes == 0) {
        throw std::invalid_argument("--request-log-keep requires --request-log-max-mib");
    }
    if (default_max_tokens_explicit && options.default_max_tokens <= 0) {
        throw std::invalid_argument("--default-max-tokens must be positive");
    }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_name.empty()) {
        throw std::logic_error("loaded artifact model name must not be empty");
    }
    return std::string(artifact_model_name);
}

std::vector<std::string> resolve_served_model_names(const ServeOptions& options,
                                                    std::string_view public_model_id) {
    std::vector<std::string> out;
    for (const std::string& name : options.served_model_names) {
        if (name == public_model_id) { continue; }
        if (std::find(out.begin(), out.end(), name) == out.end()) { out.push_back(name); }
    }
    return out;
}

} // namespace infernix::serve
