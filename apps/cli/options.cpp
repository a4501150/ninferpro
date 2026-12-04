#include "options.h"

#include "product/config/config_file.h"
#include "product/config/engine_config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::cli {
namespace {

using CliOption = product::ConfigOption;

// CLI-only options; shared engine options live in product::find_engine_config_option().
constexpr std::array kCliOnlyOptions{
    CliOption{"--prompt"},
    CliOption{"--messages"},
    CliOption{"--grammar-file"},
    CliOption{"--json-object", false},
    CliOption{"--json-schema-file"},
    CliOption{"--regex"},
    CliOption{"--choice", true, true},
    CliOption{"--max-new"},
    CliOption{"--raw-output", false},
    CliOption{"--print-token-ids", false},
    CliOption{"--log-colours"},
    CliOption{"--thinking-budget"},
    CliOption{"--reasoning-effort"},
    CliOption{"--stop-token-id", true, true},
    CliOption{"--stop", true, true},
    CliOption{"--reasoning-stop", true, true},
};

const CliOption* find_option(std::string_view name) noexcept {
    if (const CliOption* shared = product::find_engine_config_option(name)) { return shared; }
    const auto found = std::find_if(kCliOnlyOptions.begin(), kCliOnlyOptions.end(),
                                    [&](const CliOption& option) { return option.name == name; });
    return found == kCliOnlyOptions.end() ? nullptr : &*found;
}

// infernix's --config: top-level keys and the [cli] table; [serve] is infernix-serve's.
const product::ConfigProgram& cli_config_program() {
    static const product::ConfigProgram program{
        .table       = "cli",
        .other_table = "serve",
        .find_option = [](std::string_view name) { return find_option(name); },
    };
    return program;
}

ReasoningEffort parse_reasoning_effort(std::string_view text) {
    if (text == "none") { return ReasoningEffort::None; }
    if (text == "minimal") { return ReasoningEffort::Minimal; }
    if (text == "high") { return ReasoningEffort::High; }
    if (text == "max") { return ReasoningEffort::Max; }
    if (text == "low") { return ReasoningEffort::Low; }
    if (text == "medium") { return ReasoningEffort::Medium; }
    if (text == "xhigh") { return ReasoningEffort::XHigh; }
    throw std::invalid_argument("invalid reasoning-effort: " + std::string(text));
}

} // namespace

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.infernix> (--prompt <text>|--messages <messages.json>) [required & optional flags]\n"
           "       " +
           argv0 +
           " --config FILE (--prompt <text>|--messages <messages.json>) [options]\n"
           "\n"
           "Runs one generation: answer content streams to stdout, reasoning and\n"
           "diagnostics to stderr. Core engine, memory, and offload parameters are required\n"
           "and must be passed explicitly (or as \"auto\" where supported) via --config TOML\n"
           "or CLI flags.\n"
           "\n"
           "  --config FILE            read options from a TOML file keyed by the long option\n"
           "                           names without the dashes, e.g. max-context = 32768,\n"
           "                           kv-dtype = \"int8\", vision = true (a flag takes true or\n"
           "                           false; a repeatable option an array); model = \"PATH\"\n"
           "                           names the model; keys in a [cli] table apply only here,\n"
           "                           [serve] only to infernix-serve. Options on the command\n"
           "                           line override the file\n"
           "\n"
           "CONTEXT & OFFLOAD\n"
           "  --max-context N          max context tokens (REQUIRED)\n"
           "  --prefill-chunk N|auto   prefill chunk size in tokens, multiple of 128 or auto\n"
           "                           (REQUIRED)\n"
           "  --experts SPEC|auto      offloaded MoE three-tier placement (REQUIRED unless\n"
           "                           --expert-placement or --expert-ram-mib is set)\n"
           "  --expert-placement FILE  explicit (layer, expert) -> vram|ram|ssd placement file\n"
           "  --expert-swap on|off     adaptive LFRU-Blend expert swapping (default on)\n"
           "  --prefill-expert-stream on|off\n"
           "                           stream prefill non-resident experts by CE DMA (default on)\n"
           "  --cpu-expert-workers N|auto\n"
           "                           CPU expert worker threads, 0 disables (REQUIRED)\n"
           "  --cpu-expert-jobs N|auto max CPU-served misses per layer call, 0-512 (REQUIRED)\n"
           "  --cpu-pcie-share SPEC|auto\n"
           "                           host-memory misses kept on PCIe staging (REQUIRED)\n"
           "  --max-new N              cap on generated tokens (default 128)\n"
           "  --rope-yarn-factor F     startup-fixed YaRN, finite [1,4] (default 1)\n"
           "  --device N               CUDA device ordinal (default 0)\n"
           "  --ram-headroom-mib N     physical Host RAM left free in MiB (default " +
           std::to_string(kDefaultRamHeadroomBytes >> 20) +
           ")\n"
           "  --expert-ram-mib N|auto  Host RAM cap in MiB for routed experts (default auto)\n"
           "  --expert-pin-mib N|auto  page-locked expert RAM cap in MiB (default auto)\n"
           "  --chat-template FILE     replace artifact chat template\n"
           "  --ngram-volume FILE      Qwen3.8-Flash-Next n-gram embedding volume\n"
           "  --ngram-residency auto|ram|volume\n"
           "                           n-gram table residency (REQUIRED when --ngram-volume is set)\n"
           "  --expert-state FILE|off  expert-cache state file (default <artifact>.expert-state)\n"
           "  --expert-stripe FILE     expert stripe on a second drive\n"
           "\n"
           "KV CACHE\n"
           "  --kv-capacity N|auto     KV-cache capacity in tokens or auto (REQUIRED)\n"
           "  --kv-dtype T             bf16 | int8 | fp8 | nvfp4 | k8v4 | vq2 | k4v2 (REQUIRED)\n"
           "  --vram-headroom-mib N|auto\n"
           "                           VRAM in MiB startup sizing leaves free (default auto)\n"
           "  --vram-past-budget       Windows: allow expert cache into OS budget reserve\n"
           "  --expert-tail-skip R     Qwen3.8-Flash-Next approximate tail skip rank 1-9 (0 off)\n"
           "  --logits-dtype T         fp32 (default) | bf16\n"
           "  --prefill-split-workspace-mib N\n"
           "                           prompt attention split workspace in MiB (default " +
           std::to_string(kDefaultPrefillSplitWorkspaceMiB) +
           ")\n"
           "\n"
           "SPECULATIVE DECODING\n"
           "  --spec none|mtp|dflash|dflash2\n"
           "                           speculative backend (REQUIRED)\n"
           "  --draft-tokens N|auto    drafts per round (REQUIRED when --spec != none)\n"
           "  --draft-model FILE       DFlash2 companion artifact\n"
           "  --lm-head-draft          use the optimized proposal head\n"
           "  --spec-min-p P|auto      minimum draft probability 0-1 or auto\n"
           "  --draft-tree-nodes auto|N  dflash2 tree verification widths\n"
           "  --draft-tree-paths N     most branches per tree (2-8, default 8)\n"
           "  --ngram-draft-tokens 1..63  verified ngram copy proposals (0 off)\n"
           "  --ngram-min-match 4..64  minimum ngram match length\n"
           "  --no-cuda-graph          disable CUDA-graph decode rounds\n"
           "\n"
           "VISION\n"
           "  --vision | --no-vision   explicitly enable or disable vision (REQUIRED; in TOML:\n"
           "                           vision = true | false)\n"
           "  --vision-offload auto|on|off\n"
           "                           vision tower Host offload (REQUIRED when --vision is set)\n"
           "  --vision-max-merged N    max merged vision tokens, 64-32768 (default 32768)\n"
           "\n"
           "SAMPLING & OUTPUT\n"
           "  --prompt TEXT            single user prompt text\n"
           "  --messages FILE          structured JSON messages input\n"
           "  --grammar-file FILE | --json-object | --json-schema-file FILE |\n"
           "  --regex PATTERN | --choice TEXT ...\n"
           "  --temperature F          sampling temperature (0-2)\n"
           "  --top-p F                nucleus probability (0-1)\n"
           "  --top-k N                keep the top N tokens (0-20)\n"
           "  --min-p F                minimum token probability (0-1)\n"
           "  --presence-penalty F     -2 to 2\n"
           "  --frequency-penalty F    -2 to 2\n"
           "  --seed N                 fixed random seed\n"
           "  --greedy                 force temperature 0 (exact argmax)\n"
           "  --stop-token-id N...     stop token ids\n"
           "  --stop <text>...         stop on this text\n"
           "  --reasoning-stop <text>  stop reasoning on this text\n"
           "  --reasoning-effort E     none | minimal | low | medium | high | xhigh | max\n"
           "  --no-thinking            disable the thinking mode\n"
           "  --thinking-budget N      cap model-origin thinking tokens\n"
           "  --reasoning-loop MODE    off (default) | stop | conclude\n"
           "  --raw-output             emit raw content without framing\n"
           "  --print-token-ids        also print generated token ids\n"
           "\n"
           "LOGGING\n"
           "  --log-level L            trace|debug|info|warning|error|critical|off\n"
           "  --log-colours on|off     colour stats output on stderr\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    if (argc >= 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    product::ProgramArguments program =
        product::read_program_arguments(argc, argv, cli_config_program());
    if (program.model.empty()) {
        throw std::invalid_argument("a model path (.infernix or .ninfer) is required: give it first on "
                                    "the command line or as `model` in the --config file");
    }
    options.artifact_path    = product::expand_user_path(program.model);
    options.config_path      = std::move(program.config_path);
    options.config_arguments = program.config_arguments;

    const std::vector<std::string>& arguments = program.arguments;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string_view arg(arguments[i]);
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= arguments.size()) {
                throw std::invalid_argument(std::string(flag) + " needs a value");
            }
            return arguments[i].c_str();
        };
        if (find_option(arg) == nullptr) {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
        if (product::parse_engine_config_option(options, arg, require_value)) { continue; }

        if (arg == "--prompt") {
            options.prompt = require_value("--prompt");
        } else if (arg == "--grammar-file") {
            options.grammar_path = product::expand_user_path(require_value("--grammar-file"));
        } else if (arg == "--json-object") {
            options.json_object = true;
        } else if (arg == "--json-schema-file") {
            options.json_schema_path =
                product::expand_user_path(require_value("--json-schema-file"));
        } else if (arg == "--regex") {
            options.regex = require_value("--regex");
        } else if (arg == "--choice") {
            options.choices.emplace_back(require_value("--choice"));
        } else if (arg == "--messages") {
            options.messages_path = product::expand_user_path(require_value("--messages"));
        } else if (arg == "--max-new") {
            options.max_new = product::parse_u32(require_value("--max-new"), "max-new");
        } else if (arg == "--raw-output") {
            options.raw_output = true;
        } else if (arg == "--print-token-ids") {
            options.print_token_ids = true;
        } else if (arg == "--log-colours") {
            const std::string_view mode = require_value("--log-colours");
            if (mode == "on") {
                options.log_colours = true;
            } else if (mode == "off") {
                options.log_colours = false;
            } else {
                throw std::invalid_argument("--log-colours accepts on or off");
            }
        } else if (arg == "--thinking-budget") {
            options.thinking_budget =
                product::parse_u32(require_value("--thinking-budget"), "thinking-budget");
        } else if (arg == "--reasoning-effort") {
            options.reasoning_effort = parse_reasoning_effort(require_value("--reasoning-effort"));
        } else if (arg == "--stop-token-id") {
            const std::uint32_t token =
                product::parse_u32(require_value("--stop-token-id"), "stop-token-id", true);
            if (token > static_cast<std::uint32_t>(std::numeric_limits<TokenId>::max())) {
                throw std::invalid_argument("--stop-token-id exceeds the token domain");
            }
            options.stop_token_ids.push_back(static_cast<TokenId>(token));
        } else if (arg == "--stop" || arg == "--reasoning-stop") {
            const char* flag = arg == "--stop" ? "--stop" : "--reasoning-stop";
            std::string text = require_value(flag);
            if (text.empty()) {
                throw std::invalid_argument(std::string(arg) + " must not be empty");
            }
            options.stop_strings.push_back(StopString{
                .text    = std::move(text),
                .channel = arg == "--stop" ? OutputChannel::Content : OutputChannel::Reasoning,
            });
        } else {
            throw std::logic_error("CLI option " + std::string(arg) + " has no parser");
        }
    }

    // Fail-fast check: every required core engine parameter must be explicitly passed.
    std::vector<std::string> missing;
    product::collect_missing_engine_config(options, missing);
    product::throw_if_missing_required(missing);

    if (int(!options.grammar_path.empty()) + int(!options.json_schema_path.empty()) +
            int(options.json_object) + int(options.regex.has_value()) +
            int(!options.choices.empty()) >
        1) {
        throw std::invalid_argument("select only one of --grammar-file, --json-object, "
                                    "--json-schema-file, --regex or --choice");
    }

    const bool has_prompt   = !options.prompt.empty();
    const bool has_messages = !options.messages_path.empty();
    if (has_prompt == has_messages) {
        throw std::invalid_argument("pass exactly one of --prompt or --messages");
    }

    product::validate_engine_config_constraints(options);

    if (options.enable_thinking == false && options.reasoning_effort &&
        *options.reasoning_effort != ReasoningEffort::None) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (options.reasoning_effort == ReasoningEffort::None) { options.enable_thinking = false; }
    if (options.enable_thinking == false && options.thinking_budget) {
        throw std::invalid_argument("--thinking-budget cannot be combined with --no-thinking");
    }
    if (options.greedy) { options.sampling_overrides.temperature = 0.0F; }
    return options;
}

} // namespace infernix::cli
