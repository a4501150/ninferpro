#include "product/config/engine_config.h"

#include "product/logits_options.h"
#include "product/speculative_options.h"
#include "runtime/engine/cpu_offload_spec.h"
#include "runtime/engine/experts_spec.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::product {
namespace {

constexpr std::array kEngineConfigOptions{
    ConfigOption{"--chat-template"},
    ConfigOption{"--ngram-volume"},
    ConfigOption{"--ngram-residency"},
    ConfigOption{"--expert-state"},
    ConfigOption{"--expert-stripe"},
    ConfigOption{"--rope-yarn-factor"},
    ConfigOption{"--max-context"},
    ConfigOption{"--kv-capacity"},
    ConfigOption{"--vram-headroom-mib"},
    ConfigOption{"--vram-past-budget", false},
    ConfigOption{"--expert-tail-skip"},
    ConfigOption{"--expert-swap"},
    ConfigOption{"--prefill-expert-stream"},
    ConfigOption{"--prefill-chunk"},
    ConfigOption{"--prefill-split-workspace-mib"},
    ConfigOption{"--device"},
    ConfigOption{"--ram-headroom-mib"},
    ConfigOption{"--expert-ram-mib"},
    ConfigOption{"--expert-pin-mib"},
    ConfigOption{"--experts"},
    ConfigOption{"--expert-placement"},
    ConfigOption{"--cpu-expert-workers"},
    ConfigOption{"--cpu-expert-jobs"},
    ConfigOption{"--cpu-pcie-share"},
    ConfigOption{"--kv-dtype"},
    ConfigOption{"--logits-dtype"},
    ConfigOption{"--spec"},
    ConfigOption{"--draft-tokens"},
    ConfigOption{"--draft-model"},
    ConfigOption{"--spec-min-p"},
    ConfigOption{"--draft-tree-nodes"},
    ConfigOption{"--draft-tree-paths"},
    ConfigOption{"--ngram-draft-tokens"},
    ConfigOption{"--ngram-min-match"},
    ConfigOption{"--lm-head-draft", false},
    ConfigOption{"--vision", false, false, "--no-vision"},
    ConfigOption{"--no-vision", false},
    ConfigOption{"--vision-offload"},
    ConfigOption{"--vision-max-merged"},
    ConfigOption{"--no-cuda-graph", false},
    ConfigOption{"--no-thinking", false},
    ConfigOption{"--reasoning-loop"},
    ConfigOption{"--temperature"},
    ConfigOption{"--top-p"},
    ConfigOption{"--top-k"},
    ConfigOption{"--min-p"},
    ConfigOption{"--presence-penalty"},
    ConfigOption{"--frequency-penalty"},
    ConfigOption{"--seed"},
    ConfigOption{"--greedy", false},
    ConfigOption{"--log-level"},
};

} // namespace

int parse_nonnegative_int(const char* text, const char* label) {
    errno            = 0;
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t parse_u32(const char* text, const char* label, bool allow_zero) {
    const std::uint64_t value = parse_u64(text, label);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

float parse_float_in(const char* text, const char* label, float minimum, float maximum) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) ||
        value < static_cast<double>(minimum) || value > static_cast<double>(maximum)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

KvCacheStorage parse_kv_dtype(std::string_view text) {
    if (text == "bf16") { return KvCacheStorage::BFloat16; }
    if (text == "int8") { return KvCacheStorage::Int8Group64; }
    if (text == "fp8") { return KvCacheStorage::Fp8E4M3Row256; }
    if (text == "nvfp4") { return KvCacheStorage::Nvfp4Group16; }
    if (text == "k8v4") { return KvCacheStorage::Fp8KeyNvfp4Value; }
    if (text == "vq2") { return KvCacheStorage::Vq2; }
    if (text == "k4v2") { return KvCacheStorage::Q4KeyVq2Value; }
    throw std::invalid_argument("invalid --kv-dtype: " + std::string(text) +
                                " (expected bf16, int8, fp8, nvfp4, k8v4, vq2, or k4v2)");
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int tokens = parse_nonnegative_int(text, "kv-capacity");
    if (tokens <= 0) { throw std::invalid_argument("--kv-capacity must be positive or auto"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(tokens));
}

PolicyValue<std::size_t> parse_vram_headroom(const char* text) {
    if (std::string_view(text) == "auto") { return PolicyValue<std::size_t>::automatic(); }
    const std::uint64_t mib = parse_u64(text, "vram-headroom-mib");
    if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
        throw std::invalid_argument("--vram-headroom-mib is out of range");
    }
    return PolicyValue<std::size_t>::explicit_value(static_cast<std::size_t>(mib << 20));
}

PolicyValue<std::uint32_t> parse_prefill_chunk_policy(const char* text, const char* flag) {
    if (std::string_view(text) == "auto") { return PolicyValue<std::uint32_t>::automatic(); }
    const std::uint32_t tokens = parse_u32(text, flag);
    if (tokens == 0 || tokens % 128U != 0U) {
        throw std::invalid_argument(std::string(flag) +
                                    " must be a positive multiple of 128 or auto");
    }
    return PolicyValue<std::uint32_t>::explicit_value(tokens);
}

PolicyValue<std::size_t> parse_host_context_mib_policy(const char* text) {
    const std::string_view raw(text == nullptr ? "" : text);
    if (raw == "auto") { return PolicyValue<std::size_t>::automatic(); }
    constexpr std::size_t bytes_per_mib = std::size_t{1} << 20;
    constexpr std::size_t maximum       = std::numeric_limits<std::size_t>::max();
    if (raw.empty()) {
        throw std::invalid_argument(
            "--host-context-mib requires auto or a nonnegative decimal MiB value");
    }
    const std::size_t dot = raw.find('.');
    if (dot != std::string_view::npos && raw.find('.', dot + 1) != std::string_view::npos) {
        throw std::invalid_argument(
            "--host-context-mib requires auto or a nonnegative decimal MiB value");
    }
    const std::string_view whole = dot == std::string_view::npos ? raw : raw.substr(0, dot);
    std::string_view fraction =
        dot == std::string_view::npos ? std::string_view{} : raw.substr(dot + 1);
    const auto all_digits = [](std::string_view part) {
        return !part.empty() && std::all_of(part.begin(), part.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        });
    };
    if (!all_digits(whole) || (dot != std::string_view::npos && !all_digits(fraction))) {
        throw std::invalid_argument(
            "--host-context-mib requires auto or a nonnegative decimal MiB value");
    }

    std::size_t whole_mib = 0;
    for (const char character : whole) {
        const std::size_t digit = static_cast<std::size_t>(character - '0');
        if (whole_mib > (maximum / bytes_per_mib - digit) / 10) {
            throw std::invalid_argument("--host-context-mib is out of range");
        }
        whole_mib = whole_mib * 10 + digit;
    }

    while (!fraction.empty() && fraction.back() == '0') { fraction.remove_suffix(1); }
    if (fraction.size() > 20) {
        throw std::invalid_argument("--host-context-mib must resolve to a whole number of bytes");
    }
    std::size_t fractional_bytes = 0;
    for (auto it = fraction.rbegin(); it != fraction.rend(); ++it) {
        const std::size_t scaled =
            fractional_bytes + static_cast<std::size_t>(*it - '0') * bytes_per_mib;
        if (scaled % 10 != 0) {
            throw std::invalid_argument("--host-context-mib must resolve to a whole number of bytes");
        }
        fractional_bytes = scaled / 10;
    }
    const std::size_t whole_bytes = whole_mib * bytes_per_mib;
    if (fractional_bytes > maximum - whole_bytes) {
        throw std::invalid_argument("--host-context-mib is out of range");
    }
    return PolicyValue<std::size_t>::explicit_value(whole_bytes + fractional_bytes);
}

const ConfigOption* find_engine_config_option(std::string_view name) noexcept {
    const auto found = std::find_if(kEngineConfigOptions.begin(), kEngineConfigOptions.end(),
                                    [&](const ConfigOption& option) { return option.name == name; });
    return found == kEngineConfigOptions.end() ? nullptr : &*found;
}

bool parse_engine_config_option(EngineConfig& config, std::string_view arg,
                                const std::function<const char*(const char*)>& require_value) {
    if (arg == "--chat-template") {
        config.chat_template_path = expand_user_path(require_value("--chat-template"));
        if (config.chat_template_path.empty()) {
            throw std::invalid_argument("--chat-template must not be empty");
        }
    } else if (arg == "--ngram-volume") {
        config.ngram_volume_path = expand_user_path(require_value("--ngram-volume"));
        if (config.ngram_volume_path.empty()) {
            throw std::invalid_argument("--ngram-volume must not be empty");
        }
    } else if (arg == "--ngram-residency") {
        config.ngram_residency = parse_ngram_residency(require_value("--ngram-residency"));
    } else if (arg == "--expert-state") {
        const std::string path = require_value("--expert-state");
        if (path == "off") {
            config.expert_state_mode = ExpertStateMode::Off;
            config.expert_state_path.clear();
        } else {
            config.expert_state_mode = ExpertStateMode::Explicit;
            config.expert_state_path = std::filesystem::path(expand_user_path(path));
        }
    } else if (arg == "--expert-stripe") {
        config.expert_stripe_path = expand_user_path(require_value("--expert-stripe"));
    } else if (arg == "--rope-yarn-factor") {
        config.rope_yarn_factor =
            parse_float_in(require_value("--rope-yarn-factor"), "rope-yarn-factor", 1.0F, 4.0F);
    } else if (arg == "--max-context") {
        config.max_context = static_cast<std::uint32_t>(
            parse_nonnegative_int(require_value("--max-context"), "max-context"));
        config.required.max_context = true;
    } else if (arg == "--kv-capacity") {
        config.kv_capacity = parse_kv_capacity(require_value("--kv-capacity"));
    } else if (arg == "--vram-headroom-mib") {
        config.vram_headroom_bytes = parse_vram_headroom(require_value("--vram-headroom-mib"));
    } else if (arg == "--vram-past-budget") {
        config.vram_past_budget = true;
    } else if (arg == "--expert-tail-skip") {
        config.expert_tail_skip = static_cast<std::uint32_t>(
            parse_nonnegative_int(require_value("--expert-tail-skip"), "expert-tail-skip"));
    } else if (arg == "--expert-swap") {
        const std::string_view text = require_value("--expert-swap");
        if (text == "on") {
            config.expert_swap = true;
        } else if (text == "off") {
            config.expert_swap = false;
        } else {
            throw std::invalid_argument("--expert-swap must be on or off");
        }
    } else if (arg == "--prefill-expert-stream") {
        const std::string_view text = require_value("--prefill-expert-stream");
        if (text == "on") {
            config.prefill_expert_stream = true;
        } else if (text == "off") {
            config.prefill_expert_stream = false;
        } else {
            throw std::invalid_argument("--prefill-expert-stream must be on or off");
        }
    } else if (arg == "--prefill-chunk") {
        config.prefill_chunk =
            parse_prefill_chunk_policy(require_value("--prefill-chunk"), "--prefill-chunk");
    } else if (arg == "--prefill-split-workspace-mib") {
        config.prefill_split_workspace_mib = static_cast<std::uint32_t>(parse_nonnegative_int(
            require_value("--prefill-split-workspace-mib"), "prefill-split-workspace-mib"));
    } else if (arg == "--device") {
        config.device = parse_nonnegative_int(require_value("--device"), "device");
    } else if (arg == "--ram-headroom-mib") {
        const std::uint64_t mib = parse_u64(require_value("--ram-headroom-mib"), "ram-headroom-mib");
        if (mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
            throw std::invalid_argument("--ram-headroom-mib is out of range");
        }
        config.ram_headroom_bytes = mib << 20;
    } else if (arg == "--expert-ram-mib") {
        const std::string text = require_value("--expert-ram-mib");
        if (text == "auto") {
            config.expert_ram_bytes = PolicyValue<std::uint64_t>::automatic();
        } else {
            const std::uint64_t mib = parse_u64(text.c_str(), "expert-ram-mib");
            if (mib == 0 || mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
                throw std::invalid_argument("--expert-ram-mib is out of range");
            }
            config.expert_ram_bytes = PolicyValue<std::uint64_t>::explicit_value(mib << 20);
        }
    } else if (arg == "--expert-pin-mib") {
        const std::string text = require_value("--expert-pin-mib");
        if (text == "auto") {
            config.expert_pin_bytes = PolicyValue<std::uint64_t>::automatic();
        } else {
            const std::uint64_t mib = parse_u64(text.c_str(), "expert-pin-mib");
            if (mib == 0 || mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
                throw std::invalid_argument("--expert-pin-mib is out of range");
            }
            config.expert_pin_bytes = PolicyValue<std::uint64_t>::explicit_value(mib << 20);
        }
    } else if (arg == "--experts") {
        const std::string text = require_value("--experts");
        if (text == "auto") {
            config.experts = PolicyValue<std::string>::automatic();
        } else {
            static_cast<void>(runtime::parse_experts_spec(text));
            config.experts = PolicyValue<std::string>::explicit_value(text);
        }
    } else if (arg == "--expert-placement") {
        config.expert_placement =
            std::filesystem::path(expand_user_path(require_value("--expert-placement")));
        if (config.expert_placement.empty()) {
            throw std::invalid_argument("--expert-placement must not be empty");
        }
    } else if (arg == "--cpu-expert-workers") {
        const std::string text = require_value("--cpu-expert-workers");
        if (text == "auto") {
            config.cpu_expert_workers = PolicyValue<std::uint32_t>::automatic();
        } else {
            const std::uint64_t n = parse_u64(text.c_str(), "cpu-expert-workers");
            if (n > runtime::kMaxCpuExpertWorkers) {
                throw std::invalid_argument("--cpu-expert-workers must be in [0,256]");
            }
            config.cpu_expert_workers =
                PolicyValue<std::uint32_t>::explicit_value(static_cast<std::uint32_t>(n));
        }
    } else if (arg == "--cpu-expert-jobs") {
        const std::string text = require_value("--cpu-expert-jobs");
        if (text == "auto") {
            config.cpu_expert_jobs = PolicyValue<std::uint32_t>::automatic();
        } else {
            const std::uint64_t n = parse_u64(text.c_str(), "cpu-expert-jobs");
            if (n > runtime::kMaxCpuExpertJobs) {
                throw std::invalid_argument("--cpu-expert-jobs must be in [0,512]");
            }
            config.cpu_expert_jobs =
                PolicyValue<std::uint32_t>::explicit_value(static_cast<std::uint32_t>(n));
        }
    } else if (arg == "--cpu-pcie-share") {
        const std::string text               = require_value("--cpu-pcie-share");
        const runtime::CpuPcieShareSpec spec = runtime::parse_cpu_pcie_share_spec(text);
        config.cpu_pcie_share = spec.is_auto ? PolicyValue<std::string>::automatic()
                                             : PolicyValue<std::string>::explicit_value(text);
    } else if (arg == "--kv-dtype") {
        config.kv_cache          = parse_kv_dtype(require_value("--kv-dtype"));
        config.required.kv_dtype = true;
    } else if (arg == "--logits-dtype") {
        config.logits_dtype = parse_logits_dtype(require_value("--logits-dtype"));
    } else if (arg == "--spec") {
        const SpeculativeBackend previous = config.speculative.backend;
        config.speculative.backend        = parse_speculative_backend(require_value("--spec"));
        config.required.spec              = true;
        if (config.speculative.backend == SpeculativeBackend::None &&
            previous != SpeculativeBackend::None) {
            config.speculative.draft_tokens       = 0;
            config.speculative.draft_tokens_auto  = false;
            config.speculative.draft_model.clear();
            config.speculative.draft_min_p        = PolicyValue<float>::automatic();
            config.speculative.proposal_head      = ProposalHead::Full;
            config.speculative.draft_tree_auto    = false;
            config.speculative.draft_tree_nodes   = {};
            config.required.draft_tokens          = false;
        }
    } else if (arg == "--draft-tokens") {
        apply_draft_tokens(config.speculative, require_value("--draft-tokens"));
        config.required.draft_tokens = true;
    } else if (arg == "--draft-model") {
        config.speculative.draft_model =
            std::filesystem::path(expand_user_path(require_value("--draft-model")));
    } else if (arg == "--spec-min-p") {
        const char* raw = require_value("--spec-min-p");
        config.speculative.draft_min_p =
            std::string_view(raw) == "auto"
                ? PolicyValue<float>::automatic()
                : PolicyValue<float>::explicit_value(parse_draft_min_p(raw));
    } else if (arg == "--draft-tree-nodes") {
        apply_draft_tree_nodes(config.speculative, require_value("--draft-tree-nodes"));
    } else if (arg == "--draft-tree-paths") {
        config.speculative.draft_tree_paths = static_cast<std::uint32_t>(
            parse_nonnegative_int(require_value("--draft-tree-paths"), "draft-tree-paths"));
    } else if (arg == "--ngram-draft-tokens") {
        config.speculative.ngram_draft_tokens = static_cast<std::uint32_t>(
            parse_nonnegative_int(require_value("--ngram-draft-tokens"), "ngram-draft-tokens"));
    } else if (arg == "--ngram-min-match") {
        config.speculative.ngram_min_match = static_cast<std::uint32_t>(
            parse_nonnegative_int(require_value("--ngram-min-match"), "ngram-min-match"));
    } else if (arg == "--lm-head-draft") {
        config.speculative.proposal_head = ProposalHead::Optimized;
    } else if (arg == "--vision") {
        config.enable_vision   = true;
        config.required.vision = true;
    } else if (arg == "--no-vision") {
        if (config.enable_vision) { config.vision_offload = VisionOffload::Off; }
        config.enable_vision   = false;
        config.required.vision = true;
    } else if (arg == "--vision-offload") {
        config.vision_offload = parse_vision_offload(require_value("--vision-offload"));
    } else if (arg == "--vision-max-merged") {
        const std::uint32_t merged = static_cast<std::uint32_t>(
            parse_nonnegative_int(require_value("--vision-max-merged"), "vision-max-merged"));
        if (merged < 64 || merged > 32768) {
            throw std::invalid_argument("--vision-max-merged must be in [64, 32768]");
        }
        config.vision_max_merged_tokens = merged;
    } else if (arg == "--no-cuda-graph") {
        config.use_cuda_graph = false;
    } else if (arg == "--no-thinking") {
        config.enable_thinking = false;
    } else if (arg == "--reasoning-loop") {
        const std::string_view value = require_value("--reasoning-loop");
        if (value == "off") {
            config.reasoning_loop = ReasoningLoopAction::Off;
        } else if (value == "stop") {
            config.reasoning_loop = ReasoningLoopAction::Stop;
        } else if (value == "conclude") {
            config.reasoning_loop = ReasoningLoopAction::Conclude;
        } else {
            throw std::invalid_argument("--reasoning-loop must be off, stop or conclude");
        }
    } else if (arg == "--temperature") {
        config.sampling_overrides.temperature =
            parse_float_in(require_value("--temperature"), "temperature", 0.0F, 2.0F);
    } else if (arg == "--top-p") {
        config.sampling_overrides.top_p =
            parse_float_in(require_value("--top-p"), "top-p", 0.0F, 1.0F);
    } else if (arg == "--top-k") {
        const int top_k = parse_nonnegative_int(require_value("--top-k"), "top-k");
        if (top_k > 20) { throw std::invalid_argument("top-k must be in [0,20]"); }
        config.sampling_overrides.top_k = top_k;
    } else if (arg == "--min-p") {
        config.sampling_overrides.min_p =
            parse_float_in(require_value("--min-p"), "min-p", 0.0F, 1.0F);
    } else if (arg == "--presence-penalty") {
        config.sampling_overrides.presence_penalty =
            parse_float_in(require_value("--presence-penalty"), "presence-penalty", -2.0F, 2.0F);
    } else if (arg == "--frequency-penalty") {
        config.sampling_overrides.frequency_penalty =
            parse_float_in(require_value("--frequency-penalty"), "frequency-penalty", -2.0F, 2.0F);
    } else if (arg == "--seed") {
        config.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
    } else if (arg == "--greedy") {
        config.greedy = true;
    } else if (arg == "--log-level") {
        config.log_level = parse_log_level(require_value("--log-level"));
    } else {
        return false;
    }
    return true;
}

void collect_missing_engine_config(const EngineConfig& config, std::vector<std::string>& missing) {
    if (!config.required.kv_dtype) { missing.emplace_back("--kv-dtype"); }
    if (!config.required.max_context) { missing.emplace_back("--max-context"); }
    if (config.kv_capacity.is_unset()) { missing.emplace_back("--kv-capacity"); }
    const bool placement_specified =
        !config.experts.is_unset() || !config.expert_placement.empty() ||
        config.expert_ram_bytes.is_explicit();
    if (!placement_specified) { missing.emplace_back("--experts"); }
    if (config.prefill_chunk.is_unset()) { missing.emplace_back("--prefill-chunk"); }
    if (config.cpu_expert_workers.is_unset()) { missing.emplace_back("--cpu-expert-workers"); }
    if (config.cpu_expert_jobs.is_unset()) { missing.emplace_back("--cpu-expert-jobs"); }
    if (config.cpu_pcie_share.is_unset()) { missing.emplace_back("--cpu-pcie-share"); }
    if (!config.required.spec) {
        missing.emplace_back("--spec");
    } else if (config.speculative.backend != SpeculativeBackend::None &&
               !config.required.draft_tokens) {
        missing.emplace_back("--draft-tokens");
    }
    if (!config.required.vision) {
        missing.emplace_back("--vision/--no-vision");
    } else if (config.enable_vision && config.vision_offload == VisionOffload::Unset) {
        missing.emplace_back("--vision-offload");
    }
    if (!config.ngram_volume_path.empty() && config.ngram_residency == NgramResidency::Unset) {
        missing.emplace_back("--ngram-residency");
    }
}

void throw_if_missing_required(const std::vector<std::string>& missing) {
    if (missing.empty()) { return; }
    std::string message = "missing required configuration parameter(s): ";
    for (std::size_t i = 0; i < missing.size(); ++i) {
        if (i != 0) { message += ", "; }
        message += missing[i];
    }
    message += " (pass explicit values or explicit \"auto\" via --config TOML or CLI flags)";
    throw std::invalid_argument(message);
}

void validate_engine_config_constraints(EngineConfig& config) {
    if (config.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (config.kv_capacity.mode == KvCapacityMode::Explicit &&
        config.kv_capacity.explicit_tokens < config.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (config.experts.is_unset()) {
        // Allowed only when --expert-placement or explicit --expert-ram-mib was given instead.
        config.experts = PolicyValue<std::string>::automatic();
    }
    if (config.prefill_split_workspace_mib > kMaximumPrefillSplitWorkspaceMiB) {
        throw std::invalid_argument("--prefill-split-workspace-mib must be in [0,16384]");
    }
    validate_speculative_cli_options(config.speculative);
    if (config.vision_offload == VisionOffload::On && !config.enable_vision) {
        throw std::invalid_argument("--vision-offload on requires --vision");
    }
    if (!config.enable_vision && config.vision_offload == VisionOffload::Unset) {
        config.vision_offload = VisionOffload::Off;
    }
    if (config.ngram_volume_path.empty() && config.ngram_residency == NgramResidency::Unset) {
        config.ngram_residency = NgramResidency::Auto;
    }
}

void apply_engine_config(EngineOptions& out, const EngineConfig& config) {
    out.artifact_path      = config.artifact_path;
    out.chat_template_path = config.chat_template_path;
    out.ngram_volume_path  = config.ngram_volume_path;
    out.ngram_residency    = config.ngram_residency;
    out.expert_stripe_path = config.expert_stripe_path;
    switch (config.expert_state_mode) {
    case ExpertStateMode::Default:
        out.expert_state_path = std::filesystem::path(config.artifact_path + ".expert-state");
        break;
    case ExpertStateMode::Off:
        out.expert_state_path.clear();
        break;
    case ExpertStateMode::Explicit:
        out.expert_state_path = config.expert_state_path;
        break;
    }
    out.device                      = config.device;
    out.max_context                 = config.max_context;
    out.rope_yarn_factor            = config.rope_yarn_factor;
    out.kv_capacity                 = config.kv_capacity;
    out.vram_headroom_bytes         = config.vram_headroom_bytes;
    out.vram_past_budget            = config.vram_past_budget;
    out.expert_tail_skip            = config.expert_tail_skip;
    out.expert_swap                 = config.expert_swap;
    out.prefill_expert_stream       = config.prefill_expert_stream;
    out.prefill_chunk               = config.prefill_chunk;
    out.prefill_split_workspace_mib = config.prefill_split_workspace_mib;
    out.kv_cache                    = config.kv_cache;
    out.logits_dtype                = config.logits_dtype;
    out.enable_vision               = config.enable_vision;
    out.vision_offload              = config.vision_offload;
    out.vision_max_merged_tokens    = config.vision_max_merged_tokens;
    out.use_cuda_graph              = config.use_cuda_graph;
    out.speculative                 = config.speculative;
    out.ram_headroom_bytes          = config.ram_headroom_bytes;
    out.expert_ram_bytes            = config.expert_ram_bytes;
    out.expert_pin_bytes            = config.expert_pin_bytes;
    out.experts                     = config.experts;
    out.expert_placement_path       = config.expert_placement;
    out.cpu_expert_workers          = config.cpu_expert_workers;
    out.cpu_expert_jobs             = config.cpu_expert_jobs;
    out.cpu_pcie_share              = config.cpu_pcie_share;
}

} // namespace infernix::product
