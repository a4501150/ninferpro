#include "models/registry.h"
#include "runtime/engine/engine_options.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

using infernix::EngineOptions;
using infernix::models::Architecture;

EngineOptions normalize_engine_options(EngineOptions options,
                                       Architecture architecture = Architecture::Qwen4) {
    return infernix::runtime::normalize_engine_options(
        std::move(options), infernix::models::family_option_rules(architecture));
}

} // namespace

int main() {
    int failures = 0;

    // Static defaults pass normalization untouched and retain their explicit values.
    {
        EngineOptions options;
        options.max_concurrency                  = 2;
        options.prefill_chunk                    = 2048;
        const EngineOptions normalized           = normalize_engine_options(options);
        const infernix::ContextCacheOptions& out = normalized.context_cache;
        failures += check(out.host_capacity_bytes == (4ULL << 30) &&
                              out.hybrid.disk_capacity_bytes == 0U &&
                              out.hybrid.max_new_taps == 8U &&
                              out.hybrid.tap_ladder_tokens == 8192U &&
                              out.hybrid.tap_min_gap_tokens == 4096U &&
                              normalized.prefill_chunk == 2048U,
                          "static prefix cache defaults were not preserved");
    }

    // Explicit overrides are kept verbatim.
    {
        EngineOptions options;
        options.max_concurrency                     = 4;
        options.context_cache.host_capacity_bytes   = 8192ULL << 20;
        options.context_cache.hybrid.max_new_taps   = 3;
        options.context_cache.hybrid.tap_ladder_tokens = 16384;
        options.context_cache.hybrid.tap_min_gap_tokens = 512;
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures += check(out.host_capacity_bytes == (8192ULL << 20) &&
                              out.hybrid.max_new_taps == 3U &&
                              out.hybrid.tap_ladder_tokens == 16384U &&
                              out.hybrid.tap_min_gap_tokens == 512U,
                          "explicit prefix cache overrides were not preserved");
    }

    // A disabled cache clears Host and Disk capacities and refuses a Disk directory.
    {
        EngineOptions options;
        options.context_cache.enabled           = false;
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures += check(out.host_capacity_bytes == 0U && out.hybrid.disk_capacity_bytes == 0U,
                          "a disabled prefix cache kept Host or Disk capacity");
    }
    {
        EngineOptions options;
        options.context_cache.enabled               = false;
        options.context_cache.hybrid.disk_directory = "disk-tier";
        bool rejected                               = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a disabled prefix cache accepted a Disk directory");
    }

    // Invalid core numeric/spec fields must fail fast in validate_engine_options.
    for (int variant = 0; variant < 9; ++variant) {
        EngineOptions options;
        options.artifact_path = "model.ninfer";
        switch (variant) {
        case 0: options.kv_capacity = 0; break;
        case 1: options.kv_capacity = options.max_context - 1; break;
        case 2: options.prefill_chunk = 0; break;
        case 3: options.prefill_chunk = 100; break;
        case 4: options.prefill_chunk_beside_decode = 0; break;
        case 5: options.experts.clear(); break;
        case 6: options.experts = "auto"; break;
        case 7: options.cpu_pcie_share = "auto"; break;
        case 8: options.cpu_pcie_share.clear(); break;
        }
        bool rejected = false;
        try {
            infernix::runtime::validate_engine_options(
                options, infernix::models::family_option_rules(Architecture::Qwen4));
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "validate_engine_options accepted an invalid static field");
    }

    // Out-of-range tuning is rejected.
    for (int variant = 0; variant < 2; ++variant) {
        EngineOptions options;
        if (variant == 0) { options.context_cache.hybrid.max_new_taps = 65; }
        if (variant == 1) { options.context_cache.hybrid.tap_min_gap_tokens = 16; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "prefix cache normalization accepted an invalid tuning value");
    }

    // --draft-tokens auto is the sole runtime-adaptive policy: resolves to the family's ceiling
    // (Qwen4: 7, Glm5Next: 5) unless given a ceiling.
    {
        EngineOptions options;
        options.speculative.backend           = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens_auto = true;
        failures += check(normalize_engine_options(options, Architecture::Qwen4)
                                      .speculative.draft_tokens == 7U,
                          "--draft-tokens auto did not resolve to Qwen4's ceiling");
        options.speculative.draft_tokens = 3;
        failures += check(normalize_engine_options(options, Architecture::Qwen4)
                                      .speculative.draft_tokens == 3U,
                          "an automatic draft length lost its ceiling");
        EngineOptions glm;
        glm.speculative.backend           = infernix::SpeculativeBackend::DFlash2;
        glm.speculative.draft_tokens_auto = true;
        failures += check(normalize_engine_options(glm, Architecture::Glm5Next)
                                      .speculative.draft_tokens == 5U,
                          "--draft-tokens auto did not resolve to Glm5Next's ceiling");
        EngineOptions dflash       = options;
        dflash.speculative.backend = infernix::SpeculativeBackend::DFlash;
        bool rejected              = false;
        try {
            (void)normalize_engine_options(dflash);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--draft-tokens auto was accepted on DFlash");
    }

    // --expert-tail-skip skips offloaded experts: Qwen4 only.
    {
        EngineOptions options;
        options.expert_tail_skip = 7;
        bool rejected            = false;
        try {
            (void)normalize_engine_options(options, Architecture::Glm5Next);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--expert-tail-skip was accepted on Glm5Next");
        failures += check(normalize_engine_options(options, Architecture::Qwen4)
                                  .expert_tail_skip == 7U,
                          "--expert-tail-skip did not reach Qwen4");
    }

    // Both families refuse an enabled cache with neither Host nor Disk tier.
    for (const Architecture architecture : {Architecture::Qwen4, Architecture::Glm5Next}) {
        EngineOptions options;
        options.context_cache.host_capacity_bytes = 0;
        bool rejected                             = false;
        try {
            (void)normalize_engine_options(options, architecture);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "normalization accepted an unservable cache");
    }

    // The Disk tier: may stand without a Host tier; zero Disk capacity with a directory is refused.
    for (const Architecture architecture : {Architecture::Qwen4, Architecture::Glm5Next}) {
        EngineOptions options;
        options.context_cache.host_capacity_bytes   = 0;
        options.context_cache.hybrid.disk_directory = "disk-tier";
        const infernix::ContextCacheOptions out =
            normalize_engine_options(options, architecture).context_cache;
        failures += check(out.host_capacity_bytes == 0U &&
                              out.hybrid.disk_capacity_bytes ==
                                  infernix::kDefaultPrefixDiskCacheBytes &&
                              out.hybrid.max_new_taps == 8U,
                          "a Disk tier without a Host tier was not accepted with its default size");

        EngineOptions zero_disk;
        zero_disk.context_cache.hybrid.disk_directory      = "disk-tier";
        zero_disk.context_cache.hybrid.disk_capacity_bytes = 0;
        bool rejected                                      = false;
        try {
            (void)normalize_engine_options(zero_disk, architecture);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "normalization accepted zero Disk capacity with a directory");

        EngineOptions disabled;
        disabled.context_cache.enabled = false;
        bool accepted                  = true;
        try {
            (void)normalize_engine_options(disabled, architecture);
        } catch (const std::invalid_argument&) { accepted = false; }
        failures += check(accepted, "normalization refused a disabled context cache");
    }

    // --spec-min-p: Qwen4's MTP/DFlash2 and GLM-5.3-Flash's DFlash2 have it.
    for (int variant = 0; variant < 4; ++variant) {
        EngineOptions options;
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
        options.speculative.draft_min_p  = variant == 2 ? 1.5F : 0.25F;
        auto architecture                = Architecture::Qwen4;
        if (variant == 1) { options.speculative.backend = infernix::SpeculativeBackend::DFlash; }
        if (variant == 3) { options.speculative.draft_min_p = 0.0F; }
        bool rejected = false;
        try {
            const EngineOptions out = normalize_engine_options(options, architecture);
            failures += check(out.speculative.draft_min_p == options.speculative.draft_min_p,
                              "normalization changed --spec-min-p");
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected == (variant == 1 || variant == 2),
                          "--spec-min-p was misjudged for its model, backend or range");
    }

    // --experts and CPU offload options: every model refuses malformed specs before opening the artifact.
    for (const Architecture architecture : {Architecture::Glm5Next, Architecture::Qwen4}) {
        const auto& rules = infernix::models::family_option_rules(architecture);
        for (const auto* bad :
             {"auto", "vram", "ram=50%", "vram=0", "vram=all,ram=5", "vram=50,ram=25%", "disk=1"}) {
            EngineOptions options;
            options.artifact_path = "model.ninfer";
            options.experts       = bad;
            bool rejected         = false;
            try {
                infernix::runtime::validate_engine_options(options, rules);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, (std::string("--experts must reject ") + bad).c_str());
        }
        EngineOptions options;
        options.artifact_path      = "model.ninfer";
        options.experts            = "vram=60%,ram=25%,ssd=15%";
        options.cpu_expert_workers = 14;
        options.cpu_expert_jobs    = 16;
        options.cpu_pcie_share     = "128,104@4";
        options.logits_dtype       = infernix::LogitsDtype::BF16;
        bool accepted              = true;
        try {
            infernix::runtime::validate_engine_options(options, rules);
        } catch (const std::invalid_argument&) { accepted = false; }
        failures += check(accepted, "--experts and CPU offload options refused a valid spec");
        for (const auto* bad_share : {"", "auto", "257", "101%", "128@4", "128,104@1", "bad"}) {
            EngineOptions bad_opts;
            bad_opts.artifact_path  = "model.ninfer";
            bad_opts.cpu_pcie_share = bad_share;
            bool rejected           = false;
            try {
                infernix::runtime::validate_engine_options(bad_opts, rules);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures +=
                check(rejected, (std::string("--cpu-pcie-share must reject ") + bad_share).c_str());
        }
        {
            EngineOptions bad_w;
            bad_w.artifact_path      = "model.ninfer";
            bad_w.cpu_expert_workers = 257;
            bool rejected            = false;
            try {
                infernix::runtime::validate_engine_options(bad_w, rules);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "cpu_expert_workers > 256 must be rejected");
        }
        {
            EngineOptions bad_j;
            bad_j.artifact_path   = "model.ninfer";
            bad_j.cpu_expert_jobs = 513;
            bool rejected         = false;
            try {
                infernix::runtime::validate_engine_options(bad_j, rules);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "cpu_expert_jobs > 512 must be rejected");
        }
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
