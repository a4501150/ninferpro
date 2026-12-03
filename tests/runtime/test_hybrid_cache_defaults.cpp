#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"
#include "models/registry.h"
#include "runtime/engine/engine_options.h"

#include <chrono>
#include <iostream>
#include <string>
#include <stdexcept>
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
                                       Architecture architecture = Architecture::Qwen3_5) {
    return infernix::runtime::normalize_engine_options(
        std::move(options), infernix::models::family_option_rules(architecture));
}

} // namespace

int main() {
    int failures = 0;

    // The prefix cache derives every tuning value from the rest of the configuration. With the
    // default Host tier (8 GiB) at concurrency 2 and a 2048-token chunk: one resident snapshot per
    // lane plus one staging slot = 3, 8 taps, ladder max(4096, 2 * 2048) = 4096 and minimum gap
    // max(1024, 2048) = 2048. The snapshot slots are the extra Device StateImages.
    {
        EngineOptions options;
        options.max_concurrency                  = 2;
        options.prefill_chunk                    = 2048;
        const EngineOptions normalized           = normalize_engine_options(options);
        const infernix::ContextCacheOptions& out = normalized.context_cache;
        failures +=
            check(out.host_capacity_bytes == infernix::kDefaultHybridHostCacheBytes &&
                      out.hybrid.device_snapshot_slots == 3U && out.hybrid.max_new_taps == 8U &&
                      out.hybrid.tap_ladder_tokens == 4096U &&
                      out.hybrid.tap_min_gap_tokens == 2048U,
                  "prefix cache defaults did not derive from concurrency, chunk and Host tier");
    }

    // Without a Host tier Device slots are the only snapshot storage: two spare slots and a
    // two-tap budget. A large chunk coarsens the ladder: max(4096, 2 * 8192) and max(1024, 8192).
    {
        EngineOptions options;
        options.max_concurrency                   = 8;
        options.prefill_chunk                     = 8192;
        options.context_cache.host_capacity_bytes = 0;
        const infernix::ContextCacheOptions out   = normalize_engine_options(options).context_cache;
        failures +=
            check(out.host_capacity_bytes == 0U && out.hybrid.device_snapshot_slots == 10U &&
                      out.hybrid.max_new_taps == 2U && out.hybrid.tap_ladder_tokens == 16384U &&
                      out.hybrid.tap_min_gap_tokens == 8192U,
                  "Device-only prefix cache defaults are wrong");
    }

    // Explicit overrides are kept verbatim.
    {
        EngineOptions options;
        options.max_concurrency                            = 4;
        options.context_cache.hybrid.device_snapshot_slots = 12;
        options.context_cache.hybrid.max_new_taps          = 3;
        options.context_cache.hybrid.tap_ladder_tokens     = 8192;
        options.context_cache.hybrid.tap_min_gap_tokens    = 512;
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures += check(out.hybrid.device_snapshot_slots == 12U &&
                              out.hybrid.max_new_taps == 3U &&
                              out.hybrid.tap_ladder_tokens == 8192U &&
                              out.hybrid.tap_min_gap_tokens == 512U,
                          "explicit prefix cache overrides were not preserved");
    }

    // A disabled cache keeps no snapshot slots and no Host tier, and refuses capacities for them.
    {
        EngineOptions options;
        options.context_cache.enabled           = false;
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures += check(out.host_capacity_bytes == 0U && out.hybrid.device_snapshot_slots == 0U,
                          "a disabled prefix cache kept snapshot or Host capacity");
    }
    for (int variant = 0; variant < 2; ++variant) {
        EngineOptions options;
        options.context_cache.enabled = false;
        if (variant == 0) { options.context_cache.host_capacity_bytes = 1ULL << 30; }
        if (variant == 1) { options.context_cache.hybrid.device_snapshot_slots = 2; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a disabled prefix cache accepted a capacity");
    }

    // Out-of-range tuning is rejected.
    for (int variant = 0; variant < 3; ++variant) {
        EngineOptions options;
        if (variant == 0) { options.context_cache.hybrid.device_snapshot_slots = 0; }
        if (variant == 1) { options.context_cache.hybrid.device_snapshot_slots = 65; }
        if (variant == 2) { options.context_cache.hybrid.tap_min_gap_tokens = 16; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "prefix cache normalization accepted an invalid capacity");
    }

    // The Host budget buys whole slabs; it must hold one snapshot (image slabs + tail slab) plus
    // one block. A 2 MiB slab and a 7-slab image need 9 slabs = 18 MiB; 0 disables the tier.
    {
        infernix::models::qwen3_5::detail::HybridHostLayout layout;
        layout.slab_bytes  = 2ULL << 20;
        layout.image_slabs = 7;
        using infernix::models::qwen3_5::detail::hybrid_host_slabs;
        failures += check(hybrid_host_slabs(layout, 0) == 0, "a zero Host budget must disable");
        failures += check(hybrid_host_slabs(layout, 18ULL << 20) == 9U,
                          "the minimum Host budget did not buy exactly one snapshot and a block");
        failures += check(hybrid_host_slabs(layout, (21ULL << 20) - 1U) == 10U,
                          "a Host budget must buy whole slabs");
        bool rejected = false;
        try {
            (void)hybrid_host_slabs(layout, (18ULL << 20) - 1U);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a Host budget below one snapshot was accepted");
    }

    // Qwen3.8-Flash-Next resolves its own defaults: the common 8 GiB Host tier, no Device snapshot
    // slots (its snapshots are Host-born), the common tap budget; Qwen3.5 keeps C + 1 slots.
    {
        EngineOptions options;
        options.max_concurrency = 2;
        const infernix::ContextCacheOptions qwen4 =
            normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp).context_cache;
        failures += check(qwen4.host_capacity_bytes == infernix::kDefaultHybridHostCacheBytes &&
                              qwen4.hybrid.device_snapshot_slots == 0U && qwen4.hybrid.max_new_taps == 8U,
                          "Qwen3.8-Flash-Next prefix cache defaults are wrong");
        const infernix::ContextCacheOptions qwen35 = normalize_engine_options(options).context_cache;
        failures += check(qwen35.host_capacity_bytes == infernix::kDefaultHybridHostCacheBytes &&
                              qwen35.hybrid.device_snapshot_slots == 3U,
                          "Qwen3.5 prefix cache defaults changed");
        // The prefill chunk defaults per model: 16,384 for Qwen3.8-Flash-Next, whose ladder keeps
        // the 4,096-token chunk's spacing (max(4096, 2 * 4096) and max(1024, 4096)), and 1,024
        // for Qwen3.5 (ladder max(4096, 2 * 1024), gap max(1024, 1024)).
        const EngineOptions qwen4_options =
            normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp);
        failures += check(qwen4_options.prefill_chunk == 16384U && qwen4.hybrid.tap_ladder_tokens == 8192U &&
                              qwen4.hybrid.tap_min_gap_tokens == 4096U,
                          "Qwen3.8-Flash-Next prefill chunk or ladder defaults are wrong");
        failures += check(normalize_engine_options(options).prefill_chunk == 1024U &&
                              qwen35.hybrid.tap_ladder_tokens == 4096U &&
                              qwen35.hybrid.tap_min_gap_tokens == 1024U,
                          "Qwen3.5 prefill chunk or ladder defaults changed");
        // Tool-call holds: on by default for Qwen3.5, absent for Qwen3.8-Flash-Next, explicit
        // values (zero turns them off) kept, and a disabled cache has none.
        failures += check(qwen35.hybrid.tool_call_hold == infernix::kDefaultToolCallHold &&
                              qwen4.hybrid.tool_call_hold == std::chrono::milliseconds{0},
                          "tool-call hold defaults are wrong");
        EngineOptions off = options;
        off.context_cache.hybrid.tool_call_hold = std::chrono::milliseconds{0};
        failures += check(normalize_engine_options(off).context_cache.hybrid.tool_call_hold ==
                              std::chrono::milliseconds{0},
                          "an explicit zero tool-call hold was not kept");
        EngineOptions disabled;
        disabled.context_cache.enabled = false;
        failures += check(normalize_engine_options(disabled).context_cache.hybrid.tool_call_hold ==
                              std::chrono::milliseconds{0},
                          "a disabled prefix cache kept a tool-call hold");
    }
    // --draft-tokens auto takes the model's most drafts unless given a ceiling (Qwen3.8-Flash-Next 7,
    // Qwen3.5 5).
    {
        EngineOptions options;
        options.speculative.backend           = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens_auto = true;
        failures += check(normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp)
                                      .speculative.draft_tokens == 7U &&
                              normalize_engine_options(options).speculative.draft_tokens == 5U,
                          "--draft-tokens auto did not resolve to the model's most drafts");
        options.speculative.draft_tokens = 3;
        failures += check(normalize_engine_options(options).speculative.draft_tokens == 3U,
                          "an automatic draft length lost its ceiling");
        EngineOptions dflash       = options;
        dflash.speculative.backend = infernix::SpeculativeBackend::DFlash2;
        bool rejected              = false;
        try {
            (void)normalize_engine_options(dflash);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--draft-tokens auto was accepted without MTP");
    }
    // --expert-tail-skip skips offloaded experts: Qwen3.8-Flash-Next only.
    {
        EngineOptions options;
        options.expert_tail_skip = 7;
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--expert-tail-skip was accepted on Qwen3.5");
        failures += check(normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp).expert_tail_skip == 7U,
                          "--expert-tail-skip did not reach Qwen3.8-Flash-Next");
    }
    for (int variant = 0; variant < 3; ++variant) {
        EngineOptions options;
        options.context_cache.hybrid.tool_call_hold = std::chrono::seconds(variant == 0 ? -1 : 30);
        if (variant == 2) { options.context_cache.enabled = false; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected == (variant != 1), "a tool-call hold was misjudged");
    }
    // Qwen3.5 accepts every Host state precision (FP32, FP24, BF16).
    for (const auto precision :
         {infernix::HybridHostStatePrecision::Fp32, infernix::HybridHostStatePrecision::Fp24,
          infernix::HybridHostStatePrecision::Bf16}) {
        EngineOptions options;
        options.context_cache.hybrid.host_state_precision = precision;
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(!rejected, "Qwen3.5 rejected a supported Host state precision");
    }
    // Qwen3.8-Flash-Next refuses what its binding cannot serve: no Host tier, Device snapshot
    // slots, a tool-call hold and a packed Host state.
    for (int variant = 0; variant < 4; ++variant) {
        EngineOptions options;
        if (variant == 0) { options.context_cache.host_capacity_bytes = 0; }
        if (variant == 1) { options.context_cache.hybrid.device_snapshot_slots = 1; }
        if (variant == 2) { options.context_cache.hybrid.tool_call_hold = std::chrono::seconds(30); }
        if (variant == 3) {
            options.context_cache.hybrid.host_state_precision = infernix::HybridHostStatePrecision::Fp24;
        }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "Qwen3.8-Flash-Next normalization accepted an unservable cache");
    }
    // The Disk tier: Qwen3.8-Flash-Next only, where it replaces the Host tier file and may stand
    // without a Host tier; a size needs its directory.
    {
        EngineOptions options;
        options.context_cache.host_capacity_bytes  = 0;
        options.context_cache.hybrid.disk_directory = "disk-tier";
        const infernix::ContextCacheOptions out =
            normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp).context_cache;
        failures += check(out.host_capacity_bytes == 0U &&
                              out.hybrid.disk_capacity_bytes == infernix::kDefaultPrefixDiskCacheBytes,
                          "a Disk tier without a Host tier was not accepted with its default size");
    }
    for (int variant = 0; variant < 4; ++variant) {
        EngineOptions options;
        auto architecture = infernix::models::Architecture::Qwen4Exp;
        if (variant == 0) { options.context_cache.hybrid.persistent_file = "file.cache"; }
        if (variant == 1) {
            options.context_cache.hybrid.disk_directory = "disk-tier";
            architecture                                = infernix::models::Architecture::Qwen3_5;
        }
        if (variant == 2) { options.context_cache.hybrid.disk_capacity_bytes = 1ULL << 30; }
        if (variant == 3) {
            options.context_cache.hybrid.disk_directory      = "disk-tier";
            options.context_cache.hybrid.disk_capacity_bytes = 0;
        }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options, architecture);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "normalization accepted a Disk tier or cache file it cannot serve");
    }
    {
        EngineOptions options;
        options.context_cache.enabled = false;
        bool accepted = true;
        try {
            (void)normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp);
        } catch (const std::invalid_argument&) { accepted = false; }
        failures += check(accepted, "Qwen3.8-Flash-Next refused a disabled context cache");
    }

    // The same normalization owns the speculative draft-confidence gate (--spec-min-p): only
    // Qwen3.8-Flash-Next's MTP rounds have it, so every other combination is refused, not ignored.
    for (int variant = 0; variant < 5; ++variant) {
        EngineOptions options;
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
        options.speculative.draft_min_p  = variant == 3 ? 1.5F : 0.25F;
        auto architecture                = infernix::models::Architecture::Qwen4Exp;
        if (variant == 1) { architecture = infernix::models::Architecture::Qwen3_5; }
        if (variant == 2) { options.speculative.backend = infernix::SpeculativeBackend::DFlash; }
        if (variant == 4) { options.speculative.draft_min_p = 0.0F; }
        bool rejected = false;
        try {
            const EngineOptions out = normalize_engine_options(options, architecture);
            failures += check(out.speculative.draft_min_p == options.speculative.draft_min_p,
                              "normalization changed --spec-min-p");
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected == (variant == 1 || variant == 2 || variant == 3),
                          "--spec-min-p was misjudged for its model, backend or range");
    }

    // --experts: every model refuses a malformed spec before the artifact is opened.
    for (const Architecture architecture : {Architecture::Qwen3_5, Architecture::Qwen4Exp}) {
        const auto& rules = infernix::models::family_option_rules(architecture);
        for (const auto* bad :
             {"vram", "ram=50%", "vram=0", "vram=all,ram=5", "vram=50,ram=25%", "disk=1"}) {
            EngineOptions options;
            options.artifact_path = "model.ninfer";
            options.experts_spec  = bad;
            bool rejected         = false;
            try {
                infernix::runtime::validate_engine_options(options, rules);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, (std::string("--experts must reject ") + bad).c_str());
        }
        EngineOptions options;
        options.artifact_path = "model.ninfer";
        options.experts_spec        = "vram=60%,ram=25%,ssd=15%";
        options.cpu_expert_workers  = 14;
        options.cpu_expert_jobs     = 16;
        options.cpu_pcie_share_spec = "128,104@4";
        options.logits_dtype        = infernix::LogitsDtype::BF16; // the logits dtype both families take
        bool accepted               = true;
        try {
            infernix::runtime::validate_engine_options(options, rules);
        } catch (const std::invalid_argument&) { accepted = false; }
        failures += check(accepted, "--experts and CPU offload options refused a valid spec");
        for (const auto* bad_share : {"257", "101%", "128@4", "128,104@1", "bad"}) {
            EngineOptions bad_opts;
            bad_opts.artifact_path       = "model.ninfer";
            bad_opts.cpu_pcie_share_spec = bad_share;
            bool rejected                = false;
            try {
                infernix::runtime::validate_engine_options(bad_opts, rules);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, (std::string("--cpu-pcie-share must reject ") + bad_share).c_str());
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

    // GLM-5.3-Flash auto Host prefix tier sizing: >= 1 full max_context line when all lanes fit
    // in the VRAM KV pool, 2-3 lines when oversubscribed, and explicit --host-context-mib overrides.
    {
        auto glm_default = [&](std::uint32_t max_context, std::uint32_t concurrency,
                               infernix::KvCapacityPolicy kv_cap,
                               infernix::KvCacheStorage kv_dtype =
                                   infernix::KvCacheStorage::Int8Group64) {
            EngineOptions o;
            o.max_context     = max_context;
            o.max_concurrency = concurrency;
            o.kv_capacity     = kv_cap;
            o.kv_cache        = kv_dtype;
            return normalize_engine_options(o, Architecture::Glm5Next);
        };
        const EngineOptions fit_262k =
            glm_default(262144, 4, infernix::KvCapacityPolicy::automatic());
        const EngineOptions fit_524k =
            glm_default(524288, 4, infernix::KvCapacityPolicy::automatic());
        const EngineOptions over2_524k =
            glm_default(524288, 4, infernix::KvCapacityPolicy::explicit_capacity(1048576));
        const EngineOptions over3_524k =
            glm_default(524288, 6, infernix::KvCapacityPolicy::explicit_capacity(1048576));
        const EngineOptions over3_1m =
            glm_default(1048576, 6, infernix::KvCapacityPolicy::explicit_capacity(1048576));
        const EngineOptions bf16_524k =
            glm_default(524288, 4, infernix::KvCapacityPolicy::automatic(),
                        infernix::KvCacheStorage::BFloat16);
        failures += check(fit_262k.context_cache.host_capacity_auto &&
                              *fit_262k.context_cache.host_capacity_bytes >= (2ULL << 30) &&
                              *fit_262k.context_cache.host_capacity_bytes <= (3ULL << 30),
                          "Glm5Next auto Host tier holds >= 1 full 262K INT8 line");
        failures += check(*fit_524k.context_cache.host_capacity_bytes >= (3584ULL << 20) &&
                              *fit_524k.context_cache.host_capacity_bytes <= (4096ULL << 20),
                          "Glm5Next auto Host tier scales to ~1 full 524K INT8 line when VRAM fits");
        failures += check(*over2_524k.context_cache.host_capacity_bytes >
                              *fit_524k.context_cache.host_capacity_bytes &&
                              *over2_524k.context_cache.host_capacity_bytes >= (7ULL << 30),
                          "Glm5Next auto Host tier scales to ~2 lines at 2x KV oversubscription");
        failures += check(*over3_524k.context_cache.host_capacity_bytes >
                              *over2_524k.context_cache.host_capacity_bytes &&
                              *over3_524k.context_cache.host_capacity_bytes >= (11ULL << 30),
                          "Glm5Next auto Host tier scales to ~3 lines at >2x KV oversubscription");
        failures += check(*over3_1m.context_cache.host_capacity_bytes >= (20ULL << 30),
                          "Glm5Next auto Host tier scales to ~3 lines at 1M oversubscribed context");
        failures += check(*bf16_524k.context_cache.host_capacity_bytes >
                              *fit_524k.context_cache.host_capacity_bytes,
                          "Glm5Next auto Host tier accounts for larger BF16 KV pages");

        EngineOptions explicit_host;
        explicit_host.max_context                       = 524288;
        explicit_host.max_concurrency                   = 6;
        explicit_host.kv_capacity                       = infernix::KvCapacityPolicy::explicit_capacity(1048576);
        explicit_host.kv_cache                          = infernix::KvCacheStorage::Int8Group64;
        explicit_host.context_cache.host_capacity_bytes = 4096ULL << 20;
        const EngineOptions out_explicit =
            normalize_engine_options(explicit_host, Architecture::Glm5Next);
        failures += check(!out_explicit.context_cache.host_capacity_auto &&
                              out_explicit.context_cache.host_capacity_bytes == (4096ULL << 20),
                          "Glm5Next explicit --host-context-mib overrides automatic sizing");

        // Glm5Next Disk tier: supports RAM+Disk and Disk-only (--host-context-mib 0).
        EngineOptions glm_disk_only;
        glm_disk_only.context_cache.host_capacity_bytes  = 0;
        glm_disk_only.context_cache.hybrid.disk_directory = "glm-disk-tier";
        const infernix::ContextCacheOptions out_glm_disk =
            normalize_engine_options(glm_disk_only, Architecture::Glm5Next).context_cache;
        failures += check(out_glm_disk.host_capacity_bytes == 0U &&
                              out_glm_disk.hybrid.disk_capacity_bytes ==
                                  infernix::kDefaultPrefixDiskCacheBytes &&
                              out_glm_disk.hybrid.max_new_taps == 8U,
                          "Glm5Next Disk-only tier was not accepted with default size");

        EngineOptions glm_no_backing;
        glm_no_backing.context_cache.host_capacity_bytes = 0;
        bool glm_rejected = false;
        try {
            (void)normalize_engine_options(glm_no_backing, Architecture::Glm5Next);
        } catch (const std::invalid_argument&) { glm_rejected = true; }
        failures += check(glm_rejected, "Glm5Next accepted 0 Host and no Disk tier");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
