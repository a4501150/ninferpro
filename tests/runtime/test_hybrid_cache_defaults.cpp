#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"
#include "models/registry.h"
#include "runtime/engine/engine_options.h"

#include <chrono>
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
using infernix::PolicyValue;
using infernix::models::Architecture;

EngineOptions normalize_engine_options(EngineOptions options,
                                       Architecture architecture = Architecture::Qwen3_5) {
    return infernix::runtime::normalize_engine_options(
        std::move(options), infernix::models::family_option_rules(architecture));
}

} // namespace

int main() {
    int failures = 0;

    // The prefix cache derives every automatic tuning value from the rest of the configuration.
    // With automatic Host tier (resolved at startup from the loaded checkpoint geometry on Qwen3.5)
    // at concurrency 2 and a 2048-token chunk: one resident snapshot per lane plus one staging slot
    // = 3, 8 taps, ladder max(4096, 2 * 2048) = 4096 and minimum gap max(1024, 2048) = 2048.
    {
        EngineOptions options;
        options.max_concurrency                  = 2;
        options.prefill_chunk                    = PolicyValue<std::uint32_t>::explicit_value(2048);
        const EngineOptions normalized           = normalize_engine_options(options);
        const infernix::ContextCacheOptions& out = normalized.context_cache;
        failures +=
            check(out.host_capacity.is_auto() &&
                      out.host_capacity_bytes() == 0U &&
                      out.hybrid.device_snapshot_slots.resolved() == 3U &&
                      out.hybrid.max_new_taps.resolved() == 8U &&
                      out.hybrid.tap_ladder_tokens.resolved() == 4096U &&
                      out.hybrid.tap_min_gap_tokens.resolved() == 2048U,
                  "prefix cache defaults did not derive from concurrency, chunk and Host tier");
    }

    // Without a Host tier Device slots are the only snapshot storage: two spare slots and a
    // two-tap budget. A large chunk coarsens the ladder: max(4096, 2 * 8192) and max(1024, 8192).
    {
        EngineOptions options;
        options.max_concurrency             = 8;
        options.prefill_chunk               = PolicyValue<std::uint32_t>::explicit_value(8192);
        options.context_cache.host_capacity = PolicyValue<std::size_t>::explicit_value(0);
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures +=
            check(out.host_capacity.is_explicit() && out.host_capacity_bytes() == 0U &&
                      out.hybrid.device_snapshot_slots.resolved() == 10U &&
                      out.hybrid.max_new_taps.resolved() == 2U &&
                      out.hybrid.tap_ladder_tokens.resolved() == 16384U &&
                      out.hybrid.tap_min_gap_tokens.resolved() == 8192U,
                  "Device-only prefix cache defaults are wrong");
    }

    // Explicit overrides are kept verbatim.
    {
        EngineOptions options;
        options.max_concurrency = 4;
        options.context_cache.hybrid.device_snapshot_slots =
            PolicyValue<std::uint32_t>::explicit_value(12);
        options.context_cache.hybrid.max_new_taps =
            PolicyValue<std::uint32_t>::explicit_value(3);
        options.context_cache.hybrid.tap_ladder_tokens =
            PolicyValue<std::uint32_t>::explicit_value(8192);
        options.context_cache.hybrid.tap_min_gap_tokens =
            PolicyValue<std::uint32_t>::explicit_value(512);
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures += check(out.hybrid.device_snapshot_slots.resolved() == 12U &&
                              out.hybrid.max_new_taps.resolved() == 3U &&
                              out.hybrid.tap_ladder_tokens.resolved() == 8192U &&
                              out.hybrid.tap_min_gap_tokens.resolved() == 512U,
                          "explicit prefix cache overrides were not preserved");
    }

    // A disabled cache keeps no snapshot slots and no Host tier, and refuses capacities for them.
    {
        EngineOptions options;
        options.context_cache.enabled           = false;
        const infernix::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures += check(out.host_capacity_bytes() == 0U &&
                              out.hybrid.device_snapshot_slots.resolved() == 0U,
                          "a disabled prefix cache kept snapshot or Host capacity");
    }
    for (int variant = 0; variant < 2; ++variant) {
        EngineOptions options;
        options.context_cache.enabled = false;
        if (variant == 0) {
            options.context_cache.host_capacity =
                PolicyValue<std::size_t>::explicit_value(1ULL << 30);
        }
        if (variant == 1) {
            options.context_cache.hybrid.device_snapshot_slots =
                PolicyValue<std::uint32_t>::explicit_value(2);
        }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a disabled prefix cache accepted a capacity");
    }

    // Unset policies must fail fast in validate_engine_options.
    for (int variant = 0; variant < 10; ++variant) {
        EngineOptions options;
        options.artifact_path = "model.ninfer";
        switch (variant) {
        case 0: options.kv_capacity = infernix::KvCapacityPolicy::unset(); break;
        case 1: options.vram_headroom_bytes = PolicyValue<std::size_t>::unset(); break;
        case 2: options.prefill_chunk = PolicyValue<std::uint32_t>::unset(); break;
        case 3: options.prefill_chunk_beside_decode = PolicyValue<std::uint32_t>::unset(); break;
        case 4: options.experts = PolicyValue<std::string>::unset(); break;
        case 5: options.cpu_expert_workers = PolicyValue<std::uint32_t>::unset(); break;
        case 6: options.cpu_expert_jobs = PolicyValue<std::uint32_t>::unset(); break;
        case 7: options.cpu_pcie_share = PolicyValue<std::string>::unset(); break;
        case 8: options.vision_offload = infernix::VisionOffload::Unset; break;
        case 9: options.context_cache.host_capacity = PolicyValue<std::size_t>::unset(); break;
        }
        bool rejected = false;
        try {
            infernix::runtime::validate_engine_options(
                options, infernix::models::family_option_rules(Architecture::Qwen3_5));
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "validate_engine_options accepted an Unset policy field");
    }

    // Out-of-range tuning is rejected.
    for (int variant = 0; variant < 3; ++variant) {
        EngineOptions options;
        if (variant == 0) {
            options.context_cache.hybrid.device_snapshot_slots =
                PolicyValue<std::uint32_t>::explicit_value(0);
        }
        if (variant == 1) {
            options.context_cache.hybrid.device_snapshot_slots =
                PolicyValue<std::uint32_t>::explicit_value(65);
        }
        if (variant == 2) {
            options.context_cache.hybrid.tap_min_gap_tokens =
                PolicyValue<std::uint32_t>::explicit_value(16);
        }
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

    // Qwen3.8-Flash-Next resolves its own automatic policies: auto Host tier computed from KV +
    // 4 recurrent snapshots per lane (no hardcoded GiB floor), no Device snapshot slots, common
    // tap budget. Qwen3.5 defers auto Host sizing to startup after loading checkpoint geometry.
    {
        EngineOptions options;
        options.max_concurrency = 2;
        const EngineOptions qwen4_options =
            normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp);
        const infernix::ContextCacheOptions& qwen4 = qwen4_options.context_cache;
        // At default 4096 context, C=2, BF16: 1 line (~110 MiB KV) + 8 * 110 MiB = ~990 MiB -> 1024 MiB.
        failures += check(qwen4.host_capacity.is_auto() &&
                              qwen4.host_capacity_bytes() >= (960ULL << 20) &&
                              qwen4.host_capacity_bytes() <= (1152ULL << 20) &&
                              qwen4.hybrid.device_snapshot_slots.resolved() == 0U &&
                              qwen4.hybrid.max_new_taps.resolved() == 8U,
                          "Qwen3.8-Flash-Next prefix cache defaults are wrong");
        const EngineOptions qwen35_options = normalize_engine_options(options);
        const infernix::ContextCacheOptions& qwen35 = qwen35_options.context_cache;
        failures += check(qwen35.host_capacity.is_auto() &&
                              qwen35.host_capacity_bytes() == 0U &&
                              qwen35.hybrid.device_snapshot_slots.resolved() == 3U,
                          "Qwen3.5 prefix cache defaults changed");
        failures += check(qwen4_options.prefill_chunk.resolved() == 16384U &&
                              qwen4.hybrid.tap_ladder_tokens.resolved() == 8192U &&
                              qwen4.hybrid.tap_min_gap_tokens.resolved() == 4096U,
                          "Qwen3.8-Flash-Next prefill chunk or ladder defaults are wrong");
        failures += check(qwen35_options.prefill_chunk.resolved() == 1024U &&
                              qwen35.hybrid.tap_ladder_tokens.resolved() == 4096U &&
                              qwen35.hybrid.tap_min_gap_tokens.resolved() == 1024U,
                          "Qwen3.5 prefill chunk or ladder defaults changed");

        // Qwen3.8-Flash-Next auto Host tier scales with concurrency and KV oversubscription.
        EngineOptions qwen4_fit;
        qwen4_fit.max_context     = 262144;
        qwen4_fit.max_concurrency = 6;
        qwen4_fit.kv_capacity     = infernix::KvCapacityPolicy::automatic();
        qwen4_fit.kv_cache        = infernix::KvCacheStorage::Int8Group64;
        const EngineOptions qwen4_fit_out =
            normalize_engine_options(qwen4_fit, Architecture::Qwen4Exp);
        // 1 line (3.65 GiB) + 24 * 110 MiB (2.58 GiB) -> 6.25 GiB (6400 MiB).
        failures += check(qwen4_fit_out.context_cache.host_capacity.is_auto() &&
                              qwen4_fit_out.context_cache.host_capacity_bytes() >= (6144ULL << 20) &&
                              qwen4_fit_out.context_cache.host_capacity_bytes() <= (6656ULL << 20),
                          "Qwen3.8-Flash-Next auto Host tier sizes 1 line + 4 snaps/lane without 8 GiB floor");

        EngineOptions qwen4_over;
        qwen4_over.max_context     = 262144;
        qwen4_over.max_concurrency = 6;
        qwen4_over.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(524288);
        qwen4_over.kv_cache        = infernix::KvCacheStorage::Int8Group64;
        const EngineOptions qwen4_over_out =
            normalize_engine_options(qwen4_over, Architecture::Qwen4Exp);
        // 3 lines (10.95 GiB) + 24 * 110 MiB (2.58 GiB) -> ~13.56 GiB.
        failures += check(qwen4_over_out.context_cache.host_capacity.is_auto() &&
                              qwen4_over_out.context_cache.host_capacity_bytes() >= (13ULL << 30) &&
                              qwen4_over_out.context_cache.host_capacity_bytes() >
                                  qwen4_fit_out.context_cache.host_capacity_bytes(),
                          "Qwen3.8-Flash-Next auto Host tier scales with KV oversubscription");

        // Tool-call holds: on by default for Qwen3.5, absent for Qwen3.8-Flash-Next, explicit
        // values (zero turns them off) kept, and a disabled cache has none.
        failures += check(qwen35.hybrid.tool_call_hold.resolved() == infernix::kDefaultToolCallHold &&
                              qwen4.hybrid.tool_call_hold.resolved() == std::chrono::milliseconds{0},
                          "tool-call hold defaults are wrong");
        EngineOptions off = options;
        off.context_cache.hybrid.tool_call_hold =
            PolicyValue<std::chrono::milliseconds>::explicit_value(std::chrono::milliseconds{0});
        failures += check(normalize_engine_options(off).context_cache.hybrid.tool_call_hold.resolved() ==
                              std::chrono::milliseconds{0},
                          "an explicit zero tool-call hold was not kept");
        EngineOptions disabled;
        disabled.context_cache.enabled = false;
        failures +=
            check(normalize_engine_options(disabled).context_cache.hybrid.tool_call_hold.resolved() ==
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
        bool rejected            = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--expert-tail-skip was accepted on Qwen3.5");
        failures += check(normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp)
                                  .expert_tail_skip == 7U,
                          "--expert-tail-skip did not reach Qwen3.8-Flash-Next");
    }

    for (int variant = 0; variant < 3; ++variant) {
        EngineOptions options;
        options.context_cache.hybrid.tool_call_hold =
            PolicyValue<std::chrono::milliseconds>::explicit_value(
                std::chrono::seconds(variant == 0 ? -1 : 30));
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
        bool rejected                                     = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(!rejected, "Qwen3.5 rejected a supported Host state precision");
    }

    // Qwen3.8-Flash-Next refuses what its binding cannot serve: no Host tier, Device snapshot
    // slots, a tool-call hold and a packed Host state.
    for (int variant = 0; variant < 4; ++variant) {
        EngineOptions options;
        if (variant == 0) {
            options.context_cache.host_capacity = PolicyValue<std::size_t>::explicit_value(0);
        }
        if (variant == 1) {
            options.context_cache.hybrid.device_snapshot_slots =
                PolicyValue<std::uint32_t>::explicit_value(1);
        }
        if (variant == 2) {
            options.context_cache.hybrid.tool_call_hold =
                PolicyValue<std::chrono::milliseconds>::explicit_value(std::chrono::seconds(30));
        }
        if (variant == 3) {
            options.context_cache.hybrid.host_state_precision =
                infernix::HybridHostStatePrecision::Fp24;
        }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "Qwen3.8-Flash-Next normalization accepted an unservable cache");
    }

    // The Disk tier: Qwen3.8-Flash-Next / GLM-5.3-Flash only, where it replaces the Host tier file
    // and may stand without a Host tier; a size needs its directory.
    {
        EngineOptions options;
        options.context_cache.host_capacity         = PolicyValue<std::size_t>::explicit_value(0);
        options.context_cache.hybrid.disk_directory = "disk-tier";
        const infernix::ContextCacheOptions out =
            normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp).context_cache;
        failures += check(out.host_capacity_bytes() == 0U &&
                              out.hybrid.disk_capacity_bytes.resolved() ==
                                  infernix::kDefaultPrefixDiskCacheBytes,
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
        if (variant == 2) {
            options.context_cache.hybrid.disk_capacity_bytes =
                PolicyValue<std::uint64_t>::explicit_value(1ULL << 30);
        }
        if (variant == 3) {
            options.context_cache.hybrid.disk_directory = "disk-tier";
            options.context_cache.hybrid.disk_capacity_bytes =
                PolicyValue<std::uint64_t>::explicit_value(0);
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
        bool accepted                 = true;
        try {
            (void)normalize_engine_options(options, infernix::models::Architecture::Qwen4Exp);
        } catch (const std::invalid_argument&) { accepted = false; }
        failures += check(accepted, "Qwen3.8-Flash-Next refused a disabled context cache");
    }

    // --spec-min-p: only Qwen3.8-Flash-Next's MTP/DFlash2 and GLM-5.3-Flash's DFlash2 have it.
    for (int variant = 0; variant < 5; ++variant) {
        EngineOptions options;
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
        options.speculative.draft_min_p =
            PolicyValue<float>::explicit_value(variant == 3 ? 1.5F : 0.25F);
        auto architecture = infernix::models::Architecture::Qwen4Exp;
        if (variant == 1) { architecture = infernix::models::Architecture::Qwen3_5; }
        if (variant == 2) { options.speculative.backend = infernix::SpeculativeBackend::DFlash; }
        if (variant == 4) {
            options.speculative.draft_min_p = PolicyValue<float>::explicit_value(0.0F);
        }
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
            options.experts       = PolicyValue<std::string>::explicit_value(bad);
            bool rejected         = false;
            try {
                infernix::runtime::validate_engine_options(options, rules);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, (std::string("--experts must reject ") + bad).c_str());
        }
        EngineOptions options;
        options.artifact_path      = "model.ninfer";
        options.experts            = PolicyValue<std::string>::explicit_value("vram=60%,ram=25%,ssd=15%");
        options.cpu_expert_workers = PolicyValue<std::uint32_t>::explicit_value(14);
        options.cpu_expert_jobs    = PolicyValue<std::uint32_t>::explicit_value(16);
        options.cpu_pcie_share     = PolicyValue<std::string>::explicit_value("128,104@4");
        options.logits_dtype       = infernix::LogitsDtype::BF16;
        bool accepted              = true;
        try {
            infernix::runtime::validate_engine_options(options, rules);
        } catch (const std::invalid_argument&) { accepted = false; }
        failures += check(accepted, "--experts and CPU offload options refused a valid spec");
        for (const auto* bad_share : {"257", "101%", "128@4", "128,104@1", "bad"}) {
            EngineOptions bad_opts;
            bad_opts.artifact_path  = "model.ninfer";
            bad_opts.cpu_pcie_share = PolicyValue<std::string>::explicit_value(bad_share);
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
            bad_w.cpu_expert_workers = PolicyValue<std::uint32_t>::explicit_value(257);
            bool rejected            = false;
            try {
                infernix::runtime::validate_engine_options(bad_w, rules);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "cpu_expert_workers > 256 must be rejected");
        }
        {
            EngineOptions bad_j;
            bad_j.artifact_path   = "model.ninfer";
            bad_j.cpu_expert_jobs = PolicyValue<std::uint32_t>::explicit_value(513);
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
        // Small single-lane context: 1 line (~26 MiB KV) + 4 * 144 MiB = ~602 MiB -> 640 MiB (no 2 GiB floor).
        const EngineOptions small_c1 =
            glm_default(4096, 1, infernix::KvCapacityPolicy::automatic());
        failures += check(small_c1.context_cache.host_capacity.is_auto() &&
                              small_c1.context_cache.host_capacity_bytes() >= (576ULL << 20) &&
                              small_c1.context_cache.host_capacity_bytes() <= (704ULL << 20),
                          "Glm5Next auto Host tier uses physical KV + 4 snaps/lane without 2 GiB floor");
        // 262K C=4 fit: 1 line (1.59 GiB) + 16 * 144 MiB (2.25 GiB) = 3.84 GiB -> 3.875 GiB.
        failures += check(fit_262k.context_cache.host_capacity.is_auto() &&
                              fit_262k.context_cache.host_capacity_bytes() >= (3584ULL << 20) &&
                              fit_262k.context_cache.host_capacity_bytes() <= (4352ULL << 20),
                          "Glm5Next auto Host tier holds 1 full 262K INT8 line + 4 snaps/lane");
        // 524K C=4 fit: 1 line (3.19 GiB) + 16 * 144 MiB (2.25 GiB) = 5.44 GiB -> 5.50 GiB.
        failures += check(fit_524k.context_cache.host_capacity_bytes() >= (5120ULL << 20) &&
                              fit_524k.context_cache.host_capacity_bytes() <= (6144ULL << 20),
                          "Glm5Next auto Host tier scales to 1 full 524K INT8 line + 4 snaps/lane");
        // 524K C=4 2x oversubscribed: 2 lines (6.375 GiB) + 2.25 GiB = 8.625 GiB.
        failures += check(over2_524k.context_cache.host_capacity_bytes() >
                              fit_524k.context_cache.host_capacity_bytes() &&
                              over2_524k.context_cache.host_capacity_bytes() >= (8ULL << 30),
                          "Glm5Next auto Host tier scales to 2 lines + 4 snaps/lane at 2x oversubscription");
        // 524K C=6 3x oversubscribed: 3 lines (9.56 GiB) + 24 * 144 MiB (3.375 GiB) = 12.94 GiB -> 13.00 GiB.
        failures += check(over3_524k.context_cache.host_capacity_bytes() >
                              over2_524k.context_cache.host_capacity_bytes() &&
                              over3_524k.context_cache.host_capacity_bytes() >= (12ULL << 30) &&
                              over3_524k.context_cache.host_capacity_bytes() <= (14ULL << 30),
                          "Glm5Next auto Host tier scales to 3 lines + 4 snaps/lane at >2x oversubscription");
        failures += check(over3_1m.context_cache.host_capacity_bytes() >= (22ULL << 30),
                          "Glm5Next auto Host tier scales to 3 lines + 4 snaps/lane at 1M oversubscribed context");
        failures += check(bf16_524k.context_cache.host_capacity_bytes() >
                              fit_524k.context_cache.host_capacity_bytes(),
                          "Glm5Next auto Host tier accounts for larger BF16 KV pages");

        EngineOptions explicit_host;
        explicit_host.max_context     = 524288;
        explicit_host.max_concurrency = 6;
        explicit_host.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(1048576);
        explicit_host.kv_cache        = infernix::KvCacheStorage::Int8Group64;
        explicit_host.context_cache.host_capacity =
            PolicyValue<std::size_t>::explicit_value(4096ULL << 20);
        const EngineOptions out_explicit =
            normalize_engine_options(explicit_host, Architecture::Glm5Next);
        failures += check(out_explicit.context_cache.host_capacity.is_explicit() &&
                              out_explicit.context_cache.host_capacity_bytes() == (4096ULL << 20),
                          "Glm5Next explicit --host-context-mib overrides automatic sizing");

        // Glm5Next Disk tier: supports RAM+Disk and Disk-only (--host-context-mib 0).
        EngineOptions glm_disk_only;
        glm_disk_only.context_cache.host_capacity =
            PolicyValue<std::size_t>::explicit_value(0);
        glm_disk_only.context_cache.hybrid.disk_directory = "glm-disk-tier";
        const infernix::ContextCacheOptions out_glm_disk =
            normalize_engine_options(glm_disk_only, Architecture::Glm5Next).context_cache;
        failures += check(out_glm_disk.host_capacity_bytes() == 0U &&
                              out_glm_disk.hybrid.disk_capacity_bytes.resolved() ==
                                  infernix::kDefaultPrefixDiskCacheBytes &&
                              out_glm_disk.hybrid.max_new_taps.resolved() == 8U,
                          "Glm5Next Disk-only tier was not accepted with default size");

        EngineOptions glm_no_backing;
        glm_no_backing.context_cache.host_capacity =
            PolicyValue<std::size_t>::explicit_value(0);
        bool glm_rejected = false;
        try {
            (void)normalize_engine_options(glm_no_backing, Architecture::Glm5Next);
        } catch (const std::invalid_argument&) { glm_rejected = true; }
        failures += check(glm_rejected, "Glm5Next accepted 0 Host and no Disk tier");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
