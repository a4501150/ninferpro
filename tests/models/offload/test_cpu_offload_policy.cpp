// Centralized CPU expert offload spec parser (runtime/engine/cpu_offload_spec.h) and policy
// resolver (models/offload/cpu_offload_policy.h). Host only.

#include "models/offload/cpu_offload_policy.h"
#include "runtime/engine/cpu_offload_spec.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace offload = infernix::models::offload;
namespace rt      = infernix::runtime;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

void check_rejects(const char* spec, const char* why) {
    bool rejected = false;
    try {
        (void)rt::parse_cpu_pcie_share_spec(spec);
    } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) {
        std::fprintf(stderr, "FAIL: expected parse_cpu_pcie_share_spec(\"%s\") to reject (%s)\n", spec, why);
        ++g_failures;
    }
}

void test_parse_spec() {
    check(rt::parse_cpu_pcie_share_spec("").is_auto, "empty string is auto");
    check(rt::parse_cpu_pcie_share_spec("auto").is_auto, "'auto' is auto");
    check(rt::parse_cpu_pcie_share_spec(" auto ").is_auto, "trimmed 'auto' is auto");

    const auto single_int = rt::parse_cpu_pcie_share_spec("104");
    check(!single_int.is_auto && single_int.narrow_share == 104 && !single_int.wide_share &&
              !single_int.wide_share_from,
          "single integer 256th share");

    const auto zero_int = rt::parse_cpu_pcie_share_spec("0");
    check(!zero_int.is_auto && zero_int.narrow_share == 0 && !zero_int.wide_share, "0 share (all CPU)");

    const auto full_int = rt::parse_cpu_pcie_share_spec("256");
    check(!full_int.is_auto && full_int.narrow_share == 256 && !full_int.wide_share, "256 share (all PCIe)");

    const auto half_pct = rt::parse_cpu_pcie_share_spec("50%");
    check(!half_pct.is_auto && half_pct.narrow_share == 128 && !half_pct.wide_share, "50% rounds to 128");

    const auto dec_pct = rt::parse_cpu_pcie_share_spec("40.6%");
    check(!dec_pct.is_auto && dec_pct.narrow_share == 104, "40.6% rounds to 104");

    const auto full_pct = rt::parse_cpu_pcie_share_spec("100%");
    check(!full_pct.is_auto && full_pct.narrow_share == 256, "100% rounds to 256");

    const auto zero_pct = rt::parse_cpu_pcie_share_spec("0%");
    check(!zero_pct.is_auto && zero_pct.narrow_share == 0, "0% rounds to 0");

    const auto split_no_at = rt::parse_cpu_pcie_share_spec("128,104");
    check(!split_no_at.is_auto && split_no_at.narrow_share == 128 && split_no_at.wide_share == 104 &&
              !split_no_at.wide_share_from,
          "narrow,wide without @cols");

    const auto split_at = rt::parse_cpu_pcie_share_spec("50%,40.6%@4");
    check(!split_at.is_auto && split_at.narrow_share == 128 && split_at.wide_share == 104 &&
              split_at.wide_share_from == 4,
          "percentage narrow,wide@4");

    const auto zero_wide = rt::parse_cpu_pcie_share_spec("128,0@8");
    check(!zero_wide.is_auto && zero_wide.narrow_share == 128 && zero_wide.wide_share == 0 &&
              zero_wide.wide_share_from == 8,
          "narrow,0@8 allows zero wide share");

    check_rejects("   ", "blank whitespace");
    check_rejects("-1", "negative integer");
    check_rejects("257", "above 256");
    check_rejects("101%", "above 100%");
    check_rejects("100.1%", "above 100.0%");
    check_rejects("40.65%", "two decimal digits");
    check_rejects("50.%", "trailing dot before %");
    check_rejects("128@4", "@cols without wide share");
    check_rejects("128@4,104", "@cols on narrow share");
    check_rejects("128,104@1", "@cols below 2");
    check_rejects("128,104@65", "@cols above 64");
    check_rejects("128,104,96", "three shares");
    check_rejects("128,", "empty wide share");
    check_rejects(",104", "empty narrow share");
    check_rejects("128,104@4@8", "double @");
    check_rejects("half", "non-numeric text");
}

void test_resolve_policy() {
    constexpr offload::CpuOffloadProfile profile{
        .default_workers      = 14,
        .default_ggml_workers = 16,
        .default_jobs         = 16,
        .default_wide_from    = 4,
        .fast_nvfp4_narrow    = 128,
        .fast_nvfp4_wide      = 120,
        .fast_ggml_narrow     = 128,
        .fast_ggml_wide       = 104,
        .slow_nvfp4_narrow    = 85,
        .slow_nvfp4_wide      = 51,
        .slow_ggml_narrow     = 85,
        .slow_ggml_wide       = 64,
    };

    // Auto on fast link (PCIe x16, 57.9 GB/s), 32 HW threads.
    {
        const auto r = offload::resolve_cpu_offload({}, profile, offload::CpuExpertFormat::Nvfp4W4A16, 57.9e9, 32);
        check(r.enabled() && r.workers == 14 && r.jobs == 16 && r.pcie_share == 128 && r.wide_share == 120 &&
                  r.wide_share_from == 4 && r.fast_link && !r.manual_workers && !r.manual_jobs && !r.manual_share,
              "auto fast NVFP4 resolution");
        check(r.describe().find("128/256 narrow, 120/256 from 4 cols") != std::string::npos,
              "describe reports narrow/wide auto shares");
    }
    // Auto on fast link, GGUF format takes default_ggml_workers and fast_ggml shares.
    {
        const auto r = offload::resolve_cpu_offload({}, profile, offload::CpuExpertFormat::Ggml, 57.9e9, 32);
        check(r.workers == 16 && r.jobs == 16 && r.pcie_share == 128 && r.wide_share == 104 &&
                  r.wide_share_from == 4,
              "auto fast GGUF resolution");
    }
    // Auto on narrow link (PCIe x8, 27.5 GB/s), clamped to 8 HW threads.
    {
        const auto r = offload::resolve_cpu_offload({}, profile, offload::CpuExpertFormat::Nvfp4W4A16, 27.5e9, 8);
        check(r.workers == 8 && !r.fast_link && r.pcie_share == 85 && r.wide_share == 51 && r.wide_share_from == 4,
              "auto narrow link and HW worker clamp");
    }
    // Equal auto narrow/wide shares collapse wide_share_from to 0.
    {
        offload::CpuOffloadProfile equal = profile;
        equal.fast_nvfp4_narrow          = 104;
        equal.fast_nvfp4_wide            = 104;
        const auto r = offload::resolve_cpu_offload({}, equal, offload::CpuExpertFormat::Nvfp4W4A16, 57.9e9, 32);
        check(r.pcie_share == 104 && r.wide_share == 0 && r.wide_share_from == 0,
              "equal narrow/wide shares collapse to uniform pcie_share");
        check(r.describe().find("104/256 (auto") != std::string::npos, "describe formats uniform share");
    }
    // Manual single share applies to every width (clears wide_share_from).
    {
        offload::CpuOffloadConfig cfg{
            .workers    = infernix::PolicyValue<std::uint32_t>::explicit_value(12),
            .jobs       = infernix::PolicyValue<std::uint32_t>::explicit_value(24),
            .pcie_share = infernix::PolicyValue<std::string>::explicit_value("96"),
        };
        const auto r = offload::resolve_cpu_offload(cfg, profile, offload::CpuExpertFormat::Ggml, 57.9e9, 32);
        check(r.workers == 12 && r.jobs == 24 && r.pcie_share == 96 && r.wide_share == 0 && r.wide_share_from == 0 &&
                  r.manual_workers && r.manual_jobs && r.manual_share,
              "manual single share overrides workers, jobs and uniform share");
    }
    // Manual narrow,wide without @cols inherits profile.default_wide_from.
    {
        offload::CpuOffloadConfig cfg{
            .pcie_share = infernix::PolicyValue<std::string>::explicit_value("128,96"),
        };
        const auto r = offload::resolve_cpu_offload(cfg, profile, offload::CpuExpertFormat::Nvfp4W4A16, 57.9e9, 32);
        check(r.pcie_share == 128 && r.wide_share == 96 && r.wide_share_from == 4 && r.manual_share,
              "manual narrow,wide inherits default_wide_from");
    }
    // Manual narrow,wide@8 overrides threshold; manual 0 wide share preserves wide_share_from.
    {
        offload::CpuOffloadConfig cfg{
            .pcie_share = infernix::PolicyValue<std::string>::explicit_value("128,0@8"),
        };
        const auto r = offload::resolve_cpu_offload(cfg, profile, offload::CpuExpertFormat::Nvfp4W4A16, 57.9e9, 32);
        check(r.pcie_share == 128 && r.wide_share == 0 && r.wide_share_from == 8,
              "manual 128,0@8 preserves zero wide share from 8 cols");
    }
    // Manual 0 workers or 0 jobs disables CPU offload cleanly.
    {
        offload::CpuOffloadConfig off_w{
            .workers = infernix::PolicyValue<std::uint32_t>::explicit_value(0),
        };
        const auto rw = offload::resolve_cpu_offload(off_w, profile, offload::CpuExpertFormat::Nvfp4W4A16, 57.9e9, 32);
        check(!rw.enabled() && rw.workers == 0 && rw.describe().find("disabled (manual)") != std::string::npos,
              "workers=0 disables CPU offload");

        offload::CpuOffloadConfig off_j{
            .jobs = infernix::PolicyValue<std::uint32_t>::explicit_value(0),
        };
        const auto rj = offload::resolve_cpu_offload(off_j, profile, offload::CpuExpertFormat::Nvfp4W4A16, 57.9e9, 32);
        check(!rj.enabled() && rj.jobs == 0, "jobs=0 disables CPU offload");
    }
    // Unset fields fail fast.
    for (int which = 0; which < 3; ++which) {
        offload::CpuOffloadConfig cfg;
        if (which == 0) { cfg.workers = infernix::PolicyValue<std::uint32_t>::unset(); }
        if (which == 1) { cfg.jobs = infernix::PolicyValue<std::uint32_t>::unset(); }
        if (which == 2) { cfg.pcie_share = infernix::PolicyValue<std::string>::unset(); }
        bool rejected = false;
        try {
            (void)offload::resolve_cpu_offload(cfg, profile, offload::CpuExpertFormat::Nvfp4W4A16, 57.9e9, 32);
        } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "resolve_cpu_offload must reject Unset fields");
    }
}

} // namespace

int main() {
    test_parse_spec();
    test_resolve_policy();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: %d checks failed\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_cpu_offload_policy\n");
    return 0;
}
