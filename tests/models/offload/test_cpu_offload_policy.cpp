// Centralized CPU expert offload spec parser (runtime/engine/cpu_offload_spec.h) and explicit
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
    check_rejects("", "empty string");
    check_rejects("auto", "legacy 'auto'");
    check_rejects(" auto ", "trimmed 'auto'");

    const auto single_int = rt::parse_cpu_pcie_share_spec("104");
    check(single_int.narrow_share == 104 && !single_int.wide_share && !single_int.wide_share_from,
          "single integer 256th share");

    const auto zero_int = rt::parse_cpu_pcie_share_spec("0");
    check(zero_int.narrow_share == 0 && !zero_int.wide_share, "0 share (all CPU)");

    const auto full_int = rt::parse_cpu_pcie_share_spec("256");
    check(full_int.narrow_share == 256 && !full_int.wide_share, "256 share (all PCIe)");

    const auto half_pct = rt::parse_cpu_pcie_share_spec("50%");
    check(half_pct.narrow_share == 128 && !half_pct.wide_share, "50% rounds to 128");

    const auto dec_pct = rt::parse_cpu_pcie_share_spec("40.6%");
    check(dec_pct.narrow_share == 104, "40.6% rounds to 104");

    const auto full_pct = rt::parse_cpu_pcie_share_spec("100%");
    check(full_pct.narrow_share == 256, "100% rounds to 256");

    const auto zero_pct = rt::parse_cpu_pcie_share_spec("0%");
    check(zero_pct.narrow_share == 0, "0% rounds to 0");

    const auto split_no_at = rt::parse_cpu_pcie_share_spec("128,104");
    check(split_no_at.narrow_share == 128 && split_no_at.wide_share == 104 && !split_no_at.wide_share_from,
          "narrow,wide without @cols");

    const auto split_at = rt::parse_cpu_pcie_share_spec("50%,40.6%@4");
    check(split_at.narrow_share == 128 && split_at.wide_share == 104 && split_at.wide_share_from == 4,
          "percentage narrow,wide@4");

    const auto zero_wide = rt::parse_cpu_pcie_share_spec("128,0@8");
    check(zero_wide.narrow_share == 128 && zero_wide.wide_share == 0 && zero_wide.wide_share_from == 8,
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
    // Explicit narrow,wide@4 on 32 HW threads.
    {
        offload::CpuOffloadConfig cfg{
            .workers    = 14,
            .jobs       = 16,
            .pcie_share = "128,120@4",
        };
        const auto r = offload::resolve_cpu_offload(cfg, 32);
        check(r.enabled() && r.workers == 14 && r.jobs == 16 && r.pcie_share == 128 && r.wide_share == 120 &&
                  r.wide_share_from == 4,
              "explicit narrow,wide@4 resolution");
        check(r.describe().find("128/256 narrow, 120/256 from 4 cols") != std::string::npos,
              "describe reports narrow/wide shares");
    }
    // Workers clamp to hardware_threads; jobs clamp to kMaxCpuExpertJobs.
    {
        offload::CpuOffloadConfig cfg{
            .workers    = 14,
            .jobs       = 16,
            .pcie_share = "128,104@4",
        };
        const auto r = offload::resolve_cpu_offload(cfg, 8);
        check(r.workers == 8 && r.jobs == 16 && r.pcie_share == 128 && r.wide_share == 104 &&
                  r.wide_share_from == 4,
              "workers clamp to hardware thread count");
    }
    // Equal narrow/wide shares collapse wide_share_from to 0.
    {
        offload::CpuOffloadConfig cfg{
            .workers    = 14,
            .jobs       = 16,
            .pcie_share = "104,104@4",
        };
        const auto r = offload::resolve_cpu_offload(cfg, 32);
        check(r.pcie_share == 104 && r.wide_share == 0 && r.wide_share_from == 0,
              "equal narrow/wide shares collapse to uniform pcie_share");
        check(r.describe().find("PCIe share 104/256") != std::string::npos, "describe formats uniform share");
    }
    // Single share applies to every width (clears wide_share_from).
    {
        offload::CpuOffloadConfig cfg{
            .workers    = 12,
            .jobs       = 24,
            .pcie_share = "96",
        };
        const auto r = offload::resolve_cpu_offload(cfg, 32);
        check(r.workers == 12 && r.jobs == 24 && r.pcie_share == 96 && r.wide_share == 0 && r.wide_share_from == 0,
              "single share overrides workers, jobs and uniform share");
    }
    // narrow,wide without @cols uses kDefaultCpuWideShareFrom (4).
    {
        offload::CpuOffloadConfig cfg{
            .workers    = 14,
            .jobs       = 16,
            .pcie_share = "128,96",
        };
        const auto r = offload::resolve_cpu_offload(cfg, 32);
        check(r.pcie_share == 128 && r.wide_share == 96 && r.wide_share_from == offload::kDefaultCpuWideShareFrom,
              "narrow,wide inherits kDefaultCpuWideShareFrom");
    }
    // narrow,0@8 preserves zero wide share from 8 cols.
    {
        offload::CpuOffloadConfig cfg{
            .workers    = 14,
            .jobs       = 16,
            .pcie_share = "128,0@8",
        };
        const auto r = offload::resolve_cpu_offload(cfg, 32);
        check(r.pcie_share == 128 && r.wide_share == 0 && r.wide_share_from == 8,
              "128,0@8 preserves zero wide share from 8 cols");
    }
    // 0 workers or 0 jobs disables CPU offload cleanly.
    {
        offload::CpuOffloadConfig off_w{.workers = 0, .jobs = 16, .pcie_share = "128"};
        const auto rw = offload::resolve_cpu_offload(off_w, 32);
        check(!rw.enabled() && rw.workers == 0 && rw.describe().find("disabled") != std::string::npos,
              "workers=0 disables CPU offload");

        offload::CpuOffloadConfig off_j{.workers = 14, .jobs = 0, .pcie_share = "128"};
        const auto rj = offload::resolve_cpu_offload(off_j, 32);
        check(!rj.enabled() && rj.jobs == 0, "jobs=0 disables CPU offload");
    }
    // Invalid or legacy "auto" pcie_share fails fast.
    for (const char* bad : {"", "auto"}) {
        offload::CpuOffloadConfig cfg{.workers = 14, .jobs = 16, .pcie_share = bad};
        bool rejected = false;
        try {
            (void)offload::resolve_cpu_offload(cfg, 32);
        } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "resolve_cpu_offload must reject empty or 'auto' pcie_share");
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
