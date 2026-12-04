// The offload tier's startup memory plans (docs/maintainer/qwen3_8-flash-next-design.md §9.8
// defines them for the first family). RT1, the RAM ledger: the experts
// take what the reserve and every planned allocation leave, full mode needs the banks plus the
// margin, the commit limit and the OS's pin bound limit the experts like physical memory, and the
// reserve is applied once. RT7, the VRAM sizing: the display headroom by display state, the OS budget without
// stacking the headroom on it, the graph reserve, fixed allocations that do not fit, the frame
// clamp, and the spill test with noisy free-memory readings. RT9, the sizing law's runtime target
// (the elastic pool's shrink/regrow policy was removed 2026-10-30; the client owns the placement):
// the whole-chunk target beside the pool, the headroom by display state, the OS budget, the frame
// clamp, the reserve spent by Infernix's own later allocations, and the usage baseline the elastic
// KV pool's mappings move.

#include "models/offload/memory_plan.h"

#include "models/qwen4/memory_plan.h" // graph_bound stays family-specific

#include <cstdio>
#include <deque>
#include <stdexcept>
#include <string>

using namespace infernix;
using namespace infernix::models::offload;

namespace {

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

// This machine's model: 64,801 MiB of banks, the 1.18 GiB embedding.
HostMemoryDemand flash_next() {
    HostMemoryDemand d;
    d.reserve      = 2 * kGiB;
    d.expert_banks = 64'801 * kMiB;
    d.other_pinned = 1'212'825'600; // 248,320 x 2,560 BF16
    d.later_pinned = 256 * kMiB;
    d.pageable     = 160 * kMiB;
    d.load_staging = 264 * kMiB;
    return d;
}

HostMemorySnapshot snapshot(std::uint64_t available, std::uint64_t commit) {
    HostMemorySnapshot s;
    s.total_physical     = 96 * kGiB;
    s.available_physical = available;
    s.available_commit   = commit;
    return s;
}

std::uint64_t need_for_full(const HostMemoryDemand& d) {
    const HostMemoryLedger probe = plan_host_memory(snapshot(0, 0), d);
    return d.reserve + probe.planned + probe.full_need;
}

void test_full_mode_boundary() {
    const HostMemoryDemand d = flash_next();
    const std::uint64_t need = need_for_full(d);
    const HostMemoryLedger at = plan_host_memory(snapshot(need, 200 * kGiB), d);
    require(at.placement == ExpertPlacement::Full && at.expert_ram == at.full_need,
            "exactly enough RAM gives full mode with every expert");
    const HostMemoryLedger below = plan_host_memory(snapshot(need - 1, 200 * kGiB), d);
    require(below.placement == ExpertPlacement::Tier && below.expert_ram == at.full_need - 1 && !below.commit_limited,
            "one byte less leaves the experts one byte short of full mode");
    // The margin and the lock overhead are part of the need.
    require(at.full_need > d.expert_banks + d.full_margin, "the banks' lock overhead is counted");
    require(at.full_need - d.full_margin - d.expert_banks ==
                (d.expert_banks * 25 + 9'999) / 10'000,
            "lock overhead is 0.25 % of the banks, rounded up");
    // Today's machine: 95.8 GiB with ~78 GiB available holds every expert at the 2 GiB default,
    // but not at the old 8 GiB reserve plus the margin.
    require(plan_host_memory(snapshot(78 * kGiB, 120 * kGiB), d).placement == ExpertPlacement::Full,
            "78 GiB available runs in full mode");
    HostMemoryDemand old = d;
    old.reserve          = 12 * kGiB;
    require(plan_host_memory(snapshot(78 * kGiB, 120 * kGiB), old).placement == ExpertPlacement::Tier,
            "a 12 GiB reserve does not fit beside every expert");
}

void test_reserve_applied_once() {
    HostMemoryDemand d = flash_next();
    const std::uint64_t available = 50 * kGiB;
    const HostMemoryLedger a      = plan_host_memory(snapshot(available, 200 * kGiB), d);
    d.reserve += 3 * kGiB;
    const HostMemoryLedger b = plan_host_memory(snapshot(available, 200 * kGiB), d);
    require(a.expert_ram - b.expert_ram == 3 * kGiB, "raising the reserve by 3 GiB takes 3 GiB from the experts");
    require(a.expert_ram == available - flash_next().reserve - a.planned, "the experts take exactly what is left");
}

void test_planned_terms() {
    HostMemoryDemand d = flash_next();
    const HostMemoryLedger base = plan_host_memory(snapshot(50 * kGiB, 200 * kGiB), d);
    d.later_pinned += kGiB;
    const HostMemoryLedger more_pins = plan_host_memory(snapshot(50 * kGiB, 200 * kGiB), d);
    require(base.expert_ram - more_pins.expert_ram == kGiB + (kGiB * 25 + 9'999) / 10'000,
            "a later pin costs its bytes plus its lock overhead");
    d = flash_next();
    d.prefix_cache += kGiB;
    const HostMemoryLedger prefix_tier = plan_host_memory(snapshot(50 * kGiB, 200 * kGiB), d);
    require(prefix_tier.expert_ram == more_pins.expert_ram, "the prefix cache's Host tier is a pin like any other");
    d                   = flash_next();
    d.pageable += kGiB;
    const HostMemoryLedger more_cache = plan_host_memory(snapshot(50 * kGiB, 200 * kGiB), d);
    require(base.expert_ram - more_cache.expert_ram == kGiB, "a pageable cache costs its bytes, no lock overhead");
}

void test_commit_limit() {
    const HostMemoryDemand d = flash_next();
    const std::uint64_t need = need_for_full(d);
    // Plenty of physical memory, a small page file.
    const HostMemoryLedger small_commit = plan_host_memory(snapshot(need + 10 * kGiB, need - 5 * kGiB), d);
    require(small_commit.placement == ExpertPlacement::Tier && small_commit.commit_limited &&
                small_commit.expert_ram + 5 * kGiB == small_commit.full_need,
            "the commit limit bounds the experts and is reported");
    const HostMemoryLedger enough = plan_host_memory(snapshot(need + 10 * kGiB, need + kGiB), d);
    require(enough.placement == ExpertPlacement::Full && !enough.commit_limited, "enough commit leaves full mode");
}

void test_starved_and_describe() {
    const HostMemoryDemand d     = flash_next();
    const HostMemoryLedger empty = plan_host_memory(snapshot(kGiB, kGiB), d);
    require(empty.expert_ram == 0 && empty.placement == ExpertPlacement::Tier, "no room leaves no expert RAM");
    const std::string line = plan_host_memory(snapshot(78 * kGiB, 120 * kGiB), d).describe();
    require(line.find("RAM ledger: available 78.00 GiB") == 0 && line.find("reserve 2.00") != std::string::npos &&
                line.find("full mode") != std::string::npos,
            "the ledger line names the inputs and the outcome: " + line);
    require(empty.describe().find("SSD tier") != std::string::npos, "a short ledger names the SSD tier");
}

// --expert-ram-mib: a cap below what the ledger leaves selects the SSD tier with exactly the cap; a
// cap at or above the full need changes nothing; a cap the ledger cannot give is flagged.
void test_expert_cap() {
    HostMemoryDemand d       = flash_next();
    const std::uint64_t need = need_for_full(d);
    d.expert_cap             = 32 * kGiB;
    const HostMemoryLedger capped = plan_host_memory(snapshot(need + kGiB, 200 * kGiB), d);
    require(capped.placement == ExpertPlacement::Tier && capped.expert_ram == 32 * kGiB && capped.capped &&
                !capped.cap_too_large && capped.describe().find("capped by --expert-ram-mib") != std::string::npos,
            "a 32 GiB cap on a full-mode machine gives the SSD tier with 32 GiB");
    d.expert_cap = 100 * kGiB;
    const HostMemoryLedger above = plan_host_memory(snapshot(need + kGiB, 200 * kGiB), d);
    require(above.placement == ExpertPlacement::Full && !above.capped && !above.cap_too_large,
            "a cap above the full need leaves full mode");
    d.expert_cap = 40 * kGiB;
    const HostMemoryLedger short_room = plan_host_memory(snapshot(30 * kGiB, 200 * kGiB), d);
    require(short_room.cap_too_large && short_room.placement == ExpertPlacement::Tier,
            "a cap larger than the ledger leaves is flagged");
}

// ---------------------------------------------------------------- RT7

constexpr std::uint64_t kRecord = 2'764'800; // one nvfp4_expert_rg16_v1 record of this model

VramSnapshot card(std::uint64_t free, DisplayState display) {
    VramSnapshot s;
    s.device_free  = free;
    s.device_total = 32'607 * kMiB;
    s.display      = display;
    return s;
}

VramDemand demand(std::uint64_t fixed, std::uint32_t graphs, std::uint64_t headroom = 1024 * kMiB) {
    VramDemand d;
    d.graphs      = graphs;
    d.fixed       = fixed;
    d.frame_bytes = kRecord;
    d.max_frames  = 48 * 512 - 1;
    d.headroom    = headroom;
    return d;
}

void test_graph_bound() {
    using infernix::models::qwen4::graph_bound;
    require(graph_bound(1, 1, 0) == 1, "plain C = 1: one decode graph");
    require(graph_bound(1, 8, 3) == 1 + 8 + 8 + 3, "C = 1, W = 8 with MTP 3");
    require(graph_bound(2, 16, 0) == 2 + 32, "n-gram only: decode and verification graphs");
    require(graph_bound(8, 16, 7) == 320, "C = 8 with MTP 7 and n-gram 15");
    require(graph_bound(8, 16, 7, true) == 320 + 56, "sampled drafts: a second draft graph per batch size and step");
    require(graph_bound(2, 8, 0, false, 7) == 2 + 16 + 2 + 16,
            "DFlash2: a proposal graph per batch size and a catch-up graph per batch size and width");
}

void test_internal_reserve() {
    require(internal_reserve(1, kGraphExecutableBytes, false) == 256 * kMiB, "few graphs: the 256 MiB floor");
    require(internal_reserve(40, kGraphExecutableBytes, false) == 128 * kMiB + 160 * kMiB,
            "a fixed pool reserves for every graph");
    require(internal_reserve(320, kGraphExecutableBytes, true) == 256 * kMiB,
            "an elastic pool counts at most 32 graphs");
}

void test_sizing() {
    // Frames take free - fixed - explicit headroom - reserve, independent of display state.
    const std::uint64_t free  = 28 * kGiB;
    const std::uint64_t fixed = 3 * kGiB;
    const VramSizing low_headroom =
        size_expert_frames(card(free, DisplayState::Headless), demand(fixed, 20, 256 * kMiB));
    const std::int64_t expect = static_cast<std::int64_t>(free - fixed - 256 * kMiB - 256 * kMiB);
    require(low_headroom.frame_bytes == expect &&
                low_headroom.frames == static_cast<std::uint32_t>(expect / kRecord),
            "explicit 256 MiB headroom sizing");
    const VramSizing default_headroom =
        size_expert_frames(card(free, DisplayState::Attached), demand(fixed, 20));
    require(default_headroom.frame_bytes == expect - static_cast<std::int64_t>(768 * kMiB),
            "default 1024 MiB headroom takes 768 MiB more than 256 MiB");
    const VramSizing headless_default =
        size_expert_frames(card(free, DisplayState::Headless), demand(fixed, 20));
    require(headless_default.frame_bytes == default_headroom.frame_bytes,
            "explicit headroom does not vary with display state");

    // The fixed allocations do not fit: negative bytes, no frames, and the line says so.
    const VramSizing over = size_expert_frames(card(2 * kGiB, DisplayState::Headless), demand(fixed, 20));
    require(over.frame_bytes < 0 && over.frames == 0, "an overflow leaves no frames");
    require(over.describe().find("the fixed allocations do not fit") != std::string::npos,
            "an overflow is named: " + over.describe());

    // Every expert fits: the frames stop at max_frames.
    VramDemand all = demand(0, 1);
    all.max_frames = 100;
    require(size_expert_frames(card(free, DisplayState::Headless), all).frames == 100, "frames clamp to max_frames");

    VramDemand set   = demand(fixed, 20, 0);
    const auto line  = size_expert_frames(card(free, DisplayState::Attached), set).describe();
    require(line.find("headroom 0") != std::string::npos && line.find("display attached") != std::string::npos,
            "the sizing line names the headroom and the display: " + line);

    // The test seam replaces the sources opened afterwards.
    infernix::testing::set_vram_budget_source([] { return card(5 * kGiB, DisplayState::Headless); });
    const VramSnapshot faked = open_vram_budget_source(0)->query();
    infernix::testing::set_vram_budget_source({});
    require(faked.device_free == 5 * kGiB && faked.display == DisplayState::Headless, "the seam's source answers");
}

// ---------------------------------------------------------------- RT9

constexpr std::uint64_t kChunk = 64 * kMiB;

std::uint32_t frames_in(std::uint64_t bytes) { return static_cast<std::uint32_t>(bytes / kRecord); }

void test_frame_target() {
    VramDemand d;
    d.graphs      = 20;
    d.frame_bytes = kRecord;
    d.max_frames  = 48 * 512 - 1;
    d.headroom    = 256 * kMiB;
    const std::uint64_t total  = 31'419 * kMiB;
    const std::uint64_t other  = 6 * kGiB; // dense weights, KV, workspace, staging, context
    // Sizing left headroom (256) + reserve (256) free, on the chunk grid.
    const std::uint64_t pool   = (total - other - 512 * kMiB) / kChunk * kChunk;
    const std::uint64_t free0  = total - other - pool;
    const std::uint32_t frames = frames_in(pool);

    // The sized pool is its own target: no spare allowance for KV growth, nothing missing.
    require(frame_target(d, kChunk, card(free0, DisplayState::Headless), pool) == frames,
            "the sized pool is its own target");

    // Another program takes 2 GiB (leaving less free VRAM): target falls below pool.
    const std::uint32_t squeezed_target = frame_target(
        d, kChunk, card(free0 > 2 * kGiB ? free0 - 2 * kGiB : 0, DisplayState::Headless), pool);
    require(squeezed_target < frames, "external pressure lowers the target");

    // Higher explicit headroom lowers the target.
    VramDemand more_headroom = d;
    more_headroom.headroom   = 512 * kMiB;
    const std::uint32_t with_headroom =
        frame_target(more_headroom, kChunk, card(free0, DisplayState::Attached), pool);
    require(with_headroom < frames, "higher explicit headroom lowers the target");

    // Extra free VRAM adds spare allowance above the current pool.
    const std::uint32_t roomy =
        frame_target(d, kChunk, card(free0 + 2 * kGiB, DisplayState::Headless), pool);
    require(roomy > frames, "extra free VRAM raises the target");

    // The frame clamp caps the target however much memory is free.
    VramDemand capped = d;
    capped.max_frames = 100;
    require(frame_target(capped, kChunk, card(free0 + 2 * kGiB, DisplayState::Headless), pool) == 100,
            "the frame clamp caps the target");
}

} // namespace

int main() {
    try {
        test_full_mode_boundary();
        test_reserve_applied_once();
        test_planned_terms();
        test_commit_limit();
        test_starved_and_describe();
        test_expert_cap();
        test_graph_bound();
        test_internal_reserve();
        test_sizing();
        test_frame_target();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("offload memory plan checks passed\n");
    return 0;
}
