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

#include "models/qwen4_exp/memory_plan.h" // graph_bound stays family-specific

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


// The RAM-lean default's cap (a card whose VRAM cache holds every expert): it selects the SSD tier
// like an explicit cap but the ledger lines name the default, not --expert-ram-mib.
void test_lean_auto_cap() {
    HostMemoryDemand d       = flash_next();
    const std::uint64_t need = need_for_full(d);
    d.expert_cap             = 22 * kGiB;
    d.lean_auto_cap          = true;
    const HostMemoryLedger lean = plan_host_memory(snapshot(need + kGiB, 200 * kGiB), d);
    require(lean.placement == ExpertPlacement::Tier && lean.expert_ram == 22 * kGiB && lean.capped &&
                lean.auto_capped && !lean.cap_too_large,
            "the lean default's cap gives the SSD tier with the hot set");
    require(lean.describe().find("capped by the RAM-lean default") != std::string::npos &&
                lean.describe().find("--expert-ram-mib") == std::string::npos,
            "the ledger line names the RAM-lean default: " + lean.describe());
    require(lean.summary().find("(the RAM-lean default)") != std::string::npos,
            "the summary names the RAM-lean default: " + lean.summary());
    // A RAM-starved machine (a game running): the cap the ledger cannot give is still flagged.
    d.expert_cap    = 40 * kGiB;
    d.lean_auto_cap = true;
    const HostMemoryLedger tight = plan_host_memory(snapshot(30 * kGiB, 200 * kGiB), d);
    require(tight.cap_too_large, "a lean cap beyond the room is flagged like an explicit one");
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

VramDemand demand(std::uint64_t fixed, std::uint32_t graphs) {
    VramDemand d;
    d.graphs      = graphs;
    d.fixed       = fixed;
    d.frame_bytes = kRecord;
    d.max_frames  = 48 * 512 - 1;
    return d;
}

void test_graph_bound() {
    using infernix::models::qwen4_exp::graph_bound;
    require(graph_bound(1, 1, 0) == 1, "plain C = 1: one decode graph");
    require(graph_bound(1, 8, 3) == 1 + 8 + 8 + 3, "C = 1, W = 8 with MTP 3");
    require(graph_bound(2, 16, 0) == 2 + 32, "n-gram only: decode and verification graphs");
    require(graph_bound(8, 16, 7) == 320, "C = 8 with MTP 7 and n-gram 15");
    require(graph_bound(8, 16, 7, true) == 320 + 56, "sampled drafts: a second draft graph per batch size and step");
    require(graph_bound(2, 8, 0, false, 7) == 2 + 16 + 2 + 16,
            "DFlash2: a proposal graph per batch size and a catch-up graph per batch size and width");
}

void test_display_headroom() {
    require(display_headroom(DisplayState::Headless, false, std::nullopt) == 256 * kMiB, "headless: 256 MiB");
    require(display_headroom(DisplayState::Attached, false, std::nullopt) == 1024 * kMiB,
            "a display with a fixed pool: 1 GiB");
    require(display_headroom(DisplayState::Attached, true, std::nullopt) == 512 * kMiB,
            "a display with an elastic pool: 512 MiB");
    require(display_headroom(DisplayState::Unknown, false, std::nullopt) == 1024 * kMiB,
            "an unknown display counts as attached");
    require(display_headroom(DisplayState::Attached, false, 0) == 0 &&
                display_headroom(DisplayState::Headless, false, 3 * kGiB) == 3 * kGiB,
            "a requested headroom wins in every state");
}

void test_internal_reserve() {
    require(internal_reserve(1, kGraphExecutableBytes, false) == 256 * kMiB, "few graphs: the 256 MiB floor");
    require(internal_reserve(40, kGraphExecutableBytes, false) == 128 * kMiB + 160 * kMiB,
            "a fixed pool reserves for every graph");
    require(internal_reserve(320, kGraphExecutableBytes, true) == 256 * kMiB,
            "an elastic pool counts at most 32 graphs");
}

void test_sizing() {
    // Headless: frames take free - fixed - headroom - reserve.
    const std::uint64_t free  = 28 * kGiB;
    const std::uint64_t fixed = 3 * kGiB;
    const VramSizing headless = size_expert_frames(card(free, DisplayState::Headless), demand(fixed, 20));
    const std::int64_t expect = static_cast<std::int64_t>(free - fixed - 256 * kMiB - 256 * kMiB);
    require(headless.frame_bytes == expect && headless.frames == static_cast<std::uint32_t>(expect / kRecord),
            "headless sizing");
    const VramSizing attached = size_expert_frames(card(free, DisplayState::Attached), demand(fixed, 20));
    require(attached.frame_bytes == expect - static_cast<std::int64_t>(768 * kMiB),
            "a display takes 768 MiB more with a fixed pool");

    // The fixed allocations do not fit: negative bytes, no frames, and the line says so.
    const VramSizing over = size_expert_frames(card(2 * kGiB, DisplayState::Headless), demand(fixed, 20));
    require(over.frame_bytes < 0 && over.frames == 0, "an overflow leaves no frames");
    require(over.describe().find("the fixed allocations do not fit") != std::string::npos,
            "an overflow is named: " + over.describe());

    // Every expert fits: the frames stop at max_frames.
    VramDemand all = demand(0, 1);
    all.max_frames = 100;
    require(size_expert_frames(card(free, DisplayState::Headless), all).frames == 100, "frames clamp to max_frames");

    VramDemand set   = demand(fixed, 20);
    set.headroom     = 0;
    const auto line  = size_expert_frames(card(free, DisplayState::Attached), set).describe();
    require(line.find("headroom 0 (set)") != std::string::npos && line.find("display attached") != std::string::npos,
            "the sizing line names the headroom's source and the display: " + line);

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

    // A display appears: elastic headroom rises from 256 to 512 MiB, lowering the target.
    const std::uint32_t with_display =
        frame_target(d, kChunk, card(free0, DisplayState::Attached), pool);
    require(with_display < frames, "a display's headroom lowers the target");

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

void test_clamp_auto_prefix_host_bytes() {
    HostMemoryDemand d            = flash_next();
    const std::uint64_t need      = need_for_full(d);
    const std::uint64_t desired   = 12 * kGiB;
    const std::uint64_t min_bytes = 160 * kMiB;

    // Plenty of spare RAM (half of 30 GiB > 12 GiB): keeps desired untouched.
    const auto plenty =
        clamp_auto_prefix_host_bytes(snapshot(need + 30 * kGiB, 200 * kGiB), d, desired, min_bytes);
    require(plenty == desired, "abundant RAM preserves auto prefix Host capacity");

    // Moderate spare RAM (half of 10 GiB ~ 5 GiB): clamps below desired on 64 MiB step.
    const auto tight =
        clamp_auto_prefix_host_bytes(snapshot(need + 10 * kGiB, 200 * kGiB), d, desired, min_bytes);
    require(tight >= min_bytes && tight < desired && (tight % (64 * kMiB)) == 0,
            "tight RAM clamps auto prefix Host capacity to half of spare RAM on 64 MiB boundary");

    // Starved RAM (spare/2 < min_bytes): fails fast instead of stealing RAM from experts.
    bool threw = false;
    try {
        (void)clamp_auto_prefix_host_bytes(snapshot(need - 4 * kGiB, 200 * kGiB), d, desired, min_bytes);
    } catch (const std::runtime_error&) { threw = true; }
    require(threw, "starved RAM fails fast when half of spare RAM cannot hold one snapshot");

    // Unplaced --experts auto override: subtracting only non-VRAM experts keeps spare RAM
    // intact when full expert_banks exceeds available RAM.
    const std::uint64_t non_vram = d.expert_banks / 2;
    const auto unplaced_avail    = need - non_vram + 30 * kGiB;
    require(clamp_auto_prefix_host_bytes(snapshot(unplaced_avail, 200 * kGiB), d, desired, min_bytes,
                                         non_vram) == desired,
            "unplaced expert_ram_target counts only non-VRAM experts");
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
        test_lean_auto_cap();
        test_graph_bound();
        test_display_headroom();
        test_internal_reserve();
        test_sizing();
        test_frame_target();
        test_clamp_auto_prefix_host_bytes();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("offload memory plan checks passed\n");
    return 0;
}
