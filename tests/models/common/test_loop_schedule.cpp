// Unit tests for centralized native looped-core execution schedule (src/models/common/loop/schedule.{h,cpp}).

#include "models/common/loop/schedule.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace infernix::models::common::loop;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <typename Fn>
bool throws_invalid(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

void test_native_looped_schedule() {
    // 24 physical layers, 6-layer blocks (5 sliding=0, 1 full=1), core=[6, 18), 3 passes -> 48 virtual layers.
    std::vector<std::uint8_t> kinds(24, 0U);
    for (std::uint32_t i = 5; i < 24; i += 6) { kinds[i] = 1U; }

    // Unlooped identity (num_passes = 1).
    const LoopSchedule s1 = build_loop_schedule(24, kinds, {6, 18, 1});
    check(!s1.looped(), "T=1 must not be looped");
    check(s1.physical_layers == 24U && s1.virtual_layers() == 24U, "T=1 layer counts");
    check(s1.state_count(0) == 20U && s1.state_count(1) == 4U, "T=1 per-kind state counts");
    for (std::uint32_t i = 0; i < 24; ++i) {
        const auto& st = s1.steps[i];
        check(st.virtual_layer == i && st.physical_layer == i && st.pass == 0U && !st.in_core() &&
                  !st.saves_pre_loop_state && !st.starts_extra_pass && !st.ends_core_pass &&
                  !st.is_final_core_pass && st.is_final_pass_for_layer,
              "T=1 identity step fields");
    }

    // Native 3-pass looped schedule: 6 prelude + 3 * 12 core + 6 coda = 48 virtual layers.
    const LoopSchedule s3 = build_loop_schedule(24, kinds, {6, 18, 3});
    check(s3.looped(), "T=3 must be looped");
    check(s3.virtual_layers() == 48U, "T=3 virtual layers");
    check(s3.state_count(0) == 40U && s3.state_count(1) == 8U, "T=3 per-kind state counts");

    // Prelude boundary (v=5, phys=5).
    check(s3.steps[5].physical_layer == 5U && !s3.steps[5].in_core() &&
              s3.steps[5].saves_pre_loop_state && s3.steps[5].is_final_pass_for_layer,
          "v5 ends prelude and saves pre-loop state");

    // Core pass 0 (v=6..17, phys=6..17).
    check(s3.steps[6].physical_layer == 6U && s3.steps[6].pass == 0U && s3.steps[6].core_step == 0 &&
              s3.steps[6].in_core() && !s3.steps[6].starts_extra_pass && !s3.steps[6].is_final_core_pass,
          "v6 starts core pass 0");
    check(s3.steps[17].physical_layer == 17U && s3.steps[17].pass == 0U && s3.steps[17].core_step == 11 &&
              s3.steps[17].ends_core_pass && !s3.steps[17].is_final_core_pass,
          "v17 ends core pass 0");

    // Core pass 1 (v=18..29, phys=6..17).
    check(s3.steps[18].physical_layer == 6U && s3.steps[18].pass == 1U && s3.steps[18].core_step == 0 &&
              s3.steps[18].starts_extra_pass && !s3.steps[18].is_final_core_pass,
          "v18 starts core pass 1");
    check(s3.steps[29].physical_layer == 17U && s3.steps[29].pass == 1U && s3.steps[29].ends_core_pass &&
              !s3.steps[29].is_final_core_pass,
          "v29 ends core pass 1");

    // Core pass 2 / final core pass (v=30..41, phys=6..17).
    check(s3.steps[30].physical_layer == 6U && s3.steps[30].pass == 2U && s3.steps[30].core_step == 0 &&
              s3.steps[30].starts_extra_pass && s3.steps[30].is_final_core_pass &&
              s3.steps[30].is_final_pass_for_layer,
          "v30 starts final core pass");
    check(s3.steps[41].physical_layer == 17U && s3.steps[41].pass == 2U && s3.steps[41].ends_core_pass &&
              s3.steps[41].is_final_core_pass && s3.steps[41].is_final_pass_for_layer,
          "v41 ends final core pass");

    // Coda (v=42..47, phys=18..23).
    check(s3.steps[42].physical_layer == 18U && s3.steps[42].pass == 0U && !s3.steps[42].in_core() &&
              s3.steps[42].is_final_pass_for_layer,
          "v42 begins coda");

    // Sequential per-kind state slots and kind table match execution order.
    std::uint32_t next_sliding = 0;
    std::uint32_t next_full    = 0;
    for (std::uint32_t v = 0; v < s3.virtual_layers(); ++v) {
        const auto& st = s3.steps[v];
        check(st.virtual_layer == v, "virtual_layer sequential");
        check(st.kind == s3.state_layer_kinds[v], "state_layer_kinds matches step.kind");
        if (st.kind == 0U) {
            check(st.state_slot == next_sliding++, "sliding state_slot sequential");
        } else {
            check(st.state_slot == next_full++, "full state_slot sequential");
        }
    }
}

void test_edge_cases_and_validation() {
    // Full-model loop starting at layer 0 (no prelude).
    const std::vector<std::uint8_t> kinds{0U, 1U, 0U, 1U};
    const LoopSchedule s = build_loop_schedule(4, kinds, {0, 4, 2});
    check(s.virtual_layers() == 8U, "core_start=0 virtual layers");
    check(!s.steps[0].saves_pre_loop_state && s.steps[0].in_core() && s.steps[0].core_step == 0,
          "core_start=0 pass 0 entry");
    check(s.steps[3].ends_core_pass && !s.steps[3].is_final_core_pass, "core_start=0 pass 0 exit");
    check(s.steps[4].starts_extra_pass && s.steps[4].pass == 1U && s.steps[4].is_final_core_pass,
          "core_start=0 pass 1 entry");

    // Invalid inputs rejected.
    check(throws_invalid([&] { (void)build_loop_schedule(4, kinds, {0, 4, 0}); }),
          "num_passes=0 must throw");
    check(throws_invalid([&] { (void)build_loop_schedule(4, kinds, {2, 2, 2}); }),
          "empty core range must throw");
    check(throws_invalid([&] { (void)build_loop_schedule(4, kinds, {2, 5, 2}); }),
          "core_end > num_layers must throw");
    check(throws_invalid([&] { (void)build_loop_schedule(3, kinds, {0, 2, 2}); }),
          "layer_kind_tags mismatch must throw");
}

} // namespace

int main() {
    test_native_looped_schedule();
    test_edge_cases_and_validation();
    std::printf("%s loop_schedule (failures=%d)\n", g_failures == 0 ? "OK" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
