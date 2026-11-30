// Host-side unit tests for models/common/constraint_table.h: TokenConstraint compilation,
// deduplication, validation bounds, and packed device buffer layout calculations.

#include "models/common/constraint_table.h"

#include <cstdio>
#include <stdexcept>
#include <string>

using infernix::kMaximumConstraintChoices;
using infernix::kMaximumConstraintSets;
using infernix::TokenConstraint;
using infernix::models::common::compile_constraint_plan;
using infernix::models::common::constraint_packed_bytes;
using infernix::models::common::constraint_packed_views;
using infernix::models::common::ConstraintPlan;
using infernix::models::common::grammar_mask_bytes;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

template <class Fn>
void require_throws(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) { threw = true; }
    require(threw, what);
}

} // namespace

int main() {
    try {
        // Empty constraint compiles to an empty plan.
        const ConstraintPlan empty = compile_constraint_plan(TokenConstraint{}, 1000, 1);
        require(empty.empty() && empty.serial == 0, "empty constraint produces empty plan");

        // Forced singletons encode as -2 - id; multi-token sets deduplicate.
        TokenConstraint c;
        c.steps   = {{42}, {10, 20, 30}, {10, 20, 30}, {5, 6}, {7}};
        c.observe = {{1, 2}, {}, {3}};
        const ConstraintPlan plan = compile_constraint_plan(c, 1000, 99);
        require(!plan.empty() && plan.serial == 99, "plan serial preserved");
        require(plan.sets.size() == 2, "identical sets deduplicate");
        require(plan.steps.size() == 5, "all steps compiled");
        require(plan.steps[0] == -44, "first singleton encodes as -2 - 42");
        require(plan.steps[1] == 0 && plan.steps[2] == 0, "duplicate set shares index 0");
        require(plan.steps[3] == 1, "second distinct set gets index 1");
        require(plan.steps[4] == -9, "second singleton encodes as -2 - 7");
        require(plan.observe == c.observe, "observe lists copied");

        // Validation errors.
        TokenConstraint bad_empty;
        bad_empty.steps = {{}};
        require_throws([&] { (void)compile_constraint_plan(bad_empty, 1000, 1); },
                       "empty step rejected");

        TokenConstraint bad_domain;
        bad_domain.steps = {{1000}};
        require_throws([&] { (void)compile_constraint_plan(bad_domain, 1000, 1); },
                       "out-of-domain token rejected");

        TokenConstraint bad_many_choices;
        bad_many_choices.steps.emplace_back(kMaximumConstraintChoices + 1, 1);
        require_throws([&] { (void)compile_constraint_plan(bad_many_choices, 1000, 1); },
                       "step exceeding kMaximumConstraintChoices rejected");

        TokenConstraint bad_many_sets;
        for (std::size_t i = 0; i <= kMaximumConstraintSets; ++i) {
            bad_many_sets.steps.push_back({static_cast<infernix::TokenId>(i),
                                           static_cast<infernix::TokenId>(i + 100)});
        }
        require_throws([&] { (void)compile_constraint_plan(bad_many_sets, 1000, 1); },
                       "too many distinct sets rejected");

        TokenConstraint bad_observe;
        bad_observe.steps   = {{1}};
        bad_observe.observe = {{1000}};
        require_throws([&] { (void)compile_constraint_plan(bad_observe, 1000, 1); },
                       "out-of-domain observe token rejected");

        // Packed layout covers exact byte count with non-overlapping contiguous sub-views.
        const std::size_t bytes = constraint_packed_bytes(6, 8);
        std::vector<std::byte> backing(bytes);
        const auto views = constraint_packed_views(backing.data(), 6, 8);
        require(views.lanes == 6 && views.max_columns == 48, "packed view geometry");
        const auto* end = reinterpret_cast<const std::byte*>(
            views.observed + views.max_columns * infernix::ops::kTokenObserveRecord);
        require(static_cast<std::size_t>(end - backing.data()) == bytes,
                "packed view end matches constraint_packed_bytes");

        // Grammar mask byte count rounds words up to 32-token blocks.
        require(grammar_mask_bytes(32, 2, 4) == 4ULL * 1 * 2 * 4, "exact word multiple");
        require(grammar_mask_bytes(33, 2, 4) == 4ULL * 2 * 2 * 4, "rounds up partial word");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("common constraint plan checks passed\n");
    return 0;
}
