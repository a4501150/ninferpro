// /v1/decide for Qwen4Exp: constrained generation (TokenConstraint), grammar masks and prompt
// readouts composed over models/common/constraint_table.h.

#include "models/qwen4_exp/program/program_impl.h"

#include <iterator>
#include <utility>
#include <vector>

namespace infernix::models::qwen4_exp::detail {

std::shared_ptr<const ConstraintPlan> ProgramImpl::compile_constraint(const TokenConstraint& constraint) {
    if (constraint.empty()) { return nullptr; }
    return std::make_shared<ConstraintPlan>(
        common::compile_constraint_plan(constraint, token_domain_, next_constraint_serial_++));
}

bool ProgramImpl::stage_constraints(std::span<const std::uint32_t> lanes, std::int32_t width) {
    std::vector<common::ConstraintRowRef> rows;
    rows.reserve(lanes.size());
    for (const std::uint32_t index : lanes) {
        const Lane& lane = lanes_[index];
        rows.push_back(common::ConstraintRowRef{
            .lane       = index,
            .first_step = lane.constraint ? static_cast<std::uint32_t>(lane.history.size() - lane.prompt_tokens) : 0U,
            .plan       = lane.constraint.get(),
        });
    }
    const auto views = common::constraint_packed_views(
        constraint_.p, static_cast<std::int32_t>(options_.max_concurrency), max_width_);
    return constraint_table_.stage_round(views, rows, static_cast<std::uint32_t>(width), device_.stream);
}

void ProgramImpl::constrain(Tensor& logits, Tensor* argmax) {
    const auto views = common::constraint_packed_views(
        constraint_.p, static_cast<std::int32_t>(options_.max_concurrency), max_width_);
    constraint_table_.constrain_logits(views, logits, argmax, token_domain_, device_.stream);
}

void ProgramImpl::take_constraint_draws(Lane& lane, std::size_t first_column,
                                        std::span<const std::int32_t> tokens) {
    if (!lane.constraint) { return; }
    auto views        = common::constraint_packed_views(
        constraint_.p, static_cast<std::int32_t>(options_.max_concurrency), max_width_);
    views.max_columns = static_cast<std::size_t>(constraint_table_.staged_columns());
    const auto first  = static_cast<std::uint32_t>(lane.history.size() - lane.prompt_tokens);
    lane.constraint_round =
        common::ConstraintTable::read_draws(views, *lane.constraint, first, first_column, tokens);
}

void ProgramImpl::commit_constraint_draws(Lane& lane, std::size_t accepted) {
    if (lane.constraint_round.empty()) { return; }
    if (accepted > lane.constraint_round.size()) {
        throw std::logic_error("Qwen4Exp: a constrained row commits more tokens than it drew");
    }
    lane.constraint_trace.insert(lane.constraint_trace.end(),
                                 std::make_move_iterator(lane.constraint_round.begin()),
                                 std::make_move_iterator(lane.constraint_round.begin() +
                                                         static_cast<std::ptrdiff_t>(accepted)));
    lane.constraint_round.clear();
}

PromptReadout ProgramImpl::read_prompt_frontier(const Lane& lane) {
    return common::read_prompt_readout(read_logits(1), lane.readout, token_domain_, *work_, device_);
}

ops::SamplingMask ProgramImpl::grammar_mask(std::size_t row, std::span<const TokenId> drafts) {
    return common::stage_grammar_mask(grammar_, row, drafts, token_domain_, max_width_,
                                      static_cast<std::uint32_t*>(grammar_host_.data()),
                                      static_cast<std::uint32_t*>(grammar_masks_.p),
                                      grammar_dead_[row], device_.stream);
}

void ProgramImpl::mark_row_failures(PendingBatch& pending, std::span<const std::int32_t> counts) noexcept {
    const auto rows = ContractAccess::rows(pending);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto count = counts.empty() ? 1 : counts[row];
        ContractAccess::set_row_failure(
            pending, row,
            common::classify_row_failure(*nonfinite_flag(ContractAccess::lane(rows[row])),
                                         grammar_dead_[row], count));
    }
}

} // namespace infernix::models::qwen4_exp::detail
