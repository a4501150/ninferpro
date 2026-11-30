// Constrained generation (TokenConstraint): thin wrapper over models/common/constraint_table.h
// binding qwen3_5's CUDA-graph constraint tensors.
#include "models/qwen3_5/program/program_impl.h"

#include <stdexcept>

namespace infernix::models::qwen3_5::detail {

common::ConstraintDeviceViews ProgramImpl::constraint_device_views() const noexcept {
    if (!io.constraint) { return {}; }
    return common::ConstraintDeviceViews{
        .choices     = static_cast<std::int32_t*>(io.constraint->choices.data),
        .counts      = static_cast<std::int32_t*>(io.constraint->counts.data),
        .descriptors = static_cast<std::int32_t*>(io.constraint->descriptors.data),
        .records     = static_cast<float*>(io.constraint->records.data),
        .observe     = static_cast<std::int32_t*>(io.constraint->observe.data),
        .observed    = static_cast<float*>(io.constraint->observed.data),
        .lanes       = max_concurrency,
        .max_columns = static_cast<std::size_t>(kTokenConstraintColumns),
    };
}

void ProgramImpl::stage_constraint_columns(std::span<const ConstraintRow> rows,
                                           std::uint32_t width) {
    if (!io.constraint) { return; }
    (void)constraint_table_.stage_round(constraint_device_views(), rows, width, device.stream,
                                        /*clear_tail=*/true);
}

std::vector<ConstrainedDraw>
ProgramImpl::read_constraint_draws(const RequestConstraintPlan& plan, std::uint32_t first_step,
                                   std::size_t first_column, std::span<const TokenId> tokens) {
    if (!io.constraint) { throw std::logic_error("constraint records are outside the round"); }
    return common::ConstraintTable::read_draws(constraint_device_views(), plan, first_step,
                                               first_column, tokens);
}

const RequestConstraintPlan* ProgramImpl::constraint_plan(std::uint32_t lane) const noexcept {
    const RequestControl& request = requests[lane];
    return request.base && !request.base->constraint.empty() ? &request.base->constraint : nullptr;
}

std::uint32_t ProgramImpl::constraint_first_step(std::uint32_t lane) const {
    const SequenceState& sequence = sequences[lane];
    const std::uint32_t prompt    = requests[lane].base->summary.prompt_tokens;
    if (sequence.ledger.size() < prompt) {
        throw std::logic_error("constrained sequence ledger is shorter than its prompt");
    }
    return static_cast<std::uint32_t>(sequence.ledger.size() - prompt);
}

} // namespace infernix::models::qwen3_5::detail
