#include "models/common/constraint_table.h"

#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::common {
namespace {

constexpr std::size_t kSets     = kMaximumConstraintSets;
constexpr std::size_t kChoices  = ops::kTokenConstraintChoices;
constexpr std::size_t kRecord   = ops::kTokenConstraintRecord;
constexpr std::size_t kObserve  = ops::kTokenObserveTokens;
constexpr std::size_t kObserved = ops::kTokenObserveRecord;

} // namespace

ConstraintPlan compile_constraint_plan(const TokenConstraint& constraint, std::int32_t token_domain,
                                       std::uint64_t serial) {
    ConstraintPlan plan;
    if (constraint.empty()) { return plan; }
    for (const std::vector<TokenId>& step : constraint.steps) {
        if (step.empty() || step.size() > kMaximumConstraintChoices) {
            throw std::invalid_argument("constraint step has an invalid token count");
        }
        for (const TokenId id : step) {
            if (id < 0 || id >= token_domain) {
                throw std::invalid_argument("constraint token is outside the public token domain");
            }
        }
        if (step.size() == 1) {
            plan.steps.push_back(-2 - step.front());
            continue;
        }
        auto set = std::find(plan.sets.begin(), plan.sets.end(), step);
        if (set == plan.sets.end()) {
            if (plan.sets.size() == kSets) {
                throw std::invalid_argument("constraint uses too many distinct token sets");
            }
            set = plan.sets.insert(plan.sets.end(), step);
        }
        plan.steps.push_back(static_cast<std::int32_t>(set - plan.sets.begin()));
    }
    for (const std::vector<TokenId>& observed : constraint.observe) {
        if (observed.size() > kObserve) {
            throw std::invalid_argument("constraint step observes too many tokens");
        }
        for (const TokenId id : observed) {
            if (id < 0 || id >= token_domain) {
                throw std::invalid_argument("observed token is outside the public token domain");
            }
        }
    }
    plan.observe = constraint.observe;
    plan.serial  = serial;
    return plan;
}

std::size_t constraint_packed_bytes(std::int32_t lanes, std::int32_t width) noexcept {
    const auto sets    = static_cast<std::size_t>(lanes) * kSets;
    const auto columns = static_cast<std::size_t>(lanes) * static_cast<std::size_t>(width);
    return 4ULL * (sets * kChoices + sets + columns * (1 + kRecord + kObserve + kObserved));
}

ConstraintDeviceViews constraint_packed_views(void* base, std::int32_t lanes,
                                              std::int32_t width) noexcept {
    const auto sets_total = static_cast<std::size_t>(lanes) * kSets;
    const auto columns    = static_cast<std::size_t>(lanes) * static_cast<std::size_t>(width);
    auto* const words     = static_cast<std::int32_t*>(base);
    ConstraintDeviceViews views;
    views.lanes       = static_cast<std::size_t>(lanes);
    views.max_columns = columns;
    if (words == nullptr) { return views; }
    views.choices     = words;
    views.counts      = words + sets_total * kChoices;
    views.descriptors = words + sets_total * (kChoices + 1);
    views.records     = reinterpret_cast<float*>(views.descriptors + columns);
    views.observe     = views.descriptors + columns * (1 + kRecord);
    views.observed    = reinterpret_cast<float*>(views.observe + columns * kObserve);
    return views;
}

void ConstraintTable::reset(std::size_t lanes, std::size_t max_columns) {
    lane_serials_.assign(lanes, 0);
    descriptors_host_.assign(max_columns, -1);
    observe_host_.assign(max_columns * kObserve, -1);
    device_columns_ = 0;
    staged_columns_ = 0;
}

void ConstraintTable::bind_lane_sets(const ConstraintDeviceViews& views, std::uint32_t lane,
                                     const ConstraintPlan* plan, cudaStream_t stream) {
    if (views.choices == nullptr || views.counts == nullptr || lane >= views.lanes ||
        lane >= lane_serials_.size()) {
        throw std::logic_error("constraint controls are unavailable for this lane");
    }
    const std::uint64_t serial = plan != nullptr ? plan->serial : 0U;
    if (lane_serials_[lane] == serial) { return; }
    std::vector<std::int32_t> choices(kSets * kChoices, 0);
    std::vector<std::int32_t> counts(kSets, 0);
    if (plan != nullptr) {
        for (std::size_t set = 0; set < plan->sets.size(); ++set) {
            std::copy(plan->sets[set].begin(), plan->sets[set].end(),
                      choices.begin() + static_cast<std::ptrdiff_t>(set * kChoices));
            counts[set] = static_cast<std::int32_t>(plan->sets[set].size());
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(views.choices + static_cast<std::size_t>(lane) * kSets * kChoices,
                               choices.data(), choices.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(views.counts + static_cast<std::size_t>(lane) * kSets, counts.data(),
                               counts.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               stream));
    lane_serials_[lane] = serial;
}

bool ConstraintTable::stage_round(const ConstraintDeviceViews& views,
                                  std::span<const ConstraintRowRef> rows, std::uint32_t width,
                                  cudaStream_t stream, bool clear_tail) {
    staged_columns_ = 0;
    if (views.descriptors == nullptr) { return false; }
    const std::size_t columns = rows.size() * static_cast<std::size_t>(width);
    if (columns > views.max_columns || columns > descriptors_host_.size()) {
        throw std::logic_error("constrained round is wider than its descriptor table");
    }
    const bool constrained = std::any_of(rows.begin(), rows.end(),
                                         [](const ConstraintRowRef& r) { return r.plan != nullptr; });
    if (!constrained && (!clear_tail || device_columns_ == 0)) { return false; }

    std::fill(descriptors_host_.begin(),
              descriptors_host_.begin() + static_cast<std::ptrdiff_t>(columns), -1);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const ConstraintRowRef& entry = rows[row];
        if (entry.plan == nullptr) { continue; }
        bind_lane_sets(views, entry.lane, entry.plan, stream);
        const auto& steps = entry.plan->steps;
        for (std::uint32_t col = 0; col < width; ++col) {
            const std::size_t step = static_cast<std::size_t>(entry.first_step) + col;
            if (step >= steps.size()) { break; }
            const std::int32_t d = steps[step];
            descriptors_host_[row * static_cast<std::size_t>(width) + col] =
                d >= 0 ? static_cast<std::int32_t>(entry.lane * kSets) + d : d;
        }
    }
    const std::size_t extent = clear_tail ? std::max(columns, device_columns_) : columns;
    if (extent > columns) {
        std::fill(descriptors_host_.begin() + static_cast<std::ptrdiff_t>(columns),
                  descriptors_host_.begin() + static_cast<std::ptrdiff_t>(extent), -1);
    }
    CUDA_CHECK(cudaMemcpyAsync(views.descriptors, descriptors_host_.data(),
                               extent * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    device_columns_ = constrained ? columns : 0;

    const bool observing = std::any_of(rows.begin(), rows.end(), [](const ConstraintRowRef& r) {
        return r.plan != nullptr && !r.plan->observe.empty();
    });
    if (observing || (!clear_tail && constrained)) {
        std::fill(observe_host_.begin(),
                  observe_host_.begin() + static_cast<std::ptrdiff_t>(columns * kObserve), -1);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const ConstraintRowRef& entry = rows[row];
            if (entry.plan == nullptr || entry.plan->observe.empty()) { continue; }
            for (std::uint32_t col = 0; col < width; ++col) {
                const std::size_t step = static_cast<std::size_t>(entry.first_step) + col;
                if (step >= entry.plan->observe.size()) { break; }
                const std::vector<TokenId>& tokens = entry.plan->observe[step];
                std::copy(tokens.begin(), tokens.end(),
                          observe_host_.begin() +
                              static_cast<std::ptrdiff_t>(
                                  (row * static_cast<std::size_t>(width) + col) * kObserve));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(views.observe, observe_host_.data(),
                                   columns * kObserve * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    staged_columns_ = constrained ? static_cast<std::int32_t>(columns) : 0;
    return constrained;
}

void ConstraintTable::constrain_logits(const ConstraintDeviceViews& views, Tensor& logits,
                                       Tensor* argmax, std::int32_t token_domain,
                                       cudaStream_t stream) const {
    if (staged_columns_ == 0 || logits.ne[1] != staged_columns_) {
        throw std::logic_error("constrained logits do not match the staged round");
    }
    const auto sets_total = static_cast<std::int32_t>(views.lanes * kSets);
    const Tensor choices(views.choices, DType::I32,
                         {static_cast<std::int32_t>(kChoices), sets_total});
    const Tensor counts(views.counts, DType::I32, {sets_total});
    const Tensor descriptors(views.descriptors, DType::I32, {staged_columns_});
    Tensor records(views.records, DType::FP32,
                   {static_cast<std::int32_t>(kRecord), staged_columns_});
    const Tensor observe(views.observe, DType::I32,
                         {static_cast<std::int32_t>(kObserve), staged_columns_});
    Tensor observed(views.observed, DType::FP32,
                    {static_cast<std::int32_t>(kObserved), staged_columns_});
    ops::constrain_logits(logits, argmax, descriptors, choices, counts, token_domain, records,
                          &observe, &observed, stream);
}

std::vector<ConstrainedDraw> ConstraintTable::read_draws(const ConstraintDeviceViews& views,
                                                         const ConstraintPlan& plan,
                                                         std::uint32_t first_step,
                                                         std::size_t first_column,
                                                         std::span<const TokenId> tokens) {
    if (views.records == nullptr || first_column + tokens.size() > views.max_columns) {
        throw std::logic_error("constraint records are outside the round");
    }
    std::vector<float> records(tokens.size() * kRecord);
    CUDA_CHECK(cudaMemcpy(records.data(), views.records + first_column * kRecord,
                          records.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> observed;
    if (!plan.observe.empty()) {
        observed.resize(tokens.size() * kObserved);
        CUDA_CHECK(cudaMemcpy(observed.data(), views.observed + first_column * kObserved,
                              observed.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    std::vector<ConstrainedDraw> draws;
    draws.reserve(tokens.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::size_t step = static_cast<std::size_t>(first_step) + index;
        if (step >= plan.steps.size()) {
            throw std::logic_error("constrained request produced a token past its last step");
        }
        const std::int32_t descriptor = plan.steps[step];
        const std::size_t permitted =
            descriptor >= 0 ? plan.sets[static_cast<std::size_t>(descriptor)].size() : 1U;
        const float* record = records.data() + index * kRecord;
        ConstrainedDraw draw{
            .token         = tokens[index],
            .probabilities = std::vector<float>(record, record + permitted),
            .mass          = record[kChoices],
        };
        if (!plan.observe.empty() && step < plan.observe.size()) {
            const float* values = observed.data() + index * kObserved;
            draw.observed_logprobs.assign(values, values + plan.observe[step].size());
            draw.top_logprob = values[kObserve];
        }
        draws.push_back(std::move(draw));
    }
    return draws;
}

PromptReadout read_prompt_readout(const Tensor& logits, std::span<const TokenId> readout_tokens,
                                  std::int32_t token_domain, WorkspaceArena& work,
                                  const DeviceContext& device) {
    const std::size_t n = readout_tokens.size();
    if (n == 0 || n > kMaximumReadoutTokens) {
        throw std::invalid_argument("prompt readout names an invalid token count");
    }
    const cudaStream_t s = device.stream;
    auto scope           = work.scope();
    const auto count     = static_cast<std::int32_t>(n);
    Tensor ids           = work.alloc(DType::I32, {count, 1});
    Tensor logprobs      = work.alloc(DType::FP32, {count, 1});
    Tensor top_id        = work.alloc(DType::I32, {1, 1});
    Tensor top_logprob   = work.alloc(DType::FP32, {1, 1});
    CUDA_CHECK(cudaMemcpyAsync(ids.data, readout_tokens.data(), 4ULL * n, cudaMemcpyHostToDevice, s));
    ops::target_logprobs(logits, ids, token_domain, logprobs, s);
    ops::top_logprobs(logits, token_domain, top_id, top_logprob, s);
    PromptReadout readout;
    readout.logprobs.resize(n);
    CUDA_CHECK(cudaMemcpyAsync(readout.logprobs.data(), logprobs.data, 4ULL * n,
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(&readout.top_token, top_id.data, sizeof(TokenId),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(&readout.top_logprob, top_logprob.data, sizeof(float),
                               cudaMemcpyDeviceToHost, s));
    device.synchronize();
    return readout;
}

std::size_t grammar_mask_bytes(std::int32_t token_domain, std::int32_t lanes,
                               std::int32_t width) noexcept {
    return 4ULL * ((static_cast<std::size_t>(token_domain) + 31) / 32) *
           static_cast<std::size_t>(lanes) * static_cast<std::size_t>(width);
}

ops::SamplingMask stage_grammar_mask(runtime::TokenMaskProvider* provider, std::size_t row,
                                     std::span<const TokenId> drafts, std::int32_t token_domain,
                                     std::int32_t max_width, std::uint32_t* host_base,
                                     std::uint32_t* device_base, std::uint64_t& dead_out,
                                     cudaStream_t stream) {
    dead_out = 0;
    if (provider == nullptr || !provider->constrained(row)) { return {}; }
    if (drafts.size() + 1 > static_cast<std::size_t>(max_width)) {
        throw std::logic_error("constrained row verifies more positions than its mask holds");
    }
    const std::size_t words  = (static_cast<std::size_t>(token_domain) + 31) / 32;
    const std::size_t offset = row * static_cast<std::size_t>(max_width) * words;
    std::span<std::uint32_t> host(host_base + offset, (drafts.size() + 1) * words);
    dead_out           = provider->fill(row, drafts, host);
    auto* device_words = device_base + offset;
    // Read through the host mapping: a copy-engine copy would wait behind expert promotions.
    upload_pinned(device_words, host.data(), host.size_bytes(), stream);
    provider->uploaded(row, host.size_bytes());
    return {device_words, static_cast<std::int32_t>(words)};
}

void apply_reasoning_ban(runtime::TokenMaskProvider* provider, std::size_t row,
                         ops::SamplingConfig& config) noexcept {
    const runtime::ReasoningBan ban =
        provider != nullptr ? provider->reasoning_ban(row) : runtime::ReasoningBan{};
    config.reasoning_close   = ban.close;
    config.reasoning_ends[0] = ban.ends[0];
    config.reasoning_ends[1] = ban.ends[1];
}

runtime::PendingRowFailure classify_row_failure(std::int32_t& nonfinite_flag,
                                                std::uint64_t dead_mask,
                                                std::int32_t count) noexcept {
    const std::uint64_t reached =
        count >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << count) - 1U;
    if (std::exchange(nonfinite_flag, 0) != 0) {
        return runtime::PendingRowFailure::NonFiniteLogits;
    }
    return (dead_mask & reached) != 0 ? runtime::PendingRowFailure::ConstraintDeadEnd
                                      : runtime::PendingRowFailure::None;
}

} // namespace infernix::models::common
