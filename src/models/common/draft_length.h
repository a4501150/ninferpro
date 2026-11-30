#pragma once

// Shared speculative draft-length policy (--draft-tokens auto; docs/maintainer/dflash.md).
// A DFlash2 proposal drafts its whole block in one pass, so a round's choice is how many of its
// drafts to verify, made after the proposal from each draft's selector probability (the candidate
// selector's temperature-1 softmax at the drafted rank): the k that maximizes the expected tokens
// per round time. A draft's acceptance given the earlier ones' is read from its probability's
// decile, learned per request, since the selector's probability over its candidates is not
// calibrated on its own.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::common {

struct SelectorCalibration {
    static constexpr std::size_t kBins = 10;
    // Conditional acceptance of a draft whose selector probability falls in decile i.
    std::array<double, kBins> accept{};

    // Each decile's centre: a probability's face value until the request's rounds say otherwise.
    void reset() noexcept {
        for (std::size_t i = 0; i < kBins; ++i) { accept[i] = (static_cast<double>(i) + 0.5) / kBins; }
    }

    [[nodiscard]] static std::size_t bin(float probability) noexcept {
        return static_cast<std::size_t>(
            std::clamp(static_cast<int>(probability * kBins), 0, static_cast<int>(kBins) - 1));
    }

    // A verified round: drafts [0, verified) carried `probabilities`; the first `accepted` were
    // accepted and, when accepted < verified, draft `accepted` was the first rejected (later drafts
    // say nothing about their own acceptance). EWMA with `weight`.
    void observe(std::span<const float> probabilities, std::uint32_t verified, std::uint32_t accepted,
                 double weight) noexcept {
        for (std::uint32_t j = 0; j < verified && j <= accepted && j < probabilities.size(); ++j) {
            double& a = accept[bin(probabilities[j])];
            a         = (1.0 - weight) * a + weight * (j < accepted ? 1.0 : 0.0);
        }
    }
};

// Online one-row round-time model: learns the proposal overhead, the plain-step time (k = 0), and
// the verifying-step time t_verify(k) = a_v + b * k (k >= 1) by exponentially weighted least
// squares. Keeping k = 0 separate from k >= 1 preserves the fixed verify/commit overhead (so k = 1
// is not underpriced against k = 0 when b / a is low). Until enough spread verify rounds arrive
// (or when the fit is non-positive), the family's `prior` table stands. Reset on placement changes.
struct RoundCostModel {
    static constexpr std::size_t kPriorSize = 8;
    static constexpr double kDecay          = 0.97; // ~33-round window: smooths miss variance while shedding warmup
    static constexpr double kMinRounds      = 14.0;
    static constexpr double kMinPlain       = 4.0;
    static constexpr double kMinSpread      = 0.25;
    static constexpr double kGapRatio       = 3.0;
    static constexpr double kMinSlope       = 0.05;
    static constexpr double kMaxSlope       = 0.80;
    static constexpr double kMaxProposal    = 0.50;
    static constexpr double kMaxVerifyFx    = 0.50;
    static constexpr double kPriorVerifyFx  = 0.08; // verify/commit overhead over plain before k=0 settles

    std::array<double, kPriorSize> prior = {1.05, 1.45, 1.75, 2.05, 2.35, 2.65, 2.95, 3.25};

    double n = 0.0, k = 0.0, kk = 0.0, t = 0.0, kt = 0.0; // k >= 1 verify steps
    double plain_n = 0.0, plain_t = 0.0;                  // k == 0 plain steps
    double prop_n = 0.0, prop_t = 0.0;                    // proposal + prior commit

    constexpr RoundCostModel() noexcept = default;
    constexpr explicit RoundCostModel(std::array<double, kPriorSize> warmup_prior) noexcept
        : prior(warmup_prior) {}

    void reset() noexcept {
        n = k = kk = t = kt = 0.0;
        plain_n = plain_t = 0.0;
        prop_n = prop_t = 0.0;
    }

    void observe_proposal(double seconds) noexcept {
        if (!(seconds > 0.0)) { return; }
        const double predict = prop_n > 0.0 ? prop_t / prop_n : seconds;
        if (prop_n >= 4.0 && seconds > kGapRatio * predict) { return; }
        prop_n = kDecay * prop_n + 1.0;
        prop_t = kDecay * prop_t + seconds;
    }

    void observe_step(std::int32_t drafts, double seconds) noexcept {
        if (drafts < 0 || !(seconds > 0.0)) { return; }
        if (drafts == 0) {
            const double predict = plain_n > 0.0 ? plain_t / plain_n : seconds;
            if (plain_n >= 4.0 && seconds > kGapRatio * predict) { return; }
            plain_n = kDecay * plain_n + 1.0;
            plain_t = kDecay * plain_t + seconds;
            return;
        }
        double a = 0.0, b = 0.0;
        const double kd      = static_cast<double>(drafts);
        const double predict = fit_step(a, b) ? (a + b * kd) : (n > 0.0 ? t / n : seconds);
        if (n >= 4.0 && seconds > kGapRatio * predict) { return; }
        n  = kDecay * n + 1.0;
        k  = kDecay * k + kd;
        kk = kDecay * kk + kd * kd;
        t  = kDecay * t + seconds;
        kt = kDecay * kt + kd * seconds;
    }

    [[nodiscard]] bool fit_step(double& a, double& b) const noexcept {
        const double spread = n * kk - k * k;
        if (n < kMinRounds || spread < kMinSpread * n * n) { return false; }
        b = (n * kt - k * t) / spread;
        a = (t - b * k) / n;
        return a > 0.0 && b > 0.0;
    }

    // Normalized proposal, fixed verify overhead (k >= 1 over k = 0), and per-draft slope, in
    // plain-step units.
    [[nodiscard]] bool normalized(double& proposal, double& fixed, double& slope) const noexcept {
        double a_v = 0.0, b = 0.0;
        if (!fit_step(a_v, b)) { return false; }
        const double a_p =
            plain_n >= kMinPlain ? std::min(a_v, plain_t / plain_n) : (a_v / (1.0 + kPriorVerifyFx));
        if (!(a_p > 0.0)) { return false; }
        fixed    = std::clamp((a_v - a_p) / a_p, kPriorVerifyFx, kMaxVerifyFx);
        slope    = std::clamp(b / a_p, kMinSlope, kMaxSlope);
        proposal = prop_n > 0.0 ? std::clamp((prop_t / prop_n) / a_p, 0.0, kMaxProposal) : (prior[0] - 1.0);
        return true;
    }

    // Normalized proposal and single-draft (k = 1) verify ratio when only k = 1 rounds are
    // observed (e.g. multi-row rounds capped at one draft).
    [[nodiscard]] bool normalized_one(double& proposal, double& verify1) const noexcept {
        if (n < 8.0 || plain_n < kMinPlain) { return false; }
        const double mean_k = k / n;
        if (mean_k < 0.95 || mean_k > 1.05) { return false; }
        const double a_p    = plain_t / plain_n;
        const double mean_t = t / n;
        if (!(a_p > 0.0) || !(mean_t > 0.0)) { return false; }
        proposal = prop_n > 0.0 ? std::clamp((prop_t / prop_n) / a_p, 0.0, kMaxProposal)
                                : (prior[0] - 1.0);
        verify1  = std::clamp(mean_t / a_p, 1.0 + kPriorVerifyFx + kMinSlope,
                              1.0 + kMaxVerifyFx + kMaxSlope);
        return true;
    }

    // Cost of verifying `drafts` (0 = plain after a spent proposal), in plain rounds.
    [[nodiscard]] double cost(std::int32_t drafts) const noexcept {
        double proposal = 0.0, fixed = 0.0, slope = 0.0;
        if (normalized(proposal, fixed, slope)) {
            if (drafts <= 0) { return 1.0 + proposal; }
            return (1.0 + proposal + fixed) + slope * static_cast<double>(drafts);
        }
        double verify1 = 0.0;
        if (drafts <= 1 && normalized_one(proposal, verify1)) {
            return drafts <= 0 ? (1.0 + proposal) : (proposal + verify1);
        }
        const auto u = static_cast<std::size_t>(std::max<std::int32_t>(0, drafts));
        if (u < prior.size()) { return prior[u]; }
        const double tail = prior.back() - prior[prior.size() - 2];
        return prior.back() + tail * static_cast<double>(u + 1 - prior.size());
    }
};

// The number of drafts, in [0, most], a one-row round verifies: maximizing (1 + sum over j <= k of
// the product of the first j drafts' calibrated acceptances) / (1 + proposal + per_draft * k),
// costs in plain one-row rounds. k = 0 verifies nothing: the proposal's cost is already spent, so a
// draft is kept whenever it pays for its own verification column.
[[nodiscard]] inline std::int32_t calibrated_draft_length(const SelectorCalibration& calibration,
                                                          std::span<const float> probabilities,
                                                          std::int32_t most, double per_draft,
                                                          double proposal) noexcept {
    std::int32_t best = 0;
    double best_score = 1.0 / (1.0 + proposal), reach = 1.0, tokens = 1.0;
    const auto limit = std::min<std::int32_t>(most, static_cast<std::int32_t>(probabilities.size()));
    for (std::int32_t k = 1; k <= limit; ++k) {
        reach *= calibration.accept[SelectorCalibration::bin(probabilities[static_cast<std::size_t>(k - 1)])];
        tokens += reach;
        const double score = tokens / (1.0 + proposal + per_draft * k);
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

// One-row calibrated draft length scored against a RoundCostModel.
[[nodiscard]] inline std::int32_t calibrated_draft_length(const SelectorCalibration& calibration,
                                                          const RoundCostModel& round_cost,
                                                          std::span<const float> probabilities,
                                                          std::int32_t most) noexcept {
    std::int32_t best = 0;
    double best_score = 1.0 / round_cost.cost(0), reach = 1.0, tokens = 1.0;
    const auto limit  = std::min<std::int32_t>(most, static_cast<std::int32_t>(probabilities.size()));
    for (std::int32_t k = 1; k <= limit; ++k) {
        reach *= calibration.accept[SelectorCalibration::bin(probabilities[static_cast<std::size_t>(k - 1)])];
        tokens += reach;
        const double score = tokens / round_cost.cost(k);
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

// The shared number of drafts, in [0, most], a multi-row round verifies when every drafting row
// takes the same length (a DFlash2 round of any size; a pair's rows share MTP's): maximizing
// (every row's 1 token + sum over the drafting rows of sum over j <= k of the product of the row's
// first j acceptances) / (1 + fixed + per_draft * k), the cost in plain rounds of the same size.
[[nodiscard]] inline std::int32_t shared_draft_length(std::span<const std::span<const double>> rows,
                                                      std::int32_t plain_rows, std::int32_t most,
                                                      double per_draft, double fixed = 0.0,
                                                      double margin = 0.0) noexcept {
    constexpr std::size_t kMaxRows = 8;
    const std::size_t num_rows     = std::min(rows.size(), kMaxRows);
    std::int32_t limit             = most;
    for (std::size_t r = 0; r < num_rows; ++r) {
        limit = std::min<std::int32_t>(limit, static_cast<std::int32_t>(rows[r].size()));
    }
    std::int32_t best = 0;
    const double base = static_cast<double>(plain_rows) + static_cast<double>(num_rows);
    double best_score = base * (1.0 + margin), tokens = base;
    double reach[kMaxRows] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    for (std::int32_t k = 1; k <= limit; ++k) {
        for (std::size_t r = 0; r < num_rows; ++r) {
            reach[r] *= rows[r][static_cast<std::size_t>(k - 1)];
            tokens += reach[r];
        }
        const double score = tokens / (1.0 + fixed + per_draft * static_cast<double>(k));
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

// Multi-row shared draft length scored against a RoundCostModel (proposal already spent).
[[nodiscard]] inline std::int32_t shared_draft_length(std::span<const std::span<const double>> rows,
                                                      std::int32_t plain_rows, std::int32_t most,
                                                      const RoundCostModel& round_cost,
                                                      double margin = 0.0) noexcept {
    constexpr std::size_t kMaxRows = 8;
    const std::size_t num_rows     = std::min(rows.size(), kMaxRows);
    std::int32_t limit             = most;
    for (std::size_t r = 0; r < num_rows; ++r) {
        limit = std::min<std::int32_t>(limit, static_cast<std::int32_t>(rows[r].size()));
    }
    std::int32_t best = 0;
    const double base = static_cast<double>(plain_rows) + static_cast<double>(num_rows);
    double best_score = (base * (1.0 + margin)) / round_cost.cost(0), tokens = base;
    double reach[kMaxRows] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    for (std::int32_t k = 1; k <= limit; ++k) {
        for (std::size_t r = 0; r < num_rows; ++r) {
            reach[r] *= rows[r][static_cast<std::size_t>(k - 1)];
            tokens += reach[r];
        }
        const double score = tokens / round_cost.cost(k);
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

} // namespace infernix::models::common
