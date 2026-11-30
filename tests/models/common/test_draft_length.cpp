// Shared speculative draft-length policy (models/common/draft_length.h): decile calibration,
// one-row linear and online RoundCostModel policies, and multi-row shared_draft_length against
// direct exhaustive evaluation of expected tokens per round time.

#include "models/common/draft_length.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using infernix::models::common::calibrated_draft_length;
using infernix::models::common::RoundCostModel;
using infernix::models::common::SelectorCalibration;
using infernix::models::common::shared_draft_length;

namespace {

constexpr std::array<double, RoundCostModel::kPriorSize> kTestPrior = {
    1.07, 1.50, 1.79, 1.96, 2.29, 2.68, 3.07, 3.46};

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

int brute_force_linear(const SelectorCalibration& c, const std::vector<float>& p, int most,
                       double w, double f) {
    int best          = 0;
    double best_score = 1.0 / (1.0 + f);
    for (int k = 1; k <= most; ++k) {
        double tokens = 1.0;
        for (int j = 1; j <= k; ++j) {
            double reach = 1.0;
            for (int i = 0; i < j; ++i) {
                reach *= c.accept[SelectorCalibration::bin(p[static_cast<std::size_t>(i)])];
            }
            tokens += reach;
        }
        const double score = tokens / (1.0 + f + w * k);
        if (score > best_score + 1e-12) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

int brute_force_table(const SelectorCalibration& c, const std::vector<float>& p, int most,
                      const std::array<double, RoundCostModel::kPriorSize>& prior) {
    int best          = 0;
    double best_score = 1.0 / prior[0];
    for (int k = 1; k <= most && k < static_cast<int>(prior.size()); ++k) {
        double tokens = 1.0;
        for (int j = 1; j <= k; ++j) {
            double reach = 1.0;
            for (int i = 0; i < j; ++i) {
                reach *= c.accept[SelectorCalibration::bin(p[static_cast<std::size_t>(i)])];
            }
            tokens += reach;
        }
        const double score = tokens / prior[static_cast<std::size_t>(k)];
        if (score > best_score + 1e-12) {
            best_score = score;
            best       = k;
        }
    }
    return best;
}

} // namespace

int main() {
    try {
        SelectorCalibration c;
        c.reset();
        require(std::abs(c.accept[0] - 0.05) < 1e-12 && std::abs(c.accept[9] - 0.95) < 1e-12,
                "decile centres");
        require(SelectorCalibration::bin(0.0F) == 0 && SelectorCalibration::bin(0.999F) == 9 &&
                    SelectorCalibration::bin(1.0F) == 9 && SelectorCalibration::bin(-1.0F) == 0,
                "probabilities map to deciles 0..9");

        // Linear cost one-row policy.
        const std::vector<float> sure(7, 0.97F), doubtful(7, 0.05F);
        require(calibrated_draft_length(c, sure, 7, 0.31, 0.1) == 7,
                "seven confident drafts are verified");
        require(calibrated_draft_length(c, doubtful, 7, 0.31, 0.1) == 0,
                "unlikely drafts are not verified");
        const std::vector<float> broken{0.97F, 0.96F, 0.05F, 0.97F, 0.97F, 0.97F, 0.97F};
        require(calibrated_draft_length(c, broken, 7, 0.31, 0.1) == 2,
                "a doubtful third draft ends the run");
        require(calibrated_draft_length(c, sure, 3, 0.31, 0.1) == 3,
                "the length never exceeds `most`");

        std::uint32_t state = 7;
        for (int trial = 0; trial < 2000; ++trial) {
            std::vector<float> p(7);
            for (float& v : p) {
                state = state * 1664525U + 1013904223U;
                v     = static_cast<float>(state >> 8) / static_cast<float>(1U << 24);
            }
            const double w = 0.1 + 0.05 * (trial % 9), f = 0.05 * (trial % 4);
            const int most = 1 + trial % 7;
            require(calibrated_draft_length(c, p, most, w, f) ==
                        brute_force_linear(c, p, most, w, f),
                    "linear policy equals exhaustive choice (trial " + std::to_string(trial) + ")");
        }

        // Calibration updates.
        SelectorCalibration u;
        u.reset();
        const std::array<float, 4> probabilities{0.92F, 0.71F, 0.55F, 0.33F};
        u.observe(probabilities, 4, 1, 0.5);
        require(std::abs(u.accept[9] - (0.5 * 0.95 + 0.5)) < 1e-12,
                "an accepted draft raises its decile");
        require(std::abs(u.accept[7] - 0.5 * 0.75) < 1e-12,
                "the first rejected draft lowers its decile");
        require(u.accept[5] == 0.55 && u.accept[3] == 0.35,
                "drafts after the first rejection are untouched");
        u.reset();
        u.observe(probabilities, 2, 2, 0.5);
        require(u.accept[9] > 0.95 && u.accept[7] > 0.75 && u.accept[5] == 0.55,
                "an all-accepted round raises every verified draft's decile and nothing past it");

        // RoundCostModel prior and online fit.
        for (std::size_t k = 1; k < kTestPrior.size(); ++k) {
            require(kTestPrior[k] > kTestPrior[k - 1], "a longer round costs more");
        }
        const RoundCostModel prior_model{kTestPrior};
        require(calibrated_draft_length(c, prior_model, sure, 5) >= 4,
                "confident drafts are verified long");
        require(calibrated_draft_length(c, prior_model, sure, 7) <= 5,
                "confident drafts stop where prior columns stop paying");
        require(calibrated_draft_length(c, prior_model, doubtful, 5) == 0,
                "unlikely drafts decode the round plainly");
        require(calibrated_draft_length(c, prior_model, broken, 5) == 2,
                "a doubtful third draft ends the run against prior");
        require(calibrated_draft_length(c, prior_model, sure, 3) == 3,
                "table policy length never exceeds `most`");
        require(calibrated_draft_length(c, prior_model, std::vector<float>(2, 0.97F), 5) == 2,
                "table policy length never exceeds the drafts");

        state = 7;
        for (int trial = 0; trial < 2000; ++trial) {
            std::vector<float> p(7);
            for (float& v : p) {
                state = state * 1664525U + 1013904223U;
                v     = static_cast<float>(state >> 8) / static_cast<float>(1U << 24);
            }
            const int most = 1 + trial % 7;
            require(calibrated_draft_length(c, prior_model, p, most) ==
                        brute_force_table(c, p, most, kTestPrior),
                    "table policy equals exhaustive choice (trial " + std::to_string(trial) + ")");
        }

        RoundCostModel model{kTestPrior};
        for (std::int32_t k = 0; k < static_cast<std::int32_t>(kTestPrior.size()); ++k) {
            require(std::abs(model.cost(k) - kTestPrior[static_cast<std::size_t>(k)]) < 1e-12,
                    "unfitted model uses prior");
        }
        for (int i = 0; i < 30; ++i) {
            model.observe_proposal(0.0015);
            model.observe_step(3, 0.025);
        }
        double a = 0.0, b = 0.0;
        require(!model.fit_step(a, b), "zero-spread observations do not activate the fit");
        model.reset();
        for (int i = 0; i < 60; ++i) {
            const std::int32_t k = i % 6;
            model.observe_proposal(0.0015);
            model.observe_step(k, k == 0 ? 0.015 : (0.0162 + 0.00225 * static_cast<double>(k)));
        }
        model.observe_proposal(0.250);
        model.observe_step(5, 0.500);
        double prop = 0.0, fixed = 0.0, slope = 0.0;
        require(model.normalized(prop, fixed, slope), "spread observations activate the fit");
        require(std::abs(prop - 0.10) < 0.01 && std::abs(fixed - 0.08) < 0.01 &&
                    std::abs(slope - 0.15) < 0.01,
                "fitted proposal, verify overhead and slope match true timings despite outlier");
        require(calibrated_draft_length(c, model, sure, 7) >
                    calibrated_draft_length(c, prior_model, sure, 7),
                "cheaper marginal column cost lengthens confident verification");
        model.reset();
        require(!model.fit_step(a, b), "reset clears the fit");
        require(std::abs(model.cost(3) - kTestPrior[3]) < 1e-12, "reset preserves the prior");

        // Multi-row shared_draft_length.
        const auto batch_brute = [](const std::vector<std::vector<double>>& rows, int plain,
                                    int most, double w, double fx, double margin) {
            int best          = 0;
            const double base = static_cast<double>(plain + static_cast<int>(rows.size()));
            double best_score = base * (1.0 + margin);
            for (int k = 1; k <= most; ++k) {
                double tokens = base;
                for (const auto& row : rows) {
                    double reach = 1.0;
                    for (int j = 0; j < k; ++j) {
                        reach *= row[static_cast<std::size_t>(j)];
                        tokens += reach;
                    }
                }
                const double score = tokens / (1.0 + fx + w * k);
                if (score > best_score + 1e-12) {
                    best_score = score;
                    best       = k;
                }
            }
            return best;
        };
        const std::vector<double> hot(7, 0.9), cold(7, 0.05);
        const std::array<std::span<const double>, 3> cold_rows{
            std::span<const double>(cold), std::span<const double>(cold),
            std::span<const double>(cold)};
        const std::array<std::span<const double>, 2> sure_rows{
            std::span<const double>(hot), std::span<const double>(hot)};
        require(shared_draft_length(std::span<const std::span<const double>>(cold_rows), 3, 7,
                                    0.31) == 0,
                "unlikely drafts keep the plain round");
        require(shared_draft_length(std::span<const std::span<const double>>(sure_rows), 0, 7,
                                    0.0) == 7,
                "free verification drafts the most");
        require(shared_draft_length(std::span<const std::span<const double>>(sure_rows), 0, 7, 0.0,
                                    10.0) == 0,
                "a fixed overhead past the yield keeps the plain round");
        require(shared_draft_length(std::span<const std::span<const double>>(sure_rows), 0, 7, 0.0,
                                    0.0, 0.05) == 7,
                "a clear win drafts through the margin");
        const std::vector<double> thin(7, 0.35);
        const std::array<std::span<const double>, 2> thin_rows{
            std::span<const double>(thin), std::span<const double>(thin)};
        require(shared_draft_length(std::span<const std::span<const double>>(thin_rows), 5, 7,
                                    0.05) > 0,
                "without a margin a thin win still drafts");
        require(shared_draft_length(std::span<const std::span<const double>>(thin_rows), 5, 7, 0.05,
                                    0.0, 0.4) == 0,
                "a thin win stays plain behind the margin");
        std::uint32_t bstate = 13;
        for (int trial = 0; trial < 2000; ++trial) {
            std::vector<std::vector<double>> backing;
            const int drafting = 1 + static_cast<int>(bstate >> 30) % 6;
            for (int r = 0; r < drafting; ++r) {
                std::vector<double> row(7);
                for (double& v : row) {
                    bstate = bstate * 1664525U + 1013904223U;
                    v      = static_cast<double>(bstate >> 8) / static_cast<double>(1U << 24);
                }
                backing.push_back(std::move(row));
            }
            std::vector<std::span<const double>> spans;
            for (const auto& row : backing) { spans.emplace_back(row); }
            const int plain = static_cast<int>(bstate >> 28) % 3;
            const int most  = 1 + static_cast<int>(trial % 7);
            const double w  = 0.05 + 0.1 * (trial % 10);
            bstate          = bstate * 1664525U + 1013904223U;
            const double fx = 0.25 * static_cast<double>(bstate >> 8) / static_cast<double>(1U << 24);
            const double margin = 0.1 * static_cast<double>((bstate >> 8) & 0xFU) / 15.0;
            const int got       = shared_draft_length(
                std::span<const std::span<const double>>(spans), plain, most, w, fx, margin);
            const int want = batch_brute(backing, plain, most, w, fx, margin);
            if (got != want) {
                throw std::runtime_error("shared policy equals exhaustive choice (trial " +
                                         std::to_string(trial) + ": " + std::to_string(got) +
                                         " vs " + std::to_string(want) + ")");
            }
        }

        // Uncapped k > 7 exploration when RoundCostModel extrapolates or fitted slope is cheap.
        RoundCostModel cheap_model;
        cheap_model.observe_proposal(0.001);
        for (int i = 0; i < 10; ++i) { cheap_model.observe_step(0, 0.020); }
        for (int i = 0; i < 20; ++i) {
            cheap_model.observe_step(1, 0.023);
            cheap_model.observe_step(5, 0.028);
        }
        const std::vector<float> sure12(12, 0.97F);
        require(calibrated_draft_length(c, cheap_model, sure12, 12) > 7,
                "RoundCostModel calibrated_draft_length explores past k=7 when profitable");
        const std::vector<double> hot12(12, 0.95);
        const std::array<std::span<const double>, 2> hot12_rows{
            std::span<const double>(hot12), std::span<const double>(hot12)};
        require(shared_draft_length(std::span<const std::span<const double>>(hot12_rows), 0, 12,
                                    0.05) > 8,
                "shared_draft_length explores past k=8 when profitable");
        require(shared_draft_length(std::span<const std::span<const double>>(hot12_rows), 0, 12,
                                    cheap_model) > 7,
                "RoundCostModel shared_draft_length explores past k=7 when profitable");
        require(shared_draft_length(std::span<const std::span<const double>>(cold_rows), 0, 7,
                                    cheap_model) == 0,
                "RoundCostModel shared_draft_length stays plain on unlikely drafts");

        // Single-draft (k=1 only) online ratio estimation for batch=3,4 rounds.
        RoundCostModel one_draft;
        one_draft.observe_proposal(0.002);
        for (int i = 0; i < 6; ++i) { one_draft.observe_step(0, 0.020); }
        for (int i = 0; i < 12; ++i) { one_draft.observe_step(1, 0.036); } // 1.8x plain
        double prop1 = 0.0, verify1 = 0.0;
        require(one_draft.normalized_one(prop1, verify1) && std::abs(verify1 - 1.8) < 1e-6,
                "single-draft model learns exact k=1/k=0 ratio without k>=2 spread");
        const std::vector<double> med1(1, 0.45); // 1.45 / 1.9 < 1.0 / 1.1 -> stays plain
        const std::array<std::span<const double>, 4> med4{med1, med1, med1, med1};
        require(shared_draft_length(std::span<const std::span<const double>>(med4), 0, 1,
                                    one_draft) == 0,
                "single-draft model skips k=1 when acceptance does not beat learned 1.8x cost");
        const std::vector<double> hi1(1, 0.90); // 1.90 / 1.9 > 1.0 / 1.1 -> verifies k=1
        const std::array<std::span<const double>, 4> hi4{hi1, hi1, hi1, hi1};
        require(shared_draft_length(std::span<const std::span<const double>>(hi4), 0, 1,
                                    one_draft) == 1,
                "single-draft model verifies k=1 when acceptance beats learned 1.8x cost");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("common draft length policy checks passed\n");
    return 0;
}
