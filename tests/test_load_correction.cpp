// Load-corrected step time: learning the cost of a running request from decode steps, and
// using it for speed and energy. No GPU needed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#include "check.hpp"
#include "optimization_criterion.hpp"

static constexpr double RHO = 0.02;   // a running request adds 2% of the fixed step time
static constexpr double POWER_W = 200.0;

static bool near(double value, double expected, double relTolerance)
{
    const bool ok = std::abs(value - expected) <= relTolerance * std::abs(expected);
    if (!ok) std::fprintf(stderr, "got %g, expected %g\n", value, expected);
    return ok;
}

// 3.2 s of decode at a relative speed, 100 steps at each running count: 10 ms x (1 + rho x running) per step.
static PowAndPerfResult window(double speed, double powerW, std::initializer_list<int> runningCounts, double cap = 100.0)
{
    double tokens = 0.0, seconds = 0.0;
    DecodeSteps steps;
    for (const int running : runningCounts)
    {
        const double t = 100 * 0.010 * (1.0 + RHO * running) / speed;
        steps[running] = {100.0, t};
        tokens += 100.0 * running;
        seconds += t;
    }
    PowAndPerfResult r(tokens, seconds, cap, powerW * seconds, powerW, 0.0, 0.0);
    r.decodeSteps_ = steps;
    return r;
}

int main()
{
    // The reference ran with many requests, the capped window with few: tokens/s says 67% slower,
    // but the steps are only 4% slower.
    const auto reference = window(1.0, POWER_W, {28, 32});
    const auto fewRequests = window(0.96, 0.7 * POWER_W, {6, 8, 10});
    CHECK(fewRequests.getInstrPerSecond() < 0.5 * reference.getInstrPerSecond());

    // rho is recovered from windows that each saw several running counts.
    {
        StepLoadModel model;
        CHECK(model.rho() == 0.0);
        model.addWindow(reference.decodeSteps_);
        model.addWindow(fewRequests.decodeSteps_);
        CHECK(near(model.rho(), RHO, 0.10));
        CHECK(near(model.speed(fewRequests.decodeSteps_) / model.speed(reference.decodeSteps_), 0.96, 0.01));

        // A constant running count says nothing about rho; speed is then plain steps/s.
        StepLoadModel flat;
        flat.addWindow(window(1.0, POWER_W, {8}).decodeSteps_);
        CHECK(flat.rho() == 0.0);
        CHECK(near(flat.speed(window(1.0, POWER_W, {8}).decodeSteps_), 100.0 / 1.16, 0.001));

        model.clear();
        CHECK(model.rho() == 0.0);
    }

    // The criterion judges speed, energy and EDP on the corrected window.
    {
        auto model = std::make_shared<StepLoadModel>();
        model->addWindow(reference.decodeSteps_);
        model->addWindow(fewRequests.decodeSteps_);

        OptimizationCriterion raw(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.05);
        OptimizationCriterion limit(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.05);
        limit.setLoadModel(model);
        CHECK(!raw.isFeasible(fewRequests, reference));
        CHECK(limit.isFeasible(fewRequests, reference));
        CHECK(near(limit.speed(fewRequests, reference), 0.96 * reference.getInstrPerSecond(), 0.01));
        CHECK(limit.isBetter(reference, fewRequests, reference));
        CHECK(!limit.isBetter(fewRequests, reference, reference));

        // 30% less power at 96% speed: energy per unit of work is 0.7 / 0.96.
        const auto corrected = limit.corrected(fewRequests, reference);
        CHECK(near(corrected.getEnergyPerInstr() / reference.getEnergyPerInstr(), 0.7 / 0.96, 0.01));
        CHECK(near(corrected.getEnergyTimeProd() / reference.getEnergyTimeProd(), 0.96 * 0.96 / 0.7, 0.02));
        CHECK(near(limit.corrected(reference, reference).getInstrPerSecond(), reference.getInstrPerSecond(), 1e-9));

        OptimizationCriterion energy(TargetMetric::MIN_E);
        CHECK(!energy.isBetter(reference, fewRequests, reference));
        energy.setLoadModel(model);
        CHECK(energy.isBetter(reference, fewRequests, reference));

        // Without step data on either side the measured token rate stands.
        auto noSteps = fewRequests;
        noSteps.decodeSteps_.clear();
        CHECK(limit.corrected(noSteps, reference).getInstrPerSecond() == noSteps.getInstrPerSecond());
        CHECK(limit.corrected(fewRequests, noSteps).getInstrPerSecond() == fewRequests.getInstrPerSecond());

        // With prefill timing the corrected decode speed goes into the total: 4% slower decode and
        // unseen prefill assumed equally slow is 4% in total.
        auto withPrefill = reference;
        withPrefill.prefillPromptTokens_ = 20000.0;
        withPrefill.prefillSeconds_ = 1.0;
        withPrefill.promptTokensPerToken_ = 5.0;
        CHECK(near(limit.speed(fewRequests, withPrefill) / limit.speed(withPrefill, withPrefill), 0.96, 0.01));
    }

    // Earlier windows are rescored: before rho is known the slow window looks better, afterwards the good one wins.
    {
        auto model = std::make_shared<StepLoadModel>();
        OptimizationCriterion energy(TargetMetric::MIN_E);
        energy.setLoadModel(model);
        const auto good = window(0.98, 0.6 * POWER_W, {20}, 80.0);       // few requests per step
        const auto poor = window(0.80, 0.6 * POWER_W, {4}, 60.0);        // short steps only because of the low load
        const auto flatReference = window(1.0, POWER_W, {30});
        CHECK(energy.pickBest({good, poor}, flatReference).appliedPowerCapInWatts_ == 60.0);
        model->addWindow(window(1.0, POWER_W, {4, 12, 20, 30}).decodeSteps_);
        CHECK(energy.pickBest({good, poor}, flatReference).appliedPowerCapInWatts_ == 80.0);
        // Nothing beats the reference: it is returned.
        CHECK(energy.pickBest({window(0.5, POWER_W, {30}, 50.0)}, flatReference).appliedPowerCapInWatts_ == 100.0);
    }

    // Clock caps, one search over a batch whose requests finish: every window has its own range of
    // running requests, and step time bends with the load (made-up curve).
    // Slopes from inside the windows misjudge the clocks; the fit across the windows does not.
    {
        const auto stepSeconds = [](double running) {
            const double n = running / 128.0;
            return 1e-3 * (3.0 + 12.0 * n - 5.0 * n * n);
        };
        const auto slowdown = [](double clock) { return std::pow(2865.0 / clock, 0.4); };
        const auto clockWindow = [&](double clock, int from, int to) {
            DecodeSteps steps;
            for (int running = from; running >= to; --running) steps[running] = {15.0, 15.0 * stepSeconds(running) * slowdown(clock)};
            return steps;
        };
        const auto reference = clockWindow(2865, 100, 80);
        const std::vector<std::pair<double, DecodeSteps>> tests {
            {2240, clockWindow(2240, 78, 64)}, {2479, clockWindow(2479, 62, 54)}, {2626, clockWindow(2626, 54, 48)},
            {2388, clockWindow(2388, 128, 110)}, {2535, clockWindow(2535, 108, 92)}};
        const auto worstError = [&](StepLoadModel& model) {
            model.addWindow(reference, 3090.0); // capped at the max clock, ran at the sustained one
            for (const auto& [clock, steps] : tests) model.addWindow(steps, clock);
            double worst = 0.0;
            for (const auto& [clock, steps] : tests)
            {
                worst = std::max(worst, std::abs(model.speed(steps) / model.speed(reference) * slowdown(clock) - 1.0));
            }
            return worst;
        };
        StepLoadModel within, across;
        across.setFullSpeedClock(2865.0);
        const double errorWithin = worstError(within), errorAcross = worstError(across);
        std::fprintf(stderr, "worst speed error: %.3f within windows, %.3f across\n", errorWithin, errorAcross);
        CHECK(errorWithin > 0.04);
        CHECK(errorAcross < 0.03);
        CHECK(near(across.load(60) / across.load(90), stepSeconds(60) / stepSeconds(90), 0.03));

        // Nothing to learn the load from: steps per second decide.
        StepLoadModel flat;
        flat.setFullSpeedClock(2865.0);
        flat.addWindow({{8, {300.0, 3.0}}}, 3090.0);
        flat.addWindow({{8, {270.0, 3.0}}}, 2400.0);
        CHECK(near(flat.speed({{8, {270.0, 3.0}}}) / flat.speed({{8, {300.0, 3.0}}}), 0.9, 1e-6));

        across.clear();
        CHECK(across.load(60) == 1.0);
    }

    // Pooled windows (testPhaseRepeats, poly validation) pool their steps.
    {
        auto pooled = window(1.0, POWER_W, {8, 16});
        pooled += window(1.0, POWER_W, {16, 24});
        CHECK(pooled.decodeSteps_.size() == 3);
        CHECK(pooled.decodeSteps_[16].count == 200.0);
        CHECK(near(pooled.decodeSteps_[16].seconds, 200 * 0.010 * 1.32, 1e-9));
    }

    return TEST_RESULT();
}
