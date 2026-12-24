// Unit tests for OptimizationCriterion. No hardware required.
#include <limits>
#include "check.hpp"
#include "optimization_criterion.hpp"
#include "devices/kernel_counter.hpp"

// instr/s = instr / sec, energy/instr = energy / instr
static PowAndPerfResult make(double instr, double sec, double energy)
{
    return PowAndPerfResult(instr, sec, 100.0, energy, energy / sec, 0.0, 0.0);
}

int main()
{
    const auto ref = make(1000.0, 1.0, 100.0);  // 1000 instr/s, 0.1 J/instr

    // MIN_E: lower energy per instruction wins.
    {
        OptimizationCriterion c(TargetMetric::MIN_E);
        auto lowE = make(1000.0, 1.0, 80.0);
        auto highE = make(1000.0, 1.0, 120.0);
        CHECK(c.isBetter(highE, lowE, ref));
        CHECK(!c.isBetter(lowE, highE, ref));
        CHECK(!c.isBetter(lowE, lowE, ref));
        CHECK(!c.hasPerformanceLimit());
        CHECK(c.isFeasible(make(1.0, 1.0, 1.0), ref));  // always feasible
    }

    // MIN_E_X_T: higher getEnergyTimeProd (ips^2 / power) wins.
    {
        OptimizationCriterion c(TargetMetric::MIN_E_X_T);
        auto a = make(1000.0, 1.0, 100.0);
        auto b = make(900.0, 1.0, 60.0);
        CHECK((b.getEnergyTimeProd() > a.getEnergyTimeProd()));
        CHECK(c.isBetter(a, b, ref));
        CHECK(!c.isBetter(b, a, ref));
    }

    // MIN_E_WITH_PERF_LIMIT, default 3% loss.
    {
        OptimizationCriterion c(TargetMetric::MIN_E_WITH_PERF_LIMIT);
        CHECK(c.hasPerformanceLimit());
        CHECK(c.getMaxPerformanceLoss() == 0.03);

        auto within = make(980.0, 1.0, 70.0);    // -2% perf, lower energy
        auto beyond = make(900.0, 1.0, 40.0);    // -10% perf, even lower energy
        auto beyondSlower = make(800.0, 1.0, 30.0);

        CHECK(c.isFeasible(within, ref));
        CHECK(!c.isFeasible(beyond, ref));
        CHECK(c.isBetter(ref, within, ref));      // feasible lower-energy beats reference
        CHECK(!c.isBetter(within, ref, ref));
        CHECK(!c.isBetter(within, beyond, ref));  // infeasible loses despite lower E
        CHECK(c.isBetter(beyond, within, ref));
        CHECK(c.isBetter(beyondSlower, beyond, ref));   // both infeasible: faster wins
        CHECK(!c.isBetter(beyond, beyondSlower, ref));

        // Boundary: exactly at 97% is feasible, just under is not.
        CHECK(c.isFeasible(make(970.0, 1.0, 50.0), ref));
        CHECK(!c.isFeasible(make(969.0, 1.0, 50.0), ref));
        // Faster than reference is feasible.
        CHECK(c.isFeasible(make(1100.0, 1.0, 50.0), ref));

        // Degenerate references are infeasible for everybody.
        const double nan = std::numeric_limits<double>::quiet_NaN();
        CHECK(!c.isFeasible(within, make(0.0, 1.0, 1.0)));
        CHECK(!c.isFeasible(within, make(nan, 1.0, 1.0)));
        CHECK(!c.isFeasible(within, make(1000.0, 0.0, 1.0)));   // inf IPS
        // NaN candidate is infeasible.
        CHECK(!c.isFeasible(make(nan, 1.0, 1.0), ref));
    }

    // maxPerformanceLoss customisation.
    {
        OptimizationCriterion c(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.10);
        CHECK(c.getMaxPerformanceLoss() == 0.10);
        CHECK(c.isFeasible(make(920.0, 1.0, 50.0), ref));   // -8% ok at 10%
        CHECK(!c.isFeasible(make(890.0, 1.0, 50.0), ref));  // -11% not
        OptimizationCriterion strict(TargetMetric::MIN_E_WITH_PERF_LIMIT);
        CHECK(!strict.isFeasible(make(920.0, 1.0, 50.0), ref));
    }

    // MIN_M_PLUS (EDS): lower plus metric relative to the reference wins.
    // The metric is computed inside isBetter; nobody calls checkPlusMetric.
    {
        OptimizationCriterion c(TargetMetric::MIN_M_PLUS, 0.03, 2.0);
        // Candidate: 5% slower but 40% less power -> clearly better EDS.
        const PowAndPerfResult good(950.0, 1.0, 100.0, 60.0, 60.0, 0.0, 0.0);
        // Candidate: same speed, higher power -> worse than reference.
        const PowAndPerfResult bad(1000.0, 1.0, 100.0, 150.0, 150.0, 0.0, 0.0);
        CHECK(c.isBetter(ref, good, ref));
        CHECK(!c.isBetter(good, ref, ref));
        CHECK(!c.isBetter(ref, bad, ref));
        CHECK(c.isBetter(bad, good, ref));
        // Reference against itself is neutral (metric 1.0): not better than itself.
        CHECK(!c.isBetter(ref, ref, ref));
        CHECK(std::abs(ref.computePlusMetric(ref, 2.0) - 1.0) < 1e-12);
        // Evaluation did not mutate the cached metric.
        CHECK(good.myPlusMetric_ == 1.0);
        // k is honoured: with k=1 the metric is only the slowdown, so the
        // slower low-power candidate is no longer better.
        OptimizationCriterion c1(TargetMetric::MIN_M_PLUS, 0.03, 1.0);
        CHECK(!c1.isBetter(ref, good, ref));
    }

    // Tokens-mode decode-only reference: counter source toggle and active-slice accumulation.
    {
        CHECK(depoPerfCounterSource() == DepoPerfCounterSource::KERNELS);
        depoPerfCounterSource() = DepoPerfCounterSource::TOKENS;
        CHECK(depoPerfCounterSource() == DepoPerfCounterSource::TOKENS);
        depoPerfCounterSource() = DepoPerfCounterSource::KERNELS;

        // Accumulating only active (non-zero token) slices keeps exact decode tok/s.
        PowAndPerfResult decodeRef = make(500.0, 1.0, 100.0);
        decodeRef += make(600.0, 1.0, 120.0);
        CHECK(std::abs(decodeRef.getInstrPerSecond() - 550.0) < 1e-9);
        CHECK(std::abs(decodeRef.energyInJoules_ - 220.0) < 1e-9);
    }

    // Decode-only windows: the limit covers prefill and decode together.
    {
        const OptimizationCriterion c(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.05);
        // 1000 tok/s decode, 20000 prompt tok/s, 8 prompt tokens per token:
        // 1.0 ms decode + 0.4 ms prefill per token.
        auto decodeRef = make(1000.0, 1.0, 100.0);
        decodeRef.prefillPromptTokens_ = 20000.0;
        decodeRef.prefillSeconds_ = 1.0;
        decodeRef.promptTokensPerToken_ = 8.0;
        CHECK(std::abs(c.speed(decodeRef, decodeRef) - 1000.0 / 1.4) < 1e-6);

        auto withPrefill = [&](double decodeSpeed, double prefillSpeed) {
            auto r = make(1000.0 * decodeSpeed, 1.0, 80.0);
            r.prefillPromptTokens_ = 20000.0 * prefillSpeed;
            r.prefillSeconds_ = 1.0;
            return r;
        };
        CHECK(c.isFeasible(withPrefill(0.99, 0.90), decodeRef));    // 3.9% total loss
        CHECK(!c.isFeasible(withPrefill(0.99, 0.82), decodeRef));   // 6.5%, decode alone passes
        CHECK(c.isFeasible(withPrefill(0.94, 1.05), decodeRef));    // 3.1%, decode alone fails

        // Prefill not seen in the window: assume it slowed down as much as decode.
        CHECK(c.isFeasible(make(960.0, 1.0, 80.0), decodeRef));
        CHECK(!c.isFeasible(make(940.0, 1.0, 80.0), decodeRef));
        // Clock caps: prefill speed follows the clock.
        auto clockRef = decodeRef;
        clockRef.fullPrefillSpeedCap_ = 2850.0;
        clockRef.appliedPowerCapInWatts_ = 3150.0;                  // uncapped reads as the max clock: 100% speed
        auto unseen = make(990.0, 1.0, 80.0);
        unseen.appliedPowerCapInWatts_ = 2700.0;                    // 5% lower clock: 2.2% total loss
        CHECK(c.isFeasible(unseen, clockRef));
        unseen.appliedPowerCapInWatts_ = 2280.0;                    // 20% lower clock: 7.3%
        CHECK(!c.isFeasible(unseen, clockRef));
        CHECK(c.isFeasible(unseen, decodeRef));
        for (const double measured : {5000.0, 40000.0})             // one noisy prefill does not matter
        {
            unseen.prefillPromptTokens_ = measured;
            unseen.prefillSeconds_ = 1.0;
            unseen.appliedPowerCapInWatts_ = 2700.0;
            CHECK(c.isFeasible(unseen, clockRef));
            unseen.appliedPowerCapInWatts_ = 2280.0;
            CHECK(!c.isFeasible(unseen, clockRef));
        }
        CHECK(std::abs(c.speed(clockRef, clockRef) - c.speed(decodeRef, decodeRef)) < 1e-9);
        clockRef.appliedPowerCapInWatts_ = 2280.0;                  // --keep-cap reference: 80% prefill speed
        CHECK(std::abs(c.speed(clockRef, clockRef) - 1000.0 / 1.5) < 1e-6);
        // Reference without prefill: decode speed only.
        CHECK(c.speed(withPrefill(0.99, 0.50), ref) == 990.0);
        // Metrics without a limit are scored on decode alone.
        CHECK(OptimizationCriterion(TargetMetric::MIN_E).speed(decodeRef, decodeRef) == 1000.0);

        // Accumulated windows (testPhaseRepeats, poly validation) pool their prefill timing.
        auto pooled = withPrefill(1.0, 1.0);
        pooled += withPrefill(1.0, 0.5);
        pooled += make(1000.0, 1.0, 80.0);
        CHECK(std::abs(pooled.getPromptTokensPerSecond() - 15000.0) < 1e-6);
    }

    return TEST_RESULT();
}
