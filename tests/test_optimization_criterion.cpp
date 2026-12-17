// Unit tests for OptimizationCriterion. No hardware required.
#include <limits>
#include "check.hpp"
#include "optimization_criterion.hpp"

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

    // MIN_M_PLUS compares myPlusMetric_ (lower wins).
    // NOTE: myPlusMetric_ is never computed by the library (stays at 1.0), so
    // only the raw comparison on explicitly set values is exercised here.
    {
        OptimizationCriterion c(TargetMetric::MIN_M_PLUS);
        auto a = make(1000.0, 1.0, 100.0);
        auto b = make(1000.0, 1.0, 100.0);
        b.myPlusMetric_ = 0.5;
        CHECK(c.isBetter(a, b, ref));
        CHECK(!c.isBetter(b, a, ref));
    }

    return TEST_RESULT();
}
