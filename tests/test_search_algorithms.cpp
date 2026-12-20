// Drives the search algorithms against a FakeDevice. No GPU/RAPL needed.
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <sys/wait.h>
#include <unistd.h>

#include "check.hpp"
#include "fake_device.hpp"
#include "eco.hpp"
#include "algorithms/linear_search.hpp"
#include "algorithms/golden_section_search.hpp"
#include "algorithms/polynomial_search.hpp"

namespace fs = std::filesystem;

// Perf is flat above the knee and falls quadratically below it.
static constexpr double KNEE_W = 175.0;
static constexpr double MAX_IPS = 1e9;

static double ipsOfCap(double cap)
{
    if (cap >= KNEE_W) return MAX_IPS;
    const double r = cap / KNEE_W;
    return MAX_IPS * r * r;
}

static double powerOfCap(double cap) { return 0.9 * cap; }

int main()
{
    // ParamsConfig reads ./config.yaml and Logger creates dirs in cwd.
    const fs::path tmp = fs::temp_directory_path() / ("split_search_test_" + std::to_string(getpid()));
    fs::create_directories(tmp);
    fs::copy_file(fs::path(SPLIT_SOURCE_DIR) / "config.yaml", tmp / "config.yaml");
    CHECK(chdir(tmp.c_str()) == 0);

    // Long-lived child so that waitpid(WNOHANG) leaves procStatus untouched.
    const pid_t child = fork();
    if (child == 0)
    {
        sleep(60);
        _exit(0);
    }

    const int samplingMs = 10;
    const int windowMs = 40;
    // Reference measured at max cap.
    const PowAndPerfResult reference(MAX_IPS, 1.0, 250.0, powerOfCap(250.0), powerOfCap(250.0), 0.0, 0.0);

    {
        auto dev = std::make_shared<FakeDevice>(100, 250, ipsOfCap, powerOfCap);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        Trigger trigger{ParamsConfig()};
        Logger logger("lin");
        // Wide limit to stay robust against ms-granularity timing noise.
        OptimizationCriterion crit(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.15);
        int procStatus = 1;
        LinearSearchAlgorithm lin;
        const unsigned best = lin(base, acc, trigger, crit, reference, procStatus, child,
                                  samplingMs, windowMs, logger);
        std::printf("linear: best=%u uW, calls=%zu\n", best, dev->setCalls().size());
        CHECK(best >= KNEE_W * 1e6 - 1);   // never below the knee
        CHECK(best <= 250e6 + 1);
        CHECK(dev->setCalls().size() >= 3);
        CHECK(dev->setCalls().size() < 11);  // stopped early after infeasible caps
        CHECK(dev->setCalls().front() == 250000000ul);
    }

    {
        auto dev = std::make_shared<FakeDevice>(100, 250, ipsOfCap, powerOfCap);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        Trigger trigger{ParamsConfig()};
        Logger logger("gss");
        OptimizationCriterion crit(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.15);
        int procStatus = 1;
        GoldenSectionSearchAlgorithm gss;
        const unsigned best = gss(base, acc, trigger, crit, reference, procStatus, child,
                                  samplingMs, windowMs, logger);
        std::printf("gss: best=%u uW, calls=%zu\n", best, dev->setCalls().size());
        CHECK(best >= 100000000u && best <= 250000000u);
        CHECK(!dev->setCalls().empty());
        for (auto c : dev->setCalls()) CHECK(c >= 100000000ul && c <= 250000000ul);
    }

    // GSS with MIN_E must return a cap it actually set on the device.
    {
        auto dev = std::make_shared<FakeDevice>(100, 250, ipsOfCap, powerOfCap);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        Trigger trigger{ParamsConfig()};
        Logger logger("gssmine");
        OptimizationCriterion crit(TargetMetric::MIN_E);
        int procStatus = 1;
        GoldenSectionSearchAlgorithm gss;
        const unsigned best = gss(base, acc, trigger, crit, reference, procStatus, child,
                                  samplingMs, windowMs, logger);
        std::printf("gss(MIN_E): best=%u uW, calls=%zu\n", best, dev->setCalls().size());
        CHECK(!dev->setCalls().empty());
        bool wasSet = false;
        for (auto c : dev->setCalls()) wasSet = wasSet || (c == best);
        CHECK(wasSet);
    }

    // Clock-cap mode: the same GSS on an SM clock range in MHz. Above ~2147 MHz the
    // micro-unit values no longer fit in an int, so this also guards against overflow.
    {
        auto ipsOfClock = [](double mhz) { return mhz >= 2300.0 ? MAX_IPS : MAX_IPS * mhz / 2300.0; };
        auto powerOfClock = [](double mhz) { const double r = mhz / 2880.0; return 40.0 + 240.0 * r * r; };
        auto dev = std::make_shared<FakeDevice>(1890, 2880, ipsOfClock, powerOfClock);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        Trigger trigger{ParamsConfig()};
        Logger logger("gssclock");
        OptimizationCriterion crit(TargetMetric::MIN_E_X_T);
        int procStatus = 1;
        const PowAndPerfResult clockRef(MAX_IPS, 1.0, 2880.0, powerOfClock(2880.0), powerOfClock(2880.0), 0.0, 0.0);
        GoldenSectionSearchAlgorithm gss;
        const unsigned long best = gss(base, acc, trigger, crit, clockRef, procStatus, child,
                                       samplingMs, windowMs, logger);
        std::printf("gss(clock): best=%lu (MHz x 1e6), calls=%zu\n", best, dev->setCalls().size());
        CHECK(dev->setCalls().size() == 8);
        for (auto c : dev->setCalls()) CHECK(c >= 1890000000ul && c <= 2880000000ul);
        CHECK(best >= 1890000000ul && best <= 2880000000ul);
        // EDP is lowest at the knee (2300 MHz); allow for timing noise in the fake counter.
        CHECK(best >= 2100000000ul && best <= 2550000000ul);
    }

    // A 100 MHz stop range on a 990 MHz range ends after 5 rounds: 6 tests.
    {
        auto ipsOfClock = [](double mhz) { return mhz >= 2300.0 ? MAX_IPS : MAX_IPS * mhz / 2300.0; };
        auto powerOfClock = [](double mhz) { const double r = mhz / 2880.0; return 40.0 + 240.0 * r * r; };
        auto dev = std::make_shared<FakeDevice>(1890, 2880, ipsOfClock, powerOfClock);
        dev->setSearchStopRange(100.0);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        Trigger trigger{ParamsConfig()};
        Logger logger("gssclockstop");
        OptimizationCriterion crit(TargetMetric::MIN_E_X_T);
        int procStatus = 1;
        const PowAndPerfResult clockRef(MAX_IPS, 1.0, 2880.0, powerOfClock(2880.0), powerOfClock(2880.0), 0.0, 0.0);
        GoldenSectionSearchAlgorithm gss;
        gss(base, acc, trigger, crit, clockRef, procStatus, child, samplingMs, windowMs, logger);
        std::printf("gss(clock, 100 MHz stop): calls=%zu\n", dev->setCalls().size());
        CHECK(dev->setCalls().size() == 6);
    }

    // 10% stop width gives 6 tests on every GPU regardless of its clock range.
    {
        auto ipsOfClock = [](double mhz) { return mhz >= 1200.0 ? MAX_IPS : MAX_IPS * mhz / 1200.0; };
        auto powerOfClock = [](double mhz) { const double r = mhz / 1410.0; return 40.0 + 240.0 * r * r; };
        auto devA100 = std::make_shared<FakeDevice>(846, 1410, ipsOfClock, powerOfClock);
        devA100->setSearchStopPercent(10.0);
        std::shared_ptr<Device> baseA100 = devA100;
        DeviceStateAccumulator accA100(baseA100);
        Trigger triggerA100{ParamsConfig()};
        Logger loggerA100("gssclockpct_a100");
        OptimizationCriterion crit(TargetMetric::MIN_E_X_T);
        int procStatus = 1;
        const PowAndPerfResult refA100(MAX_IPS, 1.0, 1410.0, powerOfClock(1410.0), powerOfClock(1410.0), 0.0, 0.0);
        GoldenSectionSearchAlgorithm gss;
        gss(baseA100, accA100, triggerA100, crit, refA100, procStatus, child, samplingMs, windowMs, loggerA100);
        std::printf("gss(clock A100, 10%% stop): calls=%zu\n", devA100->setCalls().size());
        CHECK(devA100->setCalls().size() == 6);

        auto ips4070 = [](double mhz) { return mhz >= 2300.0 ? MAX_IPS : MAX_IPS * mhz / 2300.0; };
        auto pwr4070 = [](double mhz) { const double r = mhz / 2895.0; return 40.0 + 240.0 * r * r; };
        auto dev4070 = std::make_shared<FakeDevice>(1890, 2895, ips4070, pwr4070);
        dev4070->setSearchStopPercent(10.0);
        std::shared_ptr<Device> base4070 = dev4070;
        DeviceStateAccumulator acc4070(base4070);
        Trigger trigger4070{ParamsConfig()};
        Logger logger4070("gssclockpct_4070");
        procStatus = 1;
        const PowAndPerfResult ref4070(MAX_IPS, 1.0, 2895.0, pwr4070(2895.0), pwr4070(2895.0), 0.0, 0.0);
        gss(base4070, acc4070, trigger4070, crit, ref4070, procStatus, child, samplingMs, windowMs, logger4070);
        std::printf("gss(clock 4070Ti, 10%% stop): calls=%zu\n", dev4070->setCalls().size());
        CHECK(dev4070->setCalls().size() == 6);
    }

    // Polynomial search on a clock range (MHz): values above INT_MAX in micro units.
    {
        auto ipsOfClock = [](double mhz) { return mhz >= 2300.0 ? MAX_IPS : MAX_IPS * mhz / 2300.0; };
        auto powerOfClock = [](double mhz) { const double r = mhz / 2880.0; return 40.0 + 240.0 * r * r; };
        auto dev = std::make_shared<FakeDevice>(1890, 2880, ipsOfClock, powerOfClock);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        Trigger trigger{ParamsConfig()};
        Logger logger("polyclock");
        OptimizationCriterion crit(TargetMetric::MIN_E_X_T);
        int procStatus = 1;
        const PowAndPerfResult clockRef(MAX_IPS, 1.0, 2880.0, powerOfClock(2880.0), powerOfClock(2880.0), 0.0, 0.0);
        PolynomialSearchAlgorithm poly;
        const unsigned long best = poly(base, acc, trigger, crit, clockRef, procStatus, child,
                                        samplingMs, windowMs, logger);
        std::printf("poly(clock): best=%lu, calls=%zu\n", best, dev->setCalls().size());
        CHECK(dev->setCalls().front() == 2880000000ul);
        for (auto c : dev->setCalls()) CHECK(c >= 1890000000ul && c <= 2880000000ul);
        CHECK(best >= 1890000000ul && best <= 2880000000ul);
    }

    // Polynomial search: 5 evenly spaced caps (highest first) plus one validation,
    // and the 15% performance limit holds for the cap it returns.
    {
        auto dev = std::make_shared<FakeDevice>(100, 250, ipsOfCap, powerOfCap);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        Trigger trigger{ParamsConfig()};
        Logger logger("poly");
        OptimizationCriterion crit(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.15);
        int procStatus = 1;
        PolynomialSearchAlgorithm poly;
        const unsigned best = poly(base, acc, trigger, crit, reference, procStatus, child,
                                   samplingMs, windowMs, logger);
        std::printf("poly: best=%u uW, calls=%zu\n", best, dev->setCalls().size());
        CHECK(dev->setCalls().size() == 6);
        CHECK(dev->setCalls()[0] == 250000000ul);
        CHECK(dev->setCalls()[4] == 100000000ul);
        for (auto c : dev->setCalls()) CHECK(c >= 100000000ul && c <= 250000000ul);
        // 15% loss on ips = (cap/175)^2 means cap >= 175*sqrt(0.85) ~ 161 W
        CHECK(best >= 158000000u && best <= 250000000u);
    }

    // Polynomial model selection on exact quadratics.
    {
        CHECK(PolynomialSearchAlgorithm::sampleCaps(100000000, 200000000).size() == 5);
        CHECK(PolynomialSearchAlgorithm::sampleCaps(100000000, 100000002).size() == 3);
        // E/instr has its minimum at 150 W; ips grows linearly with the cap.
        PolynomialSearchAlgorithm::QuadraticModel epi{1.0, -2.0, 2.0, 100.0, 200.0}; // min at z=0.5
        PolynomialSearchAlgorithm::QuadraticModel ips{0.5e9, 0.5e9, 0.0, 100.0, 200.0};
        const PowAndPerfResult ref(1e9, 1.0, 200.0, 200.0, 200.0, 0.0, 0.0);
        const int e = PolynomialSearchAlgorithm::predictBestCap(100000000, 200000000, epi, ips,
            OptimizationCriterion(TargetMetric::MIN_E), ref);
        CHECK(e >= 149000000 && e <= 151000000);
        // 10% limit: ips >= 0.9e9 means z >= 0.8, i.e. cap >= 180 W
        const int lim = PolynomialSearchAlgorithm::predictBestCap(100000000, 200000000, epi, ips,
            OptimizationCriterion(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.10), ref);
        CHECK(lim >= 180000000 && lim <= 181000000);
    }

    // Termination flag stops updateChildStatus and measureCandidate immediately.
    {
        auto dev = std::make_shared<FakeDevice>(100, 250, ipsOfCap, powerOfCap);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        Trigger trigger{ParamsConfig()};
        Logger logger("term");
        int procStatus = 1;
        requestTermination();
        updateChildStatus(child, procStatus);
        CHECK(procStatus == 0);
        procStatus = 1;
        SearchAlgorithm::measureCandidate(200000000ul, base, acc, trigger, reference,
                                          procStatus, child, samplingMs, windowMs, logger);
        CHECK(procStatus == 0);
        CHECK(dev->setCalls().empty());
        resetTerminationRequested();
        CHECK(!isTerminationRequested());
    }

    kill(child, SIGKILL);
    waitpid(child, nullptr, 0);
    fs::current_path("/");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    return TEST_RESULT();
}
