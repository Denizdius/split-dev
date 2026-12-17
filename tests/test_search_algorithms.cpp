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

    kill(child, SIGKILL);
    waitpid(child, nullptr, 0);
    fs::current_path("/");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    return TEST_RESULT();
}
