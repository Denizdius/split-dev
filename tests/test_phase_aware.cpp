// Phase-aware scoring (--phase-aware): the model on exact numbers, and whole DEPO searches on a
// simulated GPU whose windows hold very different amounts of prefill and decode. No GPU needed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "check.hpp"
#include "eco.hpp"

namespace fs = std::filesystem;

static constexpr double SUSTAINED_MHZ = 2800.0;
static constexpr unsigned MAX_MHZ = 3090;

static double ratio(double mhz) { return std::min(mhz, SUSTAINED_MHZ) / SUSTAINED_MHZ; }
static double prefillStepTime(double mhz) { return 0.1 + 0.9 / ratio(mhz); } // relative; mostly compute
static double decodeStepTime(double mhz) { return 0.9 + 0.1 * std::pow(ratio(mhz), -3.0); } // relative; mostly memory near full speed
static double decodeWatts(double mhz) { return 50.0 + 100.0 * std::pow(ratio(mhz), 3.0); }
static double prefillWatts(double mhz) { return 20.0 + 190.0 * std::pow(ratio(mhz), 3.0); } // 1.4 x decode at full speed, 0.98 x at 1900 MHz

static constexpr double SECONDS_PER_REQUEST = 0.01; // relative to a decode step

// A batch of long prompts: prefill steps of 8192 tokens, then decode steps, and again.
struct Workload
{
    double prefillStepS, decodeStepS; // at full clock
    int prefillSteps, decodeSteps;    // per batch
    int requests {8};                 // running after prefill; they finish one by one until a quarter is left

    double running(int decodeStep) const { return requests * (1.0 - 0.75 * decodeStep / decodeSteps); }
    double decodeRequests() const
    {
        double sum = 0.0;
        for (int i = 0; i < decodeSteps; ++i) sum += std::round(running(i));
        return sum;
    }
    // Every running request adds to the time of a step, whatever the clock.
    double decodeSeconds(double mhz) const
    {
        return decodeStepS * (decodeSteps * decodeStepTime(mhz) + SECONDS_PER_REQUEST * decodeRequests());
    }

    double seconds(double mhz) const
    {
        return prefillSteps * prefillStepS * prefillStepTime(mhz) + decodeSeconds(mhz);
    }
    double joules(double mhz) const
    {
        return prefillWatts(mhz) * prefillSteps * prefillStepS * prefillStepTime(mhz)
            + decodeWatts(mhz) * decodeSeconds(mhz);
    }
    double timeRatio(double mhz) const { return seconds(mhz) / seconds(MAX_MHZ); }
    double energyRatio(double mhz) const { return joules(mhz) / joules(MAX_MHZ); }
};

static const Workload LONG_PROMPTS {0.10, 0.008, 20, 60}; // ~80% prefill time, like RULER
static const Workload SHORT_PROMPTS {0.10, 0.008, 5, 160}; // ~28% prefill time, like LongBench
static const Workload BIG_BATCH {0.10, 0.008, 1, 1300, 128}; // 18 s of decode per batch: windows see very different numbers of requests, like Alpaca

// Every prefill step also generates tokens for the requests that already run, as vLLM's chunked prefill does.
class PhaseDevice : public Device
{
public:
    explicit PhaseDevice(const Workload& work) : work_(work), last_(Clock::now()) { stepLeft_ = 1.0; }
    std::string getName() const override { return "PhaseDevice"; }
    std::pair<unsigned, unsigned> getMinMaxLimitInWatts() const override { return applySearchBounds({210, MAX_MHZ}); }
    double getPowerLimitInWatts() const override { return cap_; }
    void setPowerLimitInMicroWatts(unsigned long v) override { advance(); cap_ = std::round(v / 1e6); }
    void restoreDefaultLimits() override { advance(); cap_ = MAX_MHZ; }
    void reset() override {}
    unsigned long long getPerfCounter() const override { self().advance(); return tokens_; }
    PhaseSteps getPhaseSteps() const override { self().advance(); return steps_; }
    // Average of the last second, as NVML reports it.
    double getCurrentPowerInWatts(std::optional<Domain>) const override
    {
        self().advance();
        const auto& past = history_.front();
        return clock_ > past.first ? (joules_ - past.second) / (clock_ - past.first) : decodeWatts(cap_);
    }
    std::string getDeviceTypeString() const override { return "phase"; }
    void triggerPowerApiSample() override {}
    bool enableClockCapMode() override { return true; }
    bool isClockCapMode() const override { return true; }
    double powerSettleSeconds() const override { return 1.0; }
    std::optional<unsigned> getCurrentSmClockMHz() const override { return static_cast<unsigned>(std::min(cap_, SUSTAINED_MHZ)); }
    std::optional<unsigned> getMaxSmClockMHz() const override { return MAX_MHZ; }

private:
    using Clock = std::chrono::steady_clock;
    PhaseDevice& self() const { return const_cast<PhaseDevice&>(*this); }

    void advance()
    {
        const auto now = Clock::now();
        double left = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        while (left > 0.0)
        {
            const bool prefill = step_ < work_.prefillSteps;
            const double full = prefill ? work_.prefillStepS * prefillStepTime(cap_) : work_.decodeStepS
                * (decodeStepTime(cap_) + SECONDS_PER_REQUEST * std::round(work_.running(step_ - work_.prefillSteps)));
            const double used = std::min(left, stepLeft_ * full);
            stepLeft_ -= used / full;
            stepRun_ += used;
            clock_ += used;
            joules_ += used * (prefill ? prefillWatts(cap_) : decodeWatts(cap_));
            left -= used;
            if (stepLeft_ > 1e-9) break;
            if (prefill) { steps_.prefillSeconds += stepRun_; steps_.promptTokens += 8192; tokens_ += 4; }
            else { steps_.decodeSeconds += stepRun_; steps_.decodeSteps += 1;
                steps_.decodeRequests += std::round(work_.running(step_ - work_.prefillSteps)); tokens_ += 8; }
            step_ = (step_ + 1) % (work_.prefillSteps + work_.decodeSteps);
            stepLeft_ = 1.0;
            stepRun_ = 0.0;
        }
        history_.push_back({clock_, joules_});
        while (history_.size() > 1 && clock_ - history_[1].first >= 1.0) history_.pop_front();
    }

    Workload work_;
    double cap_ {MAX_MHZ};
    int step_ {0};
    double stepLeft_ {1.0}, stepRun_ {0.0};
    double clock_ {0.0}, joules_ {0.0};
    unsigned long long tokens_ {0};
    PhaseSteps steps_;
    std::deque<std::pair<double, double>> history_ {{0.0, 0.0}};
    Clock::time_point last_;
};

// A window with exact numbers, as if measured at this clock with this much of each phase. Both phases draw
// the power of decode here, because DEPO fits one power curve.
static PowAndPerfResult window(double mhz, double prefillSteps, double decodeSteps, double running)
{
    PowAndPerfResult result;
    result.appliedPowerCapInWatts_ = mhz;
    const double prefill = prefillSteps * 0.10 * prefillStepTime(mhz);
    const double decode = decodeSteps * 0.008 * (decodeStepTime(mhz) + SECONDS_PER_REQUEST * running);
    result.phaseSteps_ = {prefill, prefillSteps * 8192, decode, decodeSteps, decodeSteps * running};
    result.periodInSeconds_ = prefill + decode;
    result.instructionsCount_ = 4 * prefillSteps + 8 * decodeSteps;
    result.averageCorePowerInWatts_ = decodeWatts(mhz);
    result.energyInJoules_ = result.averageCorePowerInWatts_ * result.periodInSeconds_;
    return result;
}

static bool near(double value, double expected, double tolerance)
{
    const bool ok = std::abs(value - expected) <= tolerance;
    if (!ok) std::fprintf(stderr, "got %g, expected %g\n", value, expected);
    return ok;
}

static void testModel()
{
    const auto reference = window(MAX_MHZ, 20, 60, 120);
    // One phase only, and very different numbers of running requests.
    const std::vector<PowAndPerfResult> tests {window(2300, 0, 300, 40), window(2000, 30, 0, 0), window(1900, 10, 100, 128), window(2500, 0, 200, 90)};

    for (const auto& work : {LONG_PROMPTS, SHORT_PROMPTS, BIG_BATCH})
    {
        PhaseModel model;
        model.start(reference, SUSTAINED_MHZ, reference.phaseSteps_);
        for (const auto& test : tests) model.addWindow(test);
        model.setWork({0.0, work.prefillSteps * 8192.0, 0.0, static_cast<double>(work.decodeSteps), work.decodeRequests()});

        for (const double mhz : {1900.0, 2500.0, SUSTAINED_MHZ}) CHECK(near(model.watts(mhz), decodeWatts(mhz), 1e-6));
        // Every window gives the job's time and energy, also those that saw only one phase.
        for (const auto& test : tests)
        {
            const auto corrected = model.correct(test, reference);
            const double mhz = test.appliedPowerCapInWatts_;
            CHECK(near(reference.getInstrPerSecond() / corrected.getInstrPerSecond(), work.timeRatio(mhz), 1e-6));
            const double energy = work.timeRatio(mhz) * decodeWatts(mhz) / decodeWatts(MAX_MHZ);
            CHECK(near(corrected.getEnergyPerInstr() / reference.getEnergyPerInstr(), energy, 1e-6));
            CHECK(near(model.correct(corrected, reference).getInstrPerSecond(), corrected.getInstrPerSecond(), 1e-9)); // corrected once
        }
        const auto same = model.correct(reference, reference);
        CHECK(near(same.getInstrPerSecond(), reference.getInstrPerSecond(), 1e-9));
        CHECK(near(same.getEnergyPerInstr(), reference.getEnergyPerInstr(), 1e-9));
    }

    // Prefill only before the search: its speed then follows the clock.
    {
        const auto decodeReference = window(MAX_MHZ, 0, 300, 8);
        PhaseModel model;
        model.start(decodeReference, SUSTAINED_MHZ, {2.0, 20 * 8192.0, 2.4, 300, 2400});
        model.addWindow(window(1400, 0, 300, 8));
        CHECK(near(model.prefillSeconds(MAX_MHZ), 2.0, 1e-9));
        CHECK(near(model.prefillSeconds(1400), 4.0, 1e-9));

        // A few prompt tokens in one capped window, far slower per token, must not change the picture.
        auto sliver = window(1400, 0, 300, 8);
        sliver.phaseSteps_.prefillSeconds = 0.04;
        sliver.phaseSteps_.promptTokens = 11;
        model.addWindow(sliver);
        CHECK(near(model.prefillSeconds(1400), 4.0, 0.2));
    }

    // An idle window (no steps, little power) does not change the power curve.
    {
        PhaseModel model;
        model.start(reference, SUSTAINED_MHZ, reference.phaseSteps_);
        for (const auto& test : tests) model.addWindow(test);
        auto idle = window(2100, 0, 0, 0);
        idle.periodInSeconds_ = 3.2;
        idle.averageCorePowerInWatts_ = 15.0;
        model.addWindow(idle);
        CHECK(near(model.watts(2100), decodeWatts(2100), 1e-6));
    }

    // Without step data a window stays as measured.
    PhaseModel empty;
    PowAndPerfResult plain(100.0, 2.0, 2000.0, 300.0, 150.0, 0.0, 0.0);
    empty.start(plain, SUSTAINED_MHZ, {});
    CHECK(empty.correct(plain, plain).getInstrPerSecond() == 50.0);
}

// What a clock is worth to the metric; lower is better.
static double cost(const Workload& work, TargetMetric metric, double mhz)
{
    const double t = work.timeRatio(mhz), e = work.energyRatio(mhz);
    switch (metric)
    {
        case TargetMetric::MIN_E: return e;
        case TargetMetric::MIN_E_X_T: return std::sqrt(e * t);
        case TargetMetric::MIN_M_PLUS: return 0.5 * (e + t);
        case TargetMetric::MIN_E_WITH_PERF_LIMIT: return t > 1.0 / 0.9 + 0.015 ? 9.0 : e;
    }
    return 0.0;
}

static void writeConfig()
{
    std::ofstream("config.yaml") << "msPause: 20\npercentStep: 5\nidleCheckTime: 1\nnumIterations: 1\n"
        "perfDropStopCondition: 250\nk: 2.0\ndoWaitPhase: 0\nreferenceRunMultiplier: 1\ntargetMetric: 0\n"
        "reducedPowerCapRange: 0\npowerSampleOn: 1\npowerLog: 1\noptimizationDelay: 0\n"
        "repeatTuningPeriodInSec: 0\nmsTestPhasePeriod: 2400\n";
}

static double search(const Workload& work, TargetMetric metric, SearchType type)
{
    writeConfig();
    Eco eco(std::make_shared<PhaseDevice>(work));
    CHECK(eco.enablePhaseAware());
    char name[] = "test", app[] = "sleep", seconds[] = "24";
    char* argv[] = {name, app, seconds, nullptr};
    eco.runAppWithSearch(argv, metric, type, 3, 0.1);
    return eco.lastPerGpuCapsWatts().empty() ? 0.0 : eco.lastPerGpuCapsWatts().front();
}

// Runs one search and compares the held clock with the best one between 60% and full speed.
static void testSearch(const char* name, const Workload& work, TargetMetric metric, SearchType type)
{
    double best = MAX_MHZ;
    for (double mhz = 0.6 * MAX_MHZ; mhz <= SUSTAINED_MHZ; mhz += 5.0)
    {
        if (cost(work, metric, mhz) < cost(work, metric, best)) best = mhz;
    }
    const double held = search(work, metric, type);
    const double loss = 100.0 * (cost(work, metric, held) - cost(work, metric, best));
    std::fprintf(stderr, "%s: held %g MHz, best %g MHz, %.2f points worse\n", name, held, best, loss);
    // GSS stops at steps of about 90 MHz, so with a limit it can stop that far above the best clock.
    CHECK(loss < (metric == TargetMetric::MIN_E_WITH_PERF_LIMIT ? 5.0 : 2.0));
}

int main()
{
    Eco::blockTerminationSignals();
    testModel();

    const fs::path tmp = fs::temp_directory_path() / ("split_phase_test_" + std::to_string(getpid()));
    fs::create_directories(tmp);
    CHECK(chdir(tmp.c_str()) == 0);
    writeConfig();
    depoPerfCounterSource() = DepoPerfCounterSource::KERNELS;
    CHECK(!Eco(std::make_shared<PhaseDevice>(LONG_PROMPTS)).enablePhaseAware());
    depoPerfCounterSource() = DepoPerfCounterSource::TOKENS;

    const auto GSS = SearchType::GOLDEN_SECTION_SEARCH;
    const std::vector<std::pair<const char*, std::function<void(const char*)>>> cases {
        {"long prompts, energy", [&](const char* n) { testSearch(n, LONG_PROMPTS, TargetMetric::MIN_E, GSS); }},
        {"long prompts, EDP", [&](const char* n) { testSearch(n, LONG_PROMPTS, TargetMetric::MIN_E_X_T, GSS); }},
        {"long prompts, EDS", [&](const char* n) { testSearch(n, LONG_PROMPTS, TargetMetric::MIN_M_PLUS, GSS); }},
        {"long prompts, 10% limit", [&](const char* n) { testSearch(n, LONG_PROMPTS, TargetMetric::MIN_E_WITH_PERF_LIMIT, GSS); }},
        {"long prompts, EDS, polynomial", [&](const char* n) { testSearch(n, LONG_PROMPTS, TargetMetric::MIN_M_PLUS, SearchType::POLYNOMIAL_SEARCH); }},
        {"short prompts, energy", [&](const char* n) { testSearch(n, SHORT_PROMPTS, TargetMetric::MIN_E, GSS); }},
        {"short prompts, EDS", [&](const char* n) { testSearch(n, SHORT_PROMPTS, TargetMetric::MIN_M_PLUS, GSS); }},
        {"big batch, EDS", [&](const char* n) { testSearch(n, BIG_BATCH, TargetMetric::MIN_M_PLUS, GSS); }},
        {"big batch, energy", [&](const char* n) { testSearch(n, BIG_BATCH, TargetMetric::MIN_E, GSS); }},
        {"short prompts, 10% limit", [&](const char* n) { testSearch(n, SHORT_PROMPTS, TargetMetric::MIN_E_WITH_PERF_LIMIT, GSS); }},
    };
    // The searches mostly sleep, so all of them run at once, each in its own process and directory.
    std::vector<pid_t> children;
    for (const auto& [name, run] : cases)
    {
        const fs::path dir = tmp / std::to_string(children.size());
        fs::create_directories(dir);
        const pid_t pid = fork();
        if (pid == 0)
        {
            CHECK(chdir(dir.c_str()) == 0);
            CHECK(freopen("log.txt", "w", stdout) != nullptr);
            run(name);
            std::fflush(nullptr);
            _exit(TEST_RESULT());
        }
        children.push_back(pid);
    }
    for (const pid_t pid : children)
    {
        int status = 1;
        waitpid(pid, &status, 0);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    fs::current_path("/");
    std::error_code ec;
    if (!getenv("KEEP_LOGS")) fs::remove_all(tmp, ec);
    return TEST_RESULT();
}
