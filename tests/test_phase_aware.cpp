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

// With a power cap the GPU runs at the highest clock whose power stays below the cap, so the clocks of the phases differ.
static double clockAt(double watts, double (*power)(double))
{
    double mhz = SUSTAINED_MHZ;
    while (mhz > 1000.0 && power(mhz) > watts) mhz -= 5.0;
    return mhz;
}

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

    double seconds(double prefillMhz, double decodeMhz) const
    {
        return prefillSteps * prefillStepS * prefillStepTime(prefillMhz) + decodeSeconds(decodeMhz);
    }
    double joules(double prefillMhz, double decodeMhz) const
    {
        return prefillWatts(prefillMhz) * prefillSteps * prefillStepS * prefillStepTime(prefillMhz)
            + decodeWatts(decodeMhz) * decodeSeconds(decodeMhz);
    }
    double timeRatio(double mhz) const { return timeRatio(mhz, mhz); }
    double timeRatio(double prefillMhz, double decodeMhz) const { return seconds(prefillMhz, decodeMhz) / seconds(MAX_MHZ, MAX_MHZ); }
    double energyRatio(double prefillMhz, double decodeMhz) const { return joules(prefillMhz, decodeMhz) / joules(MAX_MHZ, MAX_MHZ); }
};

static const Workload LONG_PROMPTS {0.10, 0.008, 20, 60}; // ~80% prefill time, like RULER
static const Workload SHORT_PROMPTS {0.10, 0.008, 5, 160}; // ~28% prefill time, like LongBench
static const Workload BIG_BATCH {0.10, 0.008, 1, 1300, 128}; // 18 s of decode per batch: windows see very different numbers of requests, like Alpaca

// Every prefill step also generates tokens for the requests that already run, as vLLM's chunked prefill does.
class PhaseDevice : public Device
{
public:
    /// next: the workload from nextAtS seconds on.
    explicit PhaseDevice(const Workload& work, bool powerCaps = false, double nextAtS = 1e9, const Workload& next = {})
        : work_(work), next_(next), nextAtS_(nextAtS), powerCaps_(powerCaps), last_(Clock::now()) {}
    std::string getName() const override { return "PhaseDevice"; }
    std::pair<unsigned, unsigned> getMinMaxLimitInWatts() const override { return applySearchBounds(powerCaps_ ? POWER_RANGE : std::make_pair(210U, MAX_MHZ)); }
    static constexpr std::pair<unsigned, unsigned> POWER_RANGE {90, 285};
    double getPowerLimitInWatts() const override { return cap_; }
    void setPowerLimitInMicroWatts(unsigned long v) override { advance(); cap_ = std::round(v / 1e6); }
    void restoreDefaultLimits() override { advance(); cap_ = fullCap(); }
    void reset() override {}
    unsigned long long getPerfCounter() const override { self().advance(); return tokens_; }
    PhaseSteps getPhaseSteps() const override { self().advance(); return steps_; }
    // NVML reports an average; after a power cap it follows faster than after a clock cap.
    double getCurrentPowerInWatts(std::optional<Domain>) const override
    {
        self().advance();
        const auto& past = history_.front();
        return clock_ > past.first ? (joules_ - past.second) / (clock_ - past.first) : decodeWatts(mhz(false));
    }
    std::string getDeviceTypeString() const override { return "phase"; }
    void triggerPowerApiSample() override {}
    bool enableClockCapMode() override { return true; }
    bool isClockCapMode() const override { return !powerCaps_; }
    double powerSettleSeconds() const override { return powerCaps_ ? 0.0 : averageS(); }
    // With power caps every 10th reading fails.
    std::optional<unsigned> getCurrentSmClockMHz() const override
    {
        if (powerCaps_ && ++self().clockReadings_ % 10 == 0) return std::nullopt;
        return static_cast<unsigned>(std::min(mhz(step_ < work_.prefillSteps), SUSTAINED_MHZ));
    }
    std::optional<unsigned> getMaxSmClockMHz() const override { return MAX_MHZ; }

private:
    using Clock = std::chrono::steady_clock;
    PhaseDevice& self() const { return const_cast<PhaseDevice&>(*this); }

    double averageS() const { return powerCaps_ ? 0.5 : 1.0; }
    double fullCap() const { return powerCaps_ ? POWER_RANGE.second : MAX_MHZ; }
    double mhz(bool prefill) const { return powerCaps_ ? clockAt(cap_, prefill ? prefillWatts : decodeWatts) : cap_; }

    void advance()
    {
        const auto now = Clock::now();
        double left = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        while (left > 0.0)
        {
            const bool prefill = step_ < work_.prefillSteps;
            const double clock = mhz(prefill);
            const double full = prefill ? work_.prefillStepS * prefillStepTime(clock) : work_.decodeStepS
                * (decodeStepTime(clock) + SECONDS_PER_REQUEST * std::round(work_.running(step_ - work_.prefillSteps)));
            const double used = std::min(left, stepLeft_ * full);
            stepLeft_ -= used / full;
            stepRun_ += used;
            clock_ += used;
            joules_ += used * (prefill ? prefillWatts(clock) : decodeWatts(clock));
            left -= used;
            if (stepLeft_ > 1e-9) break;
            if (prefill) { steps_.prefillSeconds += stepRun_; steps_.promptTokens += 8192; tokens_ += 4; }
            else { steps_.decodeSeconds += stepRun_; steps_.decodeSteps += 1;
                steps_.decodeRequests += std::round(work_.running(step_ - work_.prefillSteps)); tokens_ += 8; }
            step_ = (step_ + 1) % (work_.prefillSteps + work_.decodeSteps);
            stepLeft_ = 1.0;
            stepRun_ = 0.0;
            if (clock_ >= nextAtS_ && step_ == 0) { work_ = next_; nextAtS_ = 1e9; }
        }
        history_.push_back({clock_, joules_});
        while (history_.size() > 1 && clock_ - history_[1].first >= averageS()) history_.pop_front();
    }

    Workload work_, next_;
    double nextAtS_;
    bool powerCaps_;
    unsigned clockReadings_ {0};
    double cap_ {fullCap()};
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
        model.setTotal({0.0, work.prefillSteps * 8192.0, 0.0, static_cast<double>(work.decodeSteps), work.decodeRequests()});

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

    // With power caps only the measured clock counts, not the cap: two caps can give the same clock.
    {
        auto full = reference;
        full.appliedPowerCapInWatts_ = 285.0;
        full.clockMHz_ = SUSTAINED_MHZ;
        PhaseModel model;
        model.start(full, 0.0, full.phaseSteps_);
        std::vector<PowAndPerfResult> capped = tests;
        capped.push_back(window(2300, 5, 100, 60));
        for (std::size_t i = 0; i < capped.size(); ++i)
        {
            capped[i].clockMHz_ = capped[i].appliedPowerCapInWatts_;
            capped[i].appliedPowerCapInWatts_ = 100.0 + 10.0 * i;
            model.addWindow(capped[i]);
        }
        for (const auto& test : capped)
        {
            const double time = full.getInstrPerSecond() / model.correct(test, full).getInstrPerSecond();
            const auto batch = [](double mhz) { return 20 * 0.10 * prefillStepTime(mhz) + 60 * 0.008 * (decodeStepTime(mhz) + SECONDS_PER_REQUEST * 120); };
            CHECK(near(time, batch(test.clockMHz_) / batch(SUSTAINED_MHZ), 1e-6));
        }
    }

    // The next search starts from zero: other work and a slower decode since the last one change everything.
    {
        PhaseModel model;
        model.start(reference, SUSTAINED_MHZ, reference.phaseSteps_);
        for (const auto& test : tests) model.addWindow(test);
        const PhaseSteps before {500.0, 1e7, 900.0, 9e4, 9e5};
        const auto next = window(MAX_MHZ, 2, 400, 30);
        model.start(next, SUSTAINED_MHZ, before + next.phaseSteps_);
        CHECK(near(model.work().promptTokens, 2 * 8192.0, 1e-3));
        CHECK(near(model.prefillSeconds(MAX_MHZ), next.phaseSteps_.prefillSeconds, 1e-6));
        CHECK(near(model.decodeSeconds(MAX_MHZ), next.phaseSteps_.decodeSeconds, 1e-6));
        const auto test = window(2000, 1, 300, 30);
        model.addWindow(test);
        model.setTotal(before + next.phaseSteps_ + test.phaseSteps_);
        CHECK(near(model.work().decodeSteps, 700.0, 1e-3));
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

// What a cap is worth to the metric; lower is better.
static double cost(const Workload& work, TargetMetric metric, double cap, bool powerCaps)
{
    const double prefillMhz = powerCaps ? clockAt(cap, prefillWatts) : cap, decodeMhz = powerCaps ? clockAt(cap, decodeWatts) : cap;
    const double t = work.timeRatio(prefillMhz, decodeMhz), e = work.energyRatio(prefillMhz, decodeMhz);
    switch (metric)
    {
        case TargetMetric::MIN_E: return e;
        case TargetMetric::MIN_E_X_T: return std::sqrt(e * t);
        case TargetMetric::MIN_M_PLUS: return 0.5 * (e + t);
        case TargetMetric::MIN_E_WITH_PERF_LIMIT: return t > 1.0 / 0.9 + 0.015 ? 9.0 : e;
    }
    return 0.0;
}

static void writeConfig(int repeatS = 0)
{
    std::ofstream("config.yaml") << "msPause: 20\npercentStep: 5\nidleCheckTime: 1\nnumIterations: 1\n"
        "perfDropStopCondition: 250\nk: 2.0\ndoWaitPhase: 0\nreferenceRunMultiplier: 1\ntargetMetric: 0\n"
        "reducedPowerCapRange: 0\npowerSampleOn: 1\npowerLog: 1\noptimizationDelay: 0\n"
        "repeatTuningPeriodInSec: " << repeatS << "\nmsTestPhasePeriod: 2400\n";
}

static double search(std::shared_ptr<PhaseDevice> device, TargetMetric metric, SearchType type, int appSeconds, int repeatS)
{
    writeConfig(repeatS);
    Eco eco(device);
    CHECK(eco.enablePhaseAware());
    char name[] = "test", app[] = "sleep";
    std::string seconds = std::to_string(appSeconds);
    char* argv[] = {name, app, seconds.data(), nullptr};
    eco.runAppWithSearch(argv, metric, type, 3, 0.1);
    return eco.lastPerGpuCapsWatts().empty() ? 0.0 : eco.lastPerGpuCapsWatts().front();
}

// Compares the held cap with the best one of the search range.
static void checkHeld(const char* name, const Workload& work, TargetMetric metric, double held, bool powerCaps)
{
    const double lowest = powerCaps ? PhaseDevice::POWER_RANGE.first : 0.6 * MAX_MHZ, step = powerCaps ? 1.0 : 5.0;
    const double highest = powerCaps ? PhaseDevice::POWER_RANGE.second : SUSTAINED_MHZ;
    double best = highest;
    for (double cap = lowest; cap <= highest; cap += step)
    {
        if (cost(work, metric, cap, powerCaps) < cost(work, metric, best, powerCaps)) best = cap;
    }
    const double loss = 100.0 * (cost(work, metric, held, powerCaps) - cost(work, metric, best, powerCaps));
    std::fprintf(stderr, "%s: held %g, best %g %s, %.2f points worse\n", name, held, best, powerCaps ? "W" : "MHz", loss);
    // GSS stops at steps of about 90 MHz or 10 W, so with a limit, or with the best cap at the end of the
    // range, it can stop that far away.
    CHECK(loss < (metric == TargetMetric::MIN_E_WITH_PERF_LIMIT ? 5.0 : powerCaps ? 3.0 : 2.0));
}

static void testSearch(const char* name, const Workload& work, TargetMetric metric, SearchType type, bool powerCaps = false)
{
    const double held = search(std::make_shared<PhaseDevice>(work, powerCaps), metric, type, 24, 0);
    checkHeld(name, work, metric, held, powerCaps);
}

// The workload changes during the first search's execution phase; the second search has to follow.
static void testRetuning(const char* name, const Workload& before, const Workload& after, TargetMetric metric)
{
    const double held = search(std::make_shared<PhaseDevice>(before, false, 23.0, after), metric, SearchType::GOLDEN_SECTION_SEARCH, 52, 3);
    checkHeld(name, after, metric, held, false);
}

// TEST ONLY: a quadratic with a negative part, and f^3, must be found exactly from windows on that curve.
static void testPowerCurves()
{
    const auto quadratic = [](double x) { return 220.0 - 330.0 * x + 260.0 * x * x; };
    const auto cubic = [](double x) { return 60.0 + 90.0 * x * x * x; };
    const auto fits = [](const char* name, const auto& power) {
        setenv("DEPO_POWER_CURVE", name, 1);
        const auto at = [&](double mhz) { auto w = window(mhz, 5, 100, 8); w.averageCorePowerInWatts_ = power(ratio(mhz)); return w; };
        const auto reference = at(SUSTAINED_MHZ);
        PhaseModel model;
        model.start(reference, SUSTAINED_MHZ, reference.phaseSteps_);
        CHECK(near(model.watts(SUSTAINED_MHZ), power(1.0), 1e-6));
        for (const double mhz : {2077.0, 2215.0, 2439.0, 2301.0}) model.addWindow(at(mhz));
        for (const double mhz : {1900.0, 2215.0, 2700.0}) CHECK(near(model.watts(mhz), power(ratio(mhz)), 1e-5));
        unsetenv("DEPO_POWER_CURVE");
    };
    fits("quadratic", quadratic);
    fits("f3", cubic);
}

int main()
{
    Eco::blockTerminationSignals();
    testModel();
    testPowerCurves();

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
        {"power caps, long prompts, energy", [&](const char* n) { testSearch(n, LONG_PROMPTS, TargetMetric::MIN_E, GSS, true); }},
        {"power caps, long prompts, EDS", [&](const char* n) { testSearch(n, LONG_PROMPTS, TargetMetric::MIN_M_PLUS, GSS, true); }},
        {"power caps, short prompts, EDS", [&](const char* n) { testSearch(n, SHORT_PROMPTS, TargetMetric::MIN_M_PLUS, GSS, true); }},
        {"power caps, short prompts, EDP", [&](const char* n) { testSearch(n, SHORT_PROMPTS, TargetMetric::MIN_E_X_T, GSS, true); }},
        {"power caps, big batch, EDS", [&](const char* n) { testSearch(n, BIG_BATCH, TargetMetric::MIN_M_PLUS, GSS, true); }},
        {"re-tuning, long to short prompts, EDS", [&](const char* n) { testRetuning(n, LONG_PROMPTS, SHORT_PROMPTS, TargetMetric::MIN_M_PLUS); }},
        {"re-tuning, short to long prompts, EDS", [&](const char* n) { testRetuning(n, SHORT_PROMPTS, LONG_PROMPTS, TargetMetric::MIN_M_PLUS); }},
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
