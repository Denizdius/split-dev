// Runs the whole DEPO search loop (Eco) with golden-section search on a simulated GPU with clock caps.
// No GPU needed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

#include "check.hpp"
#include "eco.hpp"

namespace fs = std::filesystem;

static constexpr double SUSTAINED_MHZ = 2857.0;
static constexpr unsigned MAX_MHZ = 3090;

// Repeats prefill -> decode. Prefill speed is proportional to the clock, decode speed to clock^decodeExponent.
class ClockDevice : public Device
{
public:
    ClockDevice(double prefillS, double decodeS, double decodeExponent) :
        prefillS_(prefillS), decodeS_(decodeS), exponent_(decodeExponent), last_(Clock::now()) {}

    std::string getName() const override { return "ClockDevice"; }
    std::pair<unsigned, unsigned> getMinMaxLimitInWatts() const override { return applySearchBounds({210, MAX_MHZ}); }
    double getPowerLimitInWatts() const override { return cap_; }
    void setPowerLimitInMicroWatts(unsigned long v) override { advance(); cap_ = std::round(v / 1e6); }
    void restoreDefaultLimits() override { advance(); cap_ = MAX_MHZ; }
    void reset() override {}
    unsigned long long getPerfCounter() const override
    {
        const_cast<ClockDevice*>(this)->advance();
        return static_cast<unsigned long long>(tokens_);
    }
    std::optional<DepoPromptState> getPromptState() const override
    {
        const_cast<ClockDevice*>(this)->advance();
        return DepoPromptState {static_cast<unsigned long long>(promptTokens_), 8, prefillSeconds_, 0, 0};
    }
    double getCurrentPowerInWatts(std::optional<Domain>) const override { return 30.0 + 170.0 * std::pow(clock() / SUSTAINED_MHZ, 2.5); }
    std::string getDeviceTypeString() const override { return "clock"; }
    void triggerPowerApiSample() override {}
    bool enableClockCapMode() override { return true; }
    bool isClockCapMode() const override { return true; }
    double powerSettleSeconds() const override { return 0.0; } // this device reports the power of the moment
    std::optional<unsigned> getCurrentSmClockMHz() const override { return static_cast<unsigned>(clock()); }
    std::optional<unsigned> getMaxSmClockMHz() const override { return MAX_MHZ; }

private:
    using Clock = std::chrono::steady_clock;
    double clock() const { return std::min(cap_, SUSTAINED_MHZ); }

    void advance()
    {
        const auto now = Clock::now();
        double left = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        const double ratio = clock() / SUSTAINED_MHZ;
        while (left > 0.0)
        {
            const bool prefill = prefillS_ > 0.0 && inPrefill_;
            const double nominal = prefill ? prefillS_ : decodeS_;
            const double speed = prefill ? ratio : std::pow(ratio, exponent_);
            const double need = (1.0 - progress_) * nominal / speed;
            const double used = std::min(left, need);
            if (prefill) prefillRun_ += used;
            else tokens_ += used * speed * 1e5;
            progress_ += used * speed / nominal;
            left -= used;
            if (used < need) continue;
            if (prefill) { promptTokens_ += 1e4; prefillSeconds_ += prefillRun_; prefillRun_ = 0.0; }
            inPrefill_ = !inPrefill_;
            progress_ = 0.0;
        }
    }

    double prefillS_, decodeS_, exponent_;
    double cap_ {MAX_MHZ};
    double tokens_ {0.0}, promptTokens_ {0.0}, prefillSeconds_ {0.0}, prefillRun_ {0.0};
    bool inPrefill_ {true};
    double progress_ {0.0};
    Clock::time_point last_;
};

static void writeConfig(const std::string& overrides)
{
    std::ofstream("config.yaml") << "msPause: 10\npercentStep: 5\nidleCheckTime: 1\nnumIterations: 1\n"
        "perfDropStopCondition: 250\nk: 2.0\ndoWaitPhase: 0\nreferenceRunMultiplier: 1\n"
        "targetMetric: 0\nreducedPowerCapRange: 0\npowerSampleOn: 1\npowerLog: 1\noptimizationDelay: 0\n" << overrides;
}

// Searches with a 5% performance limit while `sleep seconds` runs. Returns the last clock held.
static double search(std::shared_ptr<ClockDevice> device, bool keepCap, bool decodeOnly, const char* seconds)
{
    Eco eco(device);
    if (keepCap) eco.enableKeepCap();
    if (decodeOnly) CHECK(eco.enableDecodeOnlyWindows());
    char name[] = "test", app[] = "sleep";
    std::string duration(seconds);
    char* argv[] = {name, app, duration.data(), nullptr};
    eco.runAppWithSearch(argv, TargetMetric::MIN_E_WITH_PERF_LIMIT, SearchType::GOLDEN_SECTION_SEARCH, 3, 0.05);
    CHECK(eco.lastPerGpuCapsWatts().size() == 1);
    return eco.lastPerGpuCapsWatts().empty() ? 0.0 : eco.lastPerGpuCapsWatts().front();
}

int main()
{
    Eco::blockTerminationSignals();
    const fs::path tmp = fs::temp_directory_path() / ("split_eco_search_test_" + std::to_string(getpid()));
    fs::create_directories(tmp);
    CHECK(chdir(tmp.c_str()) == 0);
    depoPerfCounterSource() = DepoPerfCounterSource::TOKENS;

    // --keep-cap with re-tuning: the 5% limit (about 2580 MHz here) holds for all searches together.
    // Judged against the kept cap instead, five searches end below 2250 MHz.
    {
        writeConfig("repeatTuningPeriodInSec: 1\nmsTestPhasePeriod: 300\n");
        const double held = search(std::make_shared<ClockDevice>(0.0, 0.3, 0.5), true, false, "17");
        std::fprintf(stderr, "keep-cap: held %g MHz\n", held);
        CHECK(held >= 2400.0);
    }

    // A fixed top below the sustained clock: prefill is half of the time and proportional to the
    // clock, so every clock up to 2400 MHz loses about 9% or more and none may be held.
    {
        writeConfig("repeatTuningPeriodInSec: 0\nmsTestPhasePeriod: 600\nclockSearchMaxMHz: 2400\n");
        const double held = search(std::make_shared<ClockDevice>(0.2, 0.2, 0.1), false, true, "16");
        std::fprintf(stderr, "fixed top: held %g MHz\n", held);
        CHECK(held == MAX_MHZ);
    }

    fs::current_path("/");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    return TEST_RESULT();
}
