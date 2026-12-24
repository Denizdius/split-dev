// Decode-only search windows against a simulated batch workload (prefill, decode, idle gap).
// No GPU needed.
#include <algorithm>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <sys/wait.h>
#include <unistd.h>

#include "check.hpp"
#include "fake_device.hpp"
#include "eco.hpp"
#include "reference_prefill.hpp"

namespace fs = std::filesystem;

// Repeats prefill -> decode -> idle. Prefill and decode slow down with the cap by separate factors.
class BatchDevice : public Device
{
public:
    using Speed = std::function<double(double cap)>;

    static constexpr double PREFILL_S = 0.10;
    static constexpr double DECODE_S = 0.20;
    static constexpr double PROMPT_TOKENS = 100000.0;
    static constexpr double DECODE_TOKENS = 20000.0;

    BatchDevice(Speed decodeSpeed, Speed prefillSpeed, double idleS, bool reportsPrompt = true) :
        decodeSpeed_(std::move(decodeSpeed)), prefillSpeed_(std::move(prefillSpeed)), idleS_(idleS),
        reportsPrompt_(reportsPrompt), last_(Clock::now()) {}

    std::string getName() const override { return "BatchDevice"; }
    std::pair<unsigned, unsigned> getMinMaxLimitInWatts() const override { return {100, 200}; }
    double getPowerLimitInWatts() const override { return cap_; }
    void setPowerLimitInMicroWatts(unsigned long v) override { advance(); cap_ = v / 1e6; }
    void reset() override {}
    unsigned long long getPerfCounter() const override
    {
        const_cast<BatchDevice*>(this)->advance();
        return static_cast<unsigned long long>(tokens_);
    }
    std::optional<DepoPromptState> getPromptState() const override
    {
        if (!reportsPrompt_) return std::nullopt;
        const_cast<BatchDevice*>(this)->advance();
        return DepoPromptState {static_cast<unsigned long long>(promptTokens_), phase_ == IDLE ? 0ULL : 8ULL,
            prefillSeconds_, static_cast<unsigned long long>(finishedPrompt_), static_cast<unsigned long long>(finishedTokens_)};
    }
    double getCurrentPowerInWatts(std::optional<Domain>) const override { return 100.0; }
    void restoreDefaultLimits() override { cap_ = 200.0; }
    std::string getDeviceTypeString() const override { return "batch"; }
    void triggerPowerApiSample() override {}

    // One step per 2 ms of decode (200 tokens), always with 5 requests running.
    DecodeSteps getDecodeSteps() const override
    {
        const_cast<BatchDevice*>(this)->advance();
        const double steps = std::floor(tokens_ / 200.0);
        return {{5, {steps, decodeSeconds_}}};
    }

    void stopDecoding() { decodeSpeed_ = [](double) { return 0.0; }; }

private:
    enum Phase { PREFILL, DECODE, IDLE };
    using Clock = std::chrono::steady_clock;

    void advance()
    {
        const auto now = Clock::now();
        double left = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        while (left > 0.0)
        {
            const double nominal = phase_ == PREFILL ? PREFILL_S : phase_ == DECODE ? DECODE_S : idleS_;
            const double speed = phase_ == PREFILL ? prefillSpeed_(cap_) : phase_ == DECODE ? decodeSpeed_(cap_) : 1.0;
            if (speed <= 0.0) return;
            const double need = (1.0 - progress_) * nominal / speed;
            const double used = std::min(left, need);
            const double share = nominal > 0.0 ? used * speed / nominal : 0.0;
            if (phase_ == DECODE) { tokens_ += share * DECODE_TOKENS; decodeSeconds_ += used; }
            if (phase_ == PREFILL) prefillRun_ += used;
            progress_ += share;
            left -= used;
            if (used >= need)
            {
                // Like the token counter: a prefill counts once it is complete, a batch once it is finished.
                if (phase_ == PREFILL) { promptTokens_ += PROMPT_TOKENS; prefillSeconds_ += prefillRun_; prefillRun_ = 0.0; }
                if (phase_ == DECODE) { finishedPrompt_ += PROMPT_TOKENS; finishedTokens_ += DECODE_TOKENS; }
                phase_ = phase_ == PREFILL ? DECODE : phase_ == DECODE && idleS_ > 0.0 ? IDLE : PREFILL;
                progress_ = 0.0;
            }
        }
    }

    Speed decodeSpeed_, prefillSpeed_;
    double idleS_;
    bool reportsPrompt_;
    double cap_ {200.0};
    double tokens_ {0.0}, promptTokens_ {0.0}, decodeSeconds_ {0.0};
    double prefillSeconds_ {0.0}, prefillRun_ {0.0}, finishedPrompt_ {0.0}, finishedTokens_ {0.0};
    Phase phase_ {PREFILL};
    double progress_ {0.0};
    Clock::time_point last_;
};

static bool near(double value, double expected, double relTolerance)
{
    const bool ok = std::abs(value - expected) <= relTolerance * expected;
    if (!ok) std::fprintf(stderr, "got %g, expected %g\n", value, expected);
    return ok;
}

int main()
{
    const fs::path tmp = fs::temp_directory_path() / ("split_decode_window_test_" + std::to_string(getpid()));
    fs::create_directories(tmp);
    fs::copy_file(fs::path(SPLIT_SOURCE_DIR) / "config.yaml", tmp / "config.yaml");
    CHECK(chdir(tmp.c_str()) == 0);

    // Load correction comes with decode-only windows and clock caps, unless it is switched off.
    {
        ParamsConfig cfg; // the shipped config.yaml
        CHECK(cfg.loadCorrectionOn(true, true));
        CHECK(!cfg.loadCorrectionOn(true, false));  // power caps: only on request
        CHECK(!cfg.loadCorrectionOn(false, true));  // never without decode-only windows
        cfg.loadCorrectedSpeed_ = 0;
        CHECK(!cfg.loadCorrectionOn(true, true));
        cfg.loadCorrectedSpeed_ = 1;
        CHECK(cfg.loadCorrectionOn(true, true));
        CHECK(cfg.loadCorrectionOn(true, false));
        CHECK(!cfg.loadCorrectionOn(false, false));
    }
    // A config.yaml without the key gets the default as well.
    {
        CHECK(std::system("sed -i '/^loadCorrectedSpeed/d' config.yaml") == 0);
        CHECK(ParamsConfig().loadCorrectionOn(true, true));
    }

    const pid_t child = fork();
    if (child == 0) { sleep(60); _exit(0); }

    const double DECODE_RATE = BatchDevice::DECODE_TOKENS / BatchDevice::DECODE_S;
    const double PROMPT_RATE = BatchDevice::PROMPT_TOKENS / BatchDevice::PREFILL_S;
    const double PROMPT_PER_TOKEN = BatchDevice::PROMPT_TOKENS / BatchDevice::DECODE_TOKENS;
    const double DECODE_TOLERANCE = 0.15; // 2 ms slices stretch on a busy machine; with prefill averaged in, the rate is 33% off
    const int pauseMs = 2;
    auto full = [](double) { return 1.0; };

    auto measure = [&](std::shared_ptr<BatchDevice> dev, const DecodeWindowOptions& options, unsigned long capMicro,
                       int windowMs, const PowAndPerfResult& reference) {
        dev->setDecodeWindowOptions(options);
        std::shared_ptr<Device> base = dev;
        DeviceStateAccumulator acc(base);
        acc.resetState();
        Trigger trigger {ParamsConfig()};
        static int id = 0;
        Logger logger("window" + std::to_string(id++));
        logger.setMuteConsole(true);
        int status = 1;
        return SearchAlgorithm::measureCandidate(capMicro, base, acc, trigger, reference, status, child,
                                                 pauseMs, windowMs, logger);
    };
    const PowAndPerfResult anyReference(DECODE_RATE, 1.0, 200.0, 100.0, 100.0, 0.0, 0.0);

    // Off (default): test windows average prefill in, as before.
    {
        auto r = measure(std::make_shared<BatchDevice>(full, full, 0.0), {}, 200000000UL, 600, anyReference);
        CHECK(near(r.getInstrPerSecond(), DECODE_RATE * 2.0 / 3.0, 0.15));
        CHECK(r.prefillPromptTokens_ == 0.0);
    }

    DecodeWindowOptions on;
    on.enabled = true;

    // On: a test window reports the decode rate, and times prefill apart from idle gaps.
    {
        auto r = measure(std::make_shared<BatchDevice>(full, full, 0.05), on, 200000000UL, 600, anyReference);
        CHECK(near(r.getInstrPerSecond(), DECODE_RATE, DECODE_TOLERANCE));
        CHECK(near(r.periodInSeconds_, 0.6, 0.15));
        CHECK(near(r.getPromptTokensPerSecond(), PROMPT_RATE, 0.02)); // engine time, not slices
        CHECK(near(r.promptTokensPerToken_, PROMPT_PER_TOKEN, 0.05));
    }

    // Prefill and decode slowdowns are seen separately.
    {
        auto prefillSlow = [](double cap) { return cap < 150.0 ? 0.8 : 1.0; };
        auto r = measure(std::make_shared<BatchDevice>(full, prefillSlow, 0.0), on, 100000000UL, 600, anyReference);
        CHECK(near(r.getInstrPerSecond(), DECODE_RATE, DECODE_TOLERANCE));
        CHECK(near(r.getPromptTokensPerSecond(), 0.8 * PROMPT_RATE, 0.02));
    }

    // Without prompt data the window still skips 0-token slices but claims no prefill speed.
    {
        auto r = measure(std::make_shared<BatchDevice>(full, full, 0.0, false), on, 200000000UL, 400, anyReference);
        CHECK(near(r.getInstrPerSecond(), DECODE_RATE, DECODE_TOLERANCE));
        CHECK(r.prefillPromptTokens_ == 0.0);
        CHECK(r.promptTokensPerToken_ == 0.0);
    }

    // The first prefill is already running when the window opens, so it is not a complete one.
    // A 60 ms window ends before the next; with a prefill wait it goes on until that one is timed.
    {
        auto noWait = measure(std::make_shared<BatchDevice>(full, full, 0.0), on, 200000000UL, 60, anyReference);
        CHECK(noWait.prefillPromptTokens_ == 0.0);

        DecodeWindowOptions wait = on;
        wait.prefillWaitSec = 2.0;
        auto r = measure(std::make_shared<BatchDevice>(full, full, 0.0), wait, 200000000UL, 60, anyReference);
        CHECK(near(r.getPromptTokensPerSecond(), PROMPT_RATE, 0.15));

        // No wait for a cap whose decode speed alone already breaks the limit.
        wait.minRelativeDecodeSpeed = 0.95;
        auto slow = [](double cap) { return cap < 150.0 ? 0.7 : 1.0; };
        auto s = measure(std::make_shared<BatchDevice>(slow, full, 0.0), wait, 100000000UL, 60, anyReference);
        CHECK(s.prefillPromptTokens_ == 0.0);
    }

    // The reference pools prefill over all uncapped time, so one odd reading cannot decide.
    {
        ReferencePrefill pool;
        auto state = [](double tokens, double seconds) {
            DepoPromptState s;
            s.promptTokens = static_cast<unsigned long long>(tokens);
            s.prefillSeconds = seconds;
            return std::optional<DepoPromptState>(s);
        };
        auto withPrefill = [](double tokens, double seconds) {
            PowAndPerfResult r(1000.0, 1.0, 200.0, 100.0, 100.0, 0.0, 0.0);
            r.prefillPromptTokens_ = tokens;
            r.prefillSeconds_ = seconds;
            return r;
        };
        CHECK(!pool.isTimed(std::nullopt));
        CHECK(!pool.isTimed(state(0, 0.0)));
        CHECK(pool.isTimed(state(90000, 2.0)));       // prefills before the search count: no need to wait

        auto first = withPrefill(10000, 1.0);         // the window's own reading is far off
        pool.apply(first, state(100000, 2.0), true);
        CHECK(near(first.getPromptTokensPerSecond(), 50000.0, 1e-9));
        CHECK(pool.isTimed(std::nullopt));

        // Later searches: capped time in between is left out, only the window's own prefill is added.
        auto second = withPrefill(20000, 1.0);
        pool.apply(second, state(900000, 50.0), true);
        CHECK(near(second.getPromptTokensPerSecond(), 40000.0, 1e-9));

        // --keep-cap: the reference ran capped. Its own prefill counts, if it saw one.
        auto kept = withPrefill(10000, 1.0);
        pool.apply(kept, state(1000000, 60.0), false);
        CHECK(near(kept.getPromptTokensPerSecond(), 10000.0, 1e-9));
        auto keptUnseen = withPrefill(0, 0.0);
        pool.apply(keptUnseen, state(1000000, 60.0), false);
        CHECK(near(keptUnseen.getPromptTokensPerSecond(), 40000.0, 1e-9));

        // Test windows with clock caps: 1.25 s at 80% of the full-speed clock is 1 s at full speed.
        ReferencePrefill clockPool;
        clockPool.apply(first, state(100000, 2.0), true);
        auto capped = withPrefill(50000, 1.25);
        capped.appliedPowerCapInWatts_ = 1600.0;
        clockPool.addTestWindow(capped, 2000.0);
        CHECK(near(clockPool.promptTokensPerSecond(), 50000.0, 1e-9));
        // With power caps the uncapped time is unknown.
        capped.prefillSeconds_ = 9.0;
        clockPool.addTestWindow(capped, 0.0);
        CHECK(near(clockPool.promptTokensPerSecond(), 50000.0, 1e-9));
    }

    // Early in a batch, only short answers have finished: all tokens so far are the better estimate.
    {
        class EarlyBatch : public BatchDevice
        {
          public:
            using BatchDevice::BatchDevice;
            std::optional<DepoPromptState> getPromptState() const override
            {
                return DepoPromptState {8000, 7, 0.1, 1000, 10}; // finished: 100 prompt tokens per token
            }
        };
        auto r = measure(std::make_shared<EarlyBatch>(full, full, 0.0), on, 200000000UL, 200, anyReference);
        CHECK(r.promptTokensPerToken_ > 0.0);
        CHECK(r.promptTokensPerToken_ < 1.0); // 8000 prompt tokens, about 20000 generated
    }

    // The limit follows the latest estimate. The reference window ended early in the first batch and saw far
    // too many prompt tokens per generated token, which made prefill look like most of the work.
    {
        auto reference = PowAndPerfResult(1000.0, 1.0, 2000.0, 200.0, 200.0, 0.0, 0.0);
        reference.prefillPromptTokens_ = 40000.0;
        reference.prefillSeconds_ = 1.0;
        reference.promptTokensPerToken_ = 100.0; // prefill 71% of the time; really 13, 25%
        reference.fullPrefillSpeedCap_ = 2000.0;
        auto pool = std::make_shared<ReferencePrefill>();
        pool->apply(reference, std::nullopt, true);
        OptimizationCriterion limit(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.05);
        limit.setPrefill(pool);
        const PowAndPerfResult candidate(990.0, 1.0, 1700.0, 150.0, 150.0, 0.0, 0.0); // 85% clock, decode 1% slower
        CHECK(!limit.isFeasible(candidate, reference));
        auto later = candidate;
        later.promptTokensPerToken_ = 13.0;
        pool->addTestWindow(later, reference.fullPrefillSpeedCap_);
        CHECK(limit.isFeasible(candidate, reference));
        CHECK(near(limit.speed(candidate, reference) / limit.speed(reference, reference), 0.950, 0.005));
    }

    // Load correction: each window takes only its own steps, and adds them to the shared model.
    {
        auto dev = std::make_shared<BatchDevice>(full, full, 0.0);
        CHECK(measure(dev, on, 200000000UL, 100, anyReference).decodeSteps_.empty());
        DecodeWindowOptions correct = on;
        correct.loadModel = std::make_shared<StepLoadModel>();
        auto r = measure(dev, correct, 200000000UL, 400, anyReference);
        CHECK(r.decodeSteps_.size() == 1);
        CHECK(near(r.decodeSteps_[5].seconds, 0.4, 0.15));
        CHECK(near(r.decodeSteps_[5].count, 200.0, 0.15));
        CHECK(correct.loadModel->windowCount() == 1);
    }

    // After a clock change the power reading still shows the clock before it for a while. Such a device leaves
    // those slices out of the power, in every kind of window; work and time still count from the start.
    {
        class LaggingPower : public BatchDevice
        {
          public:
            LaggingPower(Speed decode, Speed prefill, double settle) : BatchDevice(decode, prefill, 0.0), settle_(settle) {}
            double powerSettleSeconds() const override { return settle_; }
            void setPowerLimitInMicroWatts(unsigned long v) override { BatchDevice::setPowerLimitInMicroWatts(v); changed_ = std::chrono::steady_clock::now(); }
            double getCurrentPowerInWatts(std::optional<Domain>) const override
            {
                return std::chrono::duration<double>(std::chrono::steady_clock::now() - changed_).count() < 0.25 ? 250.0 : 150.0;
            }
          private:
            double settle_;
            std::chrono::steady_clock::time_point changed_;
        };
        for (const auto& options : {DecodeWindowOptions {}, on})
        {
            auto lagging = measure(std::make_shared<LaggingPower>(full, full, 0.0), options, 150000000UL, 900, anyReference);
            CHECK(lagging.averageCorePowerInWatts_ > 155.0);
            auto r = measure(std::make_shared<LaggingPower>(full, full, 0.3), options, 150000000UL, 900, anyReference);
            CHECK(near(r.averageCorePowerInWatts_, 150.0, 0.02));
            CHECK(near(r.energyInJoules_, 150.0 * r.periodInSeconds_, 0.02));
            CHECK(near(r.periodInSeconds_, 0.9, 0.15));
            // A window that would end before the reading has settled is extended.
            auto extended = measure(std::make_shared<LaggingPower>(full, full, 0.3), options, 150000000UL, 100, anyReference);
            CHECK(near(extended.averageCorePowerInWatts_, 150.0, 0.02));
            CHECK(near(extended.periodInSeconds_, 0.8, 0.15));
        }
        // Power caps need no wait, clock caps do.
        class ClockCapped : public BatchDevice
        {
          public:
            using BatchDevice::BatchDevice;
            bool isClockCapMode() const override { return true; }
        };
        CHECK(BatchDevice(full, full, 0.0).powerSettleSeconds() == 0.0);
        CHECK(ClockCapped(full, full, 0.0).powerSettleSeconds() == 1.5);
    }

    // The app stops producing tokens: the window ends instead of waiting forever.
    {
        auto dev = std::make_shared<BatchDevice>(full, full, 0.0);
        dev->stopDecoding();
        DecodeWindowOptions shortSkip = on;
        shortSkip.maxSkipSec = 0.3;
        const auto start = std::chrono::steady_clock::now();
        auto r = measure(dev, shortSkip, 200000000UL, 60, anyReference);
        CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < 2.0);
        CHECK(r.instructionsCount_ == 0.0);
    }

    // End to end: decode loses nothing at low caps, prefill loses 30%. That is a 13% total loss,
    // so an 8% limit must reject the low caps that a decode-only check would accept.
    {
        auto prefillSlow = [](double cap) { return cap < 180.0 ? 0.7 : 1.0; };
        for (const bool usePrefill : {false, true})
        {
            auto dev = std::make_shared<BatchDevice>(full, prefillSlow, 0.0);
            DecodeWindowOptions options = on;
            options.prefillWaitSec = usePrefill ? 2.0 : 0.0;
            options.minRelativeDecodeSpeed = 0.80;
            const auto reference = measure(dev, options, 200000000UL, 300, anyReference);
            auto low = measure(dev, options, 120000000UL, 300, reference);
            if (!usePrefill) low.prefillPromptTokens_ = low.prefillSeconds_ = 0.0;
            const OptimizationCriterion limit(TargetMetric::MIN_E_WITH_PERF_LIMIT, 0.08);
            CHECK(limit.isFeasible(low, reference) == !usePrefill);
        }
    }

    kill(child, SIGKILL);
    waitpid(child, nullptr, 0);
    fs::current_path("/");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    return TEST_RESULT();
}
