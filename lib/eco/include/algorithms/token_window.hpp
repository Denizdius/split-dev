#pragma once

#include <algorithm>
#include <functional>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <unistd.h>

#include "child_status.hpp"
#include "device_state.hpp"
#include "logging/both_stream.hpp"
#include "logging/log.hpp"
#include "trigger.hpp"

// A measurement window that leaves out slices (power samples) without new tokens.
// Used for the reference window with --perf-counter tokens, and with decode-only
// windows (--decode-only) for every test window as well.
//
// With decode-only windows it also reports the prefills that ran completely inside the
// window, timed by the token counter from engine steps. A prefill that was already going
// on when the window opened started under another cap and is left out. 0-token slices
// without requests in flight are idle time.
class TokenWindow
{
  public:
    TokenWindow(DeviceStateAccumulator& deviceState, Trigger& trigger, Logger& logger, int samplingPeriodMs) :
      deviceState_(deviceState), trigger_(trigger), logger_(logger), pauseUs_(samplingPeriodMs * 1000)
    {
    }

    // Collects windowUs of slices with tokens. onActiveSlice runs after each of them.
    PowAndPerfResult measure(
      int windowUs,
      const DecodeWindowOptions& options,
      double minDecodeSpeed,
      int& procStatus,
      int childProcID,
      const std::function<void()>& onActiveSlice = {})
    {
      const double maxSkipUs = options.maxSkipSec > 0.0
        ? options.maxSkipSec * 1e6
        : std::max(windowUs * 4.0, 15e6);
      double activeUs = 0.0;
      double waitedUs = 0.0;

      while (true)
      {
        if (activeUs >= windowUs)
        {
          const bool wantPrefill = options.enabled && promptState_ && prefilledTokens() <= 0.0
            && waitedUs < options.prefillWaitSec * 1e6
            && active_.getInstrPerSecond() >= minDecodeSpeed;
          if (!wantPrefill) break;
          waitedUs += pauseUs_;
        }
        else if (skippedUs_ >= maxSkipUs)
        {
          break;
        }

        const auto slice = takeSlice();
        sinceOpenSeconds_ += slice.periodInSeconds_;
        // Steps from before the window, or from while the new cap took effect, end in the first slice.
        if (options.loadModel && !hasStepBaseline_)
        {
          stepBaseline_ = deviceState_.getDevice()->getDecodeSteps();
          hasStepBaseline_ = true;
        }
        const bool hasTokens = slice.instructionsCount_ > 0.0;
        if (options.enabled) trackPrefill(slice, hasTokens);
        if (hasTokens)
        {
          if (onActiveSlice) onActiveSlice();
          accumulate(active_, hasActive_, slice);
          activeUs += pauseUs_;
          if (options.powerSettleSec > 0.0 && sinceOpenSeconds_ > options.powerSettleSec)
          {
            settledJoules_ += slice.energyInJoules_;
            settledSeconds_ += slice.periodInSeconds_;
          }
        }
        else
        {
          skippedUs_ += pauseUs_;
        }

        updateChildStatus(childProcID, procStatus);
        if (!procStatus) break;
      }

      PowAndPerfResult result = hasActive_ ? active_ : all_;
      if (prefilledTokens() > 0.0)
      {
        result.prefillPromptTokens_ = prefilledTokens();
        result.prefillSeconds_ = promptState_->prefillSeconds - prefillBaseline_.prefillSeconds;
      }
      if (hasActive_ && settledSeconds_ > 0.0)
      {
        result.averageCorePowerInWatts_ = settledJoules_ / settledSeconds_;
        result.energyInJoules_ = result.averageCorePowerInWatts_ * result.periodInSeconds_;
      }
      result.promptTokensPerToken_ = promptTokensPerToken();
      if (options.loadModel)
      {
        result.decodeSteps_ = decodeStepsSince(stepBaseline_, deviceState_.getDevice()->getDecodeSteps());
        options.loadModel->addWindow(result.decodeSteps_, result.appliedPowerCapInWatts_);
      }
      return result;
    }

    // Load-corrected against plain token rate, both relative to the reference.
    static std::string loadSummary(const StepLoadModel& model, const PowAndPerfResult& result, const PowAndPerfResult& reference)
    {
      double steps = 0.0, requests = 0.0;
      for (const auto& [running, group] : result.decodeSteps_)
      {
        steps += group.count;
        requests += running * group.count;
      }
      const auto corrected = model.correct(result, reference);
      const double referenceLoad = model.averageLoad(reference.decodeSteps_);
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(0) << steps << " steps, " << std::setprecision(1)
          << (steps > 0.0 ? requests / steps : 0.0) << " running on average, load vs reference " << std::setprecision(3)
          << (referenceLoad > 0.0 ? model.averageLoad(result.decodeSteps_) / referenceLoad : 1.0) << "; decode speed vs reference: corrected "
          << corrected.getInstrPerSecond() / reference.getInstrPerSecond()
          << ", tokens/s " << result.getInstrPerSecond() / reference.getInstrPerSecond()
          << "; energy per work vs reference: corrected "
          << corrected.getEnergyPerInstr() / reference.getEnergyPerInstr()
          << ", per token " << result.getEnergyPerInstr() / reference.getEnergyPerInstr();
      if (model.speed(result.decodeSteps_) <= 0.0 || model.speed(reference.decodeSteps_) <= 0.0)
      {
        oss << " (too few steps recorded, not corrected)";
      }
      return oss.str();
    }

    double skippedSeconds() const { return skippedUs_ / 1e6; }

    // One line for the DEPO log: what the window was made of.
    std::string summary(const PowAndPerfResult& result) const
    {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(1)
          << (hasActive_ ? result.periodInSeconds_ : 0.0) << " s decode, " << skippedSeconds()
          << " s without tokens (" << idleSeconds_ << " s idle)";
      if (result.prefillPromptTokens_ > 0.0)
      {
        oss << "; prefill " << std::setprecision(0) << result.getPromptTokensPerSecond() << " prompt tok/s over "
            << std::setprecision(2) << result.prefillSeconds_ << " s";
      }
      else
      {
        oss << (promptState_ ? "; no complete prefill seen" : "; app reports no prompt state, prefill not timed");
      }
      return oss.str();
    }

  private:
    PowAndPerfResult takeSlice()
    {
      usleep(pauseUs_);
      deviceState_.sample();
      auto slice = deviceState_.getCurrentPowerAndPerf(trigger_);
      logger_.logPowerLogLine(deviceState_, slice);
      accumulate(all_, hasAll_, slice);
      return slice;
    }

    static void accumulate(PowAndPerfResult& sum, bool& started, const PowAndPerfResult& slice)
    {
      if (started) sum += slice;
      else sum = slice;
      started = true;
    }

    void trackPrefill(const PowAndPerfResult& slice, bool hasTokens)
    {
      const auto state = deviceState_.getDevice()->getPromptState();
      if (!state) return;
      const bool idle = !hasTokens && state->requestsInFlight == 0;
      if (idle) idleSeconds_ += slice.periodInSeconds_;
      // Up to the first slice that is not prefill, a prefill from before the window may still be running.
      if (!prefillBaselineFixed_)
      {
        prefillBaseline_ = *state;
        prefillBaselineFixed_ = hasTokens || idle;
      }
      promptState_ = state;
    }

    double prefilledTokens() const
    {
      return promptState_ && promptState_->promptTokens > prefillBaseline_.promptTokens
        ? static_cast<double>(promptState_->promptTokens - prefillBaseline_.promptTokens) : 0.0;
    }

    // All prompts over all tokens so far is too high while requests are unfinished: their tokens are
    // still to come. Finished requests alone are too high early in a batch: short answers finish first.
    // So the lower of the two is the closer one.
    double promptTokensPerToken() const
    {
      if (!promptState_) return 0.0;
      const double tokens = static_cast<double>(deviceState_.getDevice()->getPerfCounter());
      const double soFar = tokens > 0.0 ? promptState_->promptTokens / tokens : 0.0;
      if (promptState_->finishedTokens == 0) return soFar;
      const double finished = static_cast<double>(promptState_->finishedPromptTokens) / promptState_->finishedTokens;
      return soFar > 0.0 ? std::min(soFar, finished) : finished;
    }

    DeviceStateAccumulator& deviceState_;
    Trigger& trigger_;
    Logger& logger_;
    int pauseUs_;

    PowAndPerfResult active_, all_;
    bool hasActive_ {false}, hasAll_ {false};
    double skippedUs_ {0.0};
    double idleSeconds_ {0.0};
    double sinceOpenSeconds_ {0.0};
    double settledJoules_ {0.0}, settledSeconds_ {0.0}; // slices with tokens after powerSettleSec

    DecodeSteps stepBaseline_;
    bool hasStepBaseline_ {false};

    std::optional<DepoPromptState> promptState_; // latest reading
    DepoPromptState prefillBaseline_;
    bool prefillBaselineFixed_ {false};
};
