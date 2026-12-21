#pragma once

#include <algorithm>
#include <functional>
#include <iomanip>
#include <iostream>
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
// With decode-only windows it also times complete prefills. vLLM returns no tokens
// while it prefills a batch, so a run of 0-token slices with requests in flight is
// one prefill; without requests in flight it is idle time. A run that was already
// going on when the window opened started under another cap and is not timed.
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
          const bool wantPrefill = options.enabled && sawPromptState_ && prefillPromptTokens_ <= 0.0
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
        }
        else
        {
          skippedUs_ += pauseUs_;
        }

        updateChildStatus(childProcID, procStatus);
        if (!procStatus) break;
      }

      PowAndPerfResult result = hasActive_ ? active_ : all_;
      result.prefillPromptTokens_ = prefillPromptTokens_;
      result.prefillSeconds_ = prefillPromptTokens_ > 0.0 ? prefillSeconds_ : 0.0;
      result.promptTokensPerToken_ = promptTokensPerToken_;
      if (options.loadModel)
      {
        result.decodeSteps_ = decodeStepsSince(stepBaseline_, deviceState_.getDevice()->getDecodeSteps());
        options.loadModel->addWindow(result.decodeSteps_);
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
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(0) << steps << " steps, " << std::setprecision(1)
          << (steps > 0.0 ? requests / steps : 0.0) << " running on average, rho " << std::setprecision(4) << model.rho()
          << std::setprecision(3) << "; decode speed vs reference: corrected "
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
            << std::setprecision(1) << result.prefillSeconds_ << " s";
      }
      else
      {
        oss << (sawPromptState_ ? "; no complete prefill seen" : "; app reports no prompt state, prefill not timed");
      }
      return oss.str();
    }

  private:
    enum class Slice { NONE, DECODE, PREFILL, IDLE };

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
      if (!state)
      {
        previous_ = Slice::NONE;
        return;
      }
      sawPromptState_ = true;

      if (hasTokens)
      {
        if (previous_ == Slice::PREFILL && runIsComplete_)
        {
          prefillSeconds_ += runSeconds_;
          creditPrompts_ = true;
        }
        // Requests of one batch can return their first tokens over several slices.
        if (creditPrompts_ && state->promptTokens > promptTokens_)
        {
          prefillPromptTokens_ += static_cast<double>(state->promptTokens - promptTokens_);
        }
        previous_ = Slice::DECODE;
      }
      else if (state->requestsInFlight == 0)
      {
        idleSeconds_ += slice.periodInSeconds_;
        previous_ = Slice::IDLE;
      }
      else
      {
        if (previous_ != Slice::PREFILL)
        {
          runIsComplete_ = previous_ != Slice::NONE;
          runSeconds_ = 0.0;
          creditPrompts_ = false;
          if (runIsComplete_) updatePromptTokensPerToken();
        }
        runSeconds_ += slice.periodInSeconds_;
        previous_ = Slice::PREFILL;
      }
      promptTokens_ = state->promptTokens;
    }

    // At the start of a prefill the earlier batches are finished, so their prompt and generated
    // tokens match. In the middle of a batch the ratio is too high; hence the lowest one seen.
    void updatePromptTokensPerToken()
    {
      const double tokens = static_cast<double>(deviceState_.getDevice()->getPerfCounter());
      if (tokens <= 0.0 || promptTokens_ == 0) return;
      const double ratio = static_cast<double>(promptTokens_) / tokens;
      promptTokensPerToken_ = promptTokensPerToken_ > 0.0 ? std::min(promptTokensPerToken_, ratio) : ratio;
    }

    DeviceStateAccumulator& deviceState_;
    Trigger& trigger_;
    Logger& logger_;
    int pauseUs_;

    PowAndPerfResult active_, all_;
    bool hasActive_ {false}, hasAll_ {false};
    double skippedUs_ {0.0};
    double idleSeconds_ {0.0};

    DecodeSteps stepBaseline_;
    bool hasStepBaseline_ {false};

    Slice previous_ {Slice::NONE};
    bool sawPromptState_ {false};
    bool runIsComplete_ {false}; // the current prefill started inside this window
    bool creditPrompts_ {false};
    double runSeconds_ {0.0};
    unsigned long long promptTokens_ {0};
    double prefillPromptTokens_ {0.0}, prefillSeconds_ {0.0}, promptTokensPerToken_ {0.0};
};
