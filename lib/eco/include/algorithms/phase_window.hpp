#pragma once

#include <deque>
#include <functional>
#include <iomanip>
#include <optional>
#include <sstream>
#include <unistd.h>

#include "child_status.hpp"
#include "device_state.hpp"
#include "logging/log.hpp"
#include "settled_power.hpp"
#include "trigger.hpp"

// A measurement window for --phase-aware. It takes whatever happens in windowUs, skips nothing, and
// also records which phase vLLM's steps were in. The reference and the test windows use the same code.
class PhaseWindow
{
  public:
    static PowAndPerfResult measure(
      int windowUs,
      int samplingPeriodMs,
      DeviceStateAccumulator& deviceState,
      Trigger& trigger,
      Logger& logger,
      int& procStatus,
      int childProcID,
      const std::function<void()>& onSlice = {})
    {
        const auto device = deviceState.getDevice();
        const int pauseUs = samplingPeriodMs * 1000;
        const double settleSeconds = device->powerSettleSeconds();
        SettledPower settledPower(settleSeconds);
        windowUs = settledPower.windowUs(windowUs);

        const PhaseSteps atStart = device->getPhaseSteps();
        std::optional<PhaseSteps> first; // the step that was running when the cap changed ends here, it is not counted
        std::deque<Reading> lastSecond;
        PowAndPerfResult result;
        double elapsed = 0.0;

        for (int usedUs = 0; usedUs < windowUs && procStatus; usedUs += pauseUs)
        {
            usleep(pauseUs);
            deviceState.sample();
            const auto slice = deviceState.getCurrentPowerAndPerf(trigger);
            logger.logPowerLogLine(deviceState, slice);
            if (onSlice) onSlice();
            if (usedUs == 0) result = slice;
            else result += slice;
            settledPower.add(slice);
            elapsed += slice.periodInSeconds_;

            const PhaseSteps now = device->getPhaseSteps();
            if (!first && now.seconds() > atStart.seconds()) first = now;
            if (first) result.phaseSteps_ = now - *first;

            // NVML reports the average power of about the last second, so it is matched with the share of
            // prefill in that second. Without a finished step in it the phase is unknown.
            lastSecond.push_back({elapsed, now});
            while (elapsed - lastSecond.front().time > POWER_AVERAGE_S) lastSecond.pop_front();
            const PhaseSteps recent = now - lastSecond.front().steps;
            if (elapsed > settleSeconds && recent.seconds() > 0.0)
            {
                result.phasePower_.add(recent.prefillSeconds / recent.seconds(), slice.averageCorePowerInWatts_);
            }
            updateChildStatus(childProcID, procStatus);
        }
        settledPower.apply(result);
        return result;
    }

    /// One line for the DEPO log.
    static std::string summary(const PowAndPerfResult& window)
    {
        const auto& steps = window.phaseSteps_;
        const auto& power = window.phasePower_;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << "prefill " << steps.prefillSeconds << " s";
        if (steps.prefillSeconds > 0.0)
            oss << " (" << std::setprecision(0) << steps.promptTokens / steps.prefillSeconds << " prompt tok/s)";
        oss << std::setprecision(2) << ", decode " << steps.decodeSeconds << " s";
        if (steps.decodeSeconds > 0.0)
            oss << " (" << std::setprecision(1) << steps.decodeSteps / steps.decodeSeconds << " steps/s)";
        if (power.n > 0.0)
            oss << "; " << std::setprecision(1) << power.watts / power.n << " W at " << std::setprecision(0)
                << 100.0 * power.share / power.n << "% prefill";
        else
            oss << "; no vLLM steps seen";
        return oss.str();
    }

  private:
    static constexpr double POWER_AVERAGE_S = 1.0;

    struct Reading
    {
        double time;
        PhaseSteps steps;
    };
};
