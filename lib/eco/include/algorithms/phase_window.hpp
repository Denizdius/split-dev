#pragma once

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
// also records which phase vLLM's steps were in and, with power caps, the clock. The reference and the test windows use the same code.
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
      const std::function<void(const PowAndPerfResult&)>& onSlice = {})
    {
        const auto device = deviceState.getDevice();
        const int pauseUs = samplingPeriodMs * 1000;
        SettledPower settledPower(device->powerSettleSeconds());
        windowUs = settledPower.windowUs(windowUs);

        const PhaseSteps atStart = device->getPhaseSteps();
        std::optional<PhaseSteps> first; // the step that was running when the cap changed ends here, it is not counted
        PowAndPerfResult result;
        unsigned clockMHz = 0;

        for (int usedUs = 0; usedUs < windowUs && procStatus; usedUs += pauseUs)
        {
            usleep(pauseUs);
            deviceState.sample();
            auto slice = deviceState.getCurrentPowerAndPerf(trigger);
            // With a power cap the GPU chooses its clock itself.
            // A failed reading repeats the last one.
            if (!device->isClockCapMode()) slice.clockMHz_ = clockMHz = device->getCurrentSmClockMHz().value_or(clockMHz);
            logger.logPowerLogLine(deviceState, slice);
            if (onSlice) onSlice(slice);
            if (usedUs == 0) result = slice;
            else result += slice;
            settledPower.add(slice);

            const PhaseSteps now = device->getPhaseSteps();
            if (!first && now.seconds() > atStart.seconds()) first = now;
            if (first) result.phaseSteps_ = now - *first;
            updateChildStatus(childProcID, procStatus);
        }
        settledPower.apply(result);
        // Without the clock the window cannot be placed on the curves, so it is scored as measured.
        if (!device->isClockCapMode() && clockMHz == 0) result.phaseSteps_ = {};
        return result;
    }

    /// One line for the DEPO log.
    static std::string summary(const PowAndPerfResult& window)
    {
        const auto& steps = window.phaseSteps_;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << "prefill " << steps.prefillSeconds << " s";
        if (steps.prefillSeconds > 0.0)
            oss << " (" << std::setprecision(0) << steps.promptTokens / steps.prefillSeconds << " prompt tok/s)";
        oss << std::setprecision(2) << ", decode " << steps.decodeSeconds << " s";
        if (steps.decodeSeconds > 0.0)
            oss << " (" << std::setprecision(1) << steps.decodeSteps / steps.decodeSeconds << " steps/s)";
        if (steps.seconds() > 0.0)
            oss << "; " << std::setprecision(1) << window.averageCorePowerInWatts_ << " W at " << std::setprecision(0)
                << 100.0 * steps.prefillSeconds / steps.seconds() << "% prefill";
        else
            oss << "; no vLLM steps seen";
        if (window.clockMHz_ > 0.0) oss << "; ran at " << std::setprecision(0) << window.clockMHz_ << " MHz";
        return oss.str();
    }
};
