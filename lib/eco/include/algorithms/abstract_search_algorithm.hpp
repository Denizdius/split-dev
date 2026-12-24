/*
   Copyright 2024, Adam Krzywaniak.

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
*/

#pragma once

#include <algorithm>
#include <sys/wait.h>
#include "child_status.hpp"
#include "logging/both_stream.hpp"
#include "logging/log.hpp"
#include "optimization_criterion.hpp"
#include "algorithms/phase_window.hpp"
#include "algorithms/token_window.hpp"


class SearchAlgorithm
{
  public:
    virtual unsigned long operator() (
      std::shared_ptr<Device>,
      DeviceStateAccumulator&,
      Trigger&,
      const OptimizationCriterion&,
      const PowAndPerfResult&,
      int&,
      int,
      int,
      int,
      Logger&) const = 0;

    static PowAndPerfResult sampleAndAccumulatePowAndPerfForGivenPeriod(
      int tuningTimeWindowInMicroSeconds,
      int powerSamplingPeriodInMilliSeconds,
      DeviceStateAccumulator& deviceState,
      Trigger& trigger,
      int& procStatus,
      int childProcID,
      Logger& logger)
    {
      auto pauseInMicroSeconds = powerSamplingPeriodInMilliSeconds * 1000;
      SettledPower settledPower(deviceState.getDevice()->powerSettleSeconds());
      tuningTimeWindowInMicroSeconds = settledPower.windowUs(tuningTimeWindowInMicroSeconds);
      usleep(pauseInMicroSeconds);
      deviceState.sample();
      auto resultAccumulator = deviceState.getCurrentPowerAndPerf();
      settledPower.add(resultAccumulator);

      while (tuningTimeWindowInMicroSeconds > pauseInMicroSeconds)
      {
        usleep(pauseInMicroSeconds);
        deviceState.sample();
        auto tmp = deviceState.getCurrentPowerAndPerf(trigger);
        logger.logPowerLogLine(deviceState, tmp);
        resultAccumulator += tmp;
        settledPower.add(tmp);
        tuningTimeWindowInMicroSeconds -= pauseInMicroSeconds;

        updateChildStatus(childProcID, procStatus);
        if (!procStatus) break;
      }

      settledPower.apply(resultAccumulator);
      return resultAccumulator;
    }

    // Speed and energy that the final pick is based on. The load correction keeps learning, so they can
    // differ from what was printed after each window.
    static void logFinalScores(
      const std::vector<PowAndPerfResult>& results,
      const PowAndPerfResult& reference,
      const OptimizationCriterion& criterion,
      const Device& device)
    {
      const auto& options = device.decodeWindowOptions();
      const auto& phases = device.phaseModel();
      if (!phases && (!options.enabled || !options.loadModel)) return;
      std::ostringstream oss;
      if (phases)
      {
        const double full = reference.appliedPowerCapInWatts_;
        const auto ratio = [&phases](double cap) {
            const auto watts = phases->watts(cap);
            return watts.decode > 0.0 ? watts.prefill / watts.decode : 1.0;
        };
        const double prefill = phases->prefillSeconds(full), decode = phases->decodeSeconds(full);
        oss << std::fixed << std::setprecision(0) << "# Phase-aware: job so far " << phases->work().promptTokens
            << " prompt tokens, " << phases->work().decodeSteps << " decode steps; uncapped that is "
            << (prefill + decode > 0.0 ? 100.0 * prefill / (prefill + decode) : 0.0) << "% prefill time; prefill draws "
            << std::setprecision(2) << ratio(full) << "x the power of decode uncapped";
        double lowest = full;
        for (const auto& result : results) lowest = std::min(lowest, result.appliedPowerCapInWatts_);
        oss << ", " << ratio(lowest) << "x at " << std::setprecision(0) << lowest << ".\n";
      }
      oss << std::fixed << std::setprecision(3) << "# Final scores (cap: speed, energy vs reference):";
      for (const auto& result : results)
      {
        const auto corrected = criterion.corrected(result, reference);
        oss << " " << std::setprecision(0) << result.appliedPowerCapInWatts_ << std::setprecision(3) << ": "
            << criterion.speed(result, reference) / criterion.speed(reference, reference) << ", "
            << corrected.getEnergyPerInstr() / reference.getEnergyPerInstr() << ";";
      }
      std::cout << oss.str() << "\n";
    }

    // Applies the cap, measures it searchSampleRepeats() times and returns the
    // accumulated result. Every repeat is logged against the reference run.
    static PowAndPerfResult measureCandidate(
      unsigned long limitInMicroWatts,
      std::shared_ptr<Device>& device,
      DeviceStateAccumulator& deviceState,
      Trigger& trigger,
      const PowAndPerfResult& reference,
      int& procStatus,
      int childProcID,
      int powerSamplingPeriodInMilliSeconds,
      int tuningTimeWindowInMilliSeconds,
      Logger& logger)
    {
      if (isTerminationRequested())
      {
        procStatus = 0;
        return PowAndPerfResult();
      }
      device->setPowerLimitInMicroWatts(limitInMicroWatts);
      const int repeats = device->searchSampleRepeats() < 1 ? 1 : device->searchSampleRepeats();
      PowAndPerfResult accumulated;
      for (int r = 0; r < repeats; ++r)
      {
        PowAndPerfResult sample;
        const auto& decodeOnly = device->decodeWindowOptions();
        if (const auto& phases = device->phaseModel())
        {
          sample = PhaseWindow::measure(tuningTimeWindowInMilliSeconds * 1000, powerSamplingPeriodInMilliSeconds,
            deviceState, trigger, logger, procStatus, childProcID);
          phases->addWindow(sample);
          phases->setWork(device->getPhaseSteps());
          std::cout << "# Phase-aware window: " << PhaseWindow::summary(sample) << "\n";
        }
        else if (decodeOnly.enabled)
        {
          TokenWindow window(deviceState, trigger, logger, powerSamplingPeriodInMilliSeconds);
          sample = window.measure(
            tuningTimeWindowInMilliSeconds * 1000,
            decodeOnly,
            decodeOnly.minRelativeDecodeSpeed * reference.getInstrPerSecond(),
            procStatus,
            childProcID);
          if (decodeOnly.prefill) decodeOnly.prefill->addTestWindow(sample, reference.fullPrefillSpeedCap_);
          std::cout << "# Decode-only window: " << window.summary(sample) << "\n";
          if (decodeOnly.loadModel)
          {
            std::cout << "# Load-corrected: " << TokenWindow::loadSummary(*decodeOnly.loadModel, sample, reference) << "\n";
          }
        }
        else
        {
          sample = sampleAndAccumulatePowAndPerfForGivenPeriod(
            tuningTimeWindowInMilliSeconds * 1000,
            powerSamplingPeriodInMilliSeconds,
            deviceState,
            trigger,
            procStatus,
            childProcID,
            logger);
        }
        logger.logPowerLogLine(deviceState, sample, reference);
        if (r == 0) accumulated = sample;
        else accumulated += sample;
        updateChildStatus(childProcID, procStatus);
        if (!procStatus) break;
      }
      return accumulated;
    }
};
