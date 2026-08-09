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

#include "algorithms/abstract_search_algorithm.hpp"


class LinearSearchAlgorithm : public SearchAlgorithm
{
  public:
    unsigned operator() (
      std::shared_ptr<Device> device,
      DeviceStateAccumulator& deviceState,
      Trigger& trigger,
      const OptimizationCriterion& criterion,
      const PowAndPerfResult& reference,
      int& procStatus,
      int childProcID,
      int powerSamplingPeriodInMilliSeconds,
      int tuningTimeWindowInMilliSeconds,
      Logger& logger) const
    {
      const auto [minLimitInWatts, maxLimitInWatts] = device->getMinMaxLimitInWatts();
      const auto minLimitInMictoWatts = minLimitInWatts * 1e6;
      const auto maxLimitInMictoWatts = maxLimitInWatts * 1e6;
      int STEP = (maxLimitInMictoWatts - minLimitInMictoWatts) / 10;

      auto bestResultSoFar = reference;
      int currentLimitInMicroWatts = maxLimitInMictoWatts;
      constexpr unsigned MAX_CONSECUTIVE_INFEASIBLE_RESULTS = 2;
      unsigned consecutiveInfeasibleResults = 0;

      while(procStatus)
      {
        device->setPowerLimitInMicroWatts(currentLimitInMicroWatts);
        const int repeats = device->searchSampleRepeats() < 1 ? 1 : device->searchSampleRepeats();
        PowAndPerfResult currentResult;
        for (int r = 0; r < repeats; ++r)
        {
            auto sample = sampleAndAccumulatePowAndPerfForGivenPeriod(
              tuningTimeWindowInMilliSeconds * 1e3,
              powerSamplingPeriodInMilliSeconds,
              deviceState,
              trigger,
              procStatus,
              childProcID,
              logger);
            logger.logPowerLogLine(deviceState, sample, reference);
            if (r == 0) currentResult = sample;
            else currentResult += sample;
            waitpid(childProcID, &procStatus, WNOHANG);
            if (!procStatus) break;
        }

        if (criterion.hasPerformanceLimit())
        {
          if (criterion.isFeasible(currentResult, reference))
          {
            consecutiveInfeasibleResults = 0;
          }
          else
          {
            ++consecutiveInfeasibleResults;
          }
        }

        if (criterion.isBetter(bestResultSoFar, currentResult, reference))
        {
          bestResultSoFar = std::move(currentResult);
        }

        if (criterion.hasPerformanceLimit() &&
            consecutiveInfeasibleResults >= MAX_CONSECUTIVE_INFEASIBLE_RESULTS)
        {
          break;
        }

        if (currentLimitInMicroWatts == minLimitInMictoWatts)
        {
            break;
        }
        currentLimitInMicroWatts -= STEP;
        if (currentLimitInMicroWatts < minLimitInMictoWatts)
        {
          currentLimitInMicroWatts = minLimitInMictoWatts;
        }
        waitpid(childProcID, &procStatus, WNOHANG);
      }
      return (unsigned)(bestResultSoFar.appliedPowerCapInWatts_ * 1e6);
    }
};
