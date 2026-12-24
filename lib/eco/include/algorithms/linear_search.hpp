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

#include <vector>


class LinearSearchAlgorithm : public SearchAlgorithm
{
  public:
    unsigned long operator() (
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
      const long long STEP = static_cast<long long>((maxLimitInMictoWatts - minLimitInMictoWatts) / 10);

      std::vector<PowAndPerfResult> results;
      long long currentLimitInMicroWatts = static_cast<long long>(maxLimitInMictoWatts);
      constexpr unsigned MAX_CONSECUTIVE_INFEASIBLE_RESULTS = 2;
      unsigned consecutiveInfeasibleResults = 0;

      while(procStatus)
      {
        auto currentResult = measureCandidate(
          static_cast<unsigned long>(currentLimitInMicroWatts),
          device,
          deviceState,
          trigger,
          reference,
          procStatus,
          childProcID,
          powerSamplingPeriodInMilliSeconds,
          tuningTimeWindowInMilliSeconds,
          logger);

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

        results.push_back(currentResult);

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
        updateChildStatus(childProcID, procStatus);
      }
      logFinalScores(results, reference, criterion, *device);
      return static_cast<unsigned long>(criterion.pickBest(results, reference).appliedPowerCapInWatts_ * 1e6);
    }
};
