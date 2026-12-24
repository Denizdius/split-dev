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


class GoldenSectionSearchAlgorithm : public SearchAlgorithm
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
        // 64-bit: in clock-cap mode the unit is MHz, and 3000 MHz x 1e6 does not fit in an int.
        using Micro = long long;
        const Micro EPSILON = device->searchStopPercent() > 0.0
            ? static_cast<Micro>((maxLimitInWatts - minLimitInWatts) * (device->searchStopPercent() / 100.0) * 1e6)
            : (device->searchStopRange() > 0.0
                ? static_cast<Micro>(device->searchStopRange() * 1e6)
                : static_cast<Micro>((maxLimitInWatts - minLimitInWatts) * 1e6 / 25));

        Micro a = static_cast<Micro>(minLimitInWatts) * 1000000LL; // micro watts (micro MHz in clock-cap mode)
        Micro b = static_cast<Micro>(maxLimitInWatts) * 1000000LL;

        Micro leftCandidateInMicroiWatts = b - static_cast<Micro>(PHI * (b - a));
        Micro rightCandidateInMicroWatts = a + static_cast<Micro>(PHI * (b - a));

        bool measureL = true;
        bool measureR = true;

        PowAndPerfResult tmp = reference;
        std::vector<PowAndPerfResult> results;
        auto measure = [&](Micro limitMicro) {
            auto result = measureCandidate(
                static_cast<unsigned long>(limitMicro),
                device,
                deviceState,
                trigger,
                reference,
                procStatus,
                childProcID,
                powerSamplingPeriodInMilliSeconds,
                tuningTimeWindowInMilliSeconds,
                logger);
            results.push_back(result);
            return result;
        };

        while ((b - a) > EPSILON)
        {
          logCurrentRangeGSS(a, leftCandidateInMicroiWatts, rightCandidateInMicroWatts, b);
          auto fL = tmp;
          if (measureL)
          {
            fL = measure(leftCandidateInMicroiWatts);
          }
          auto fR = tmp;
          if (measureR)
          {
            fR = measure(rightCandidateInMicroWatts);
          }

          if (!criterion.isBetter(fL, fR, reference)) {
            // choose subrange [a, rightCandidateInMilliWatts]
            b = rightCandidateInMicroWatts;
            rightCandidateInMicroWatts = leftCandidateInMicroiWatts;
            tmp = fL;
            measureR = false;
            measureL = true;
            leftCandidateInMicroiWatts = b - static_cast<Micro>(PHI * (b - a));
          } else {
            // choose subrange [leftCandidateInMilliWatts, b]
            a = leftCandidateInMicroiWatts;
            leftCandidateInMicroiWatts = rightCandidateInMicroWatts;
            tmp = fR;
            measureR = true;
            measureL = false;
            rightCandidateInMicroWatts = a + static_cast<Micro>(PHI * (b - a));
          }
          updateChildStatus(childProcID, procStatus);
          if (!procStatus) break;
        }
        logFinalScores(results, reference, criterion, *device);
        const auto bestResult = criterion.pickBest(results, reference);
        if (!(bestResult.appliedPowerCapInWatts_ > 0.0))
        {
            return static_cast<unsigned long>(b); // cap read failed; fall back to the bracket's upper end
        }
        return static_cast<unsigned long>(bestResult.appliedPowerCapInWatts_ * 1e6);
    }
    static constexpr float PHI {(sqrt(5) - 1) / 2}; // this is equal 0.618 and it is reverse of 1.618
  private:
    // All four in limit units (W, or MHz in clock-cap mode).
    void logCurrentRangeGSS(long long a, long long left, long long right, long long b) const
    {
        std::cout << "#--------------------------------\n"
                  << "# Current GSS range: |"
                  << a / 1e6 << " "
                  << left / 1e6 << " "
                  << right / 1e6 << " "
                  << b / 1e6 << "|\n"
                  << "#--------------------------------\n";
    }
};
