/*
   Copyright 2026, Adam Krzywaniak.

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

#include <cmath>
#include "data_structures/power_and_perf_result.hpp"

class OptimizationCriterion
{
  public:
    explicit OptimizationCriterion(
      TargetMetric metric,
      double maxPerformanceLoss = 0.03,
      double k = 2.0) :
      metric_(metric),
      maxPerformanceLoss_(maxPerformanceLoss),
      k_(k)
    {
    }

    bool isBetter(
      const PowAndPerfResult& currentBest,
      const PowAndPerfResult& candidate,
      const PowAndPerfResult& reference) const
    {
      switch (metric_)
      {
        case TargetMetric::MIN_E:
          return candidate.getEnergyPerInstr() < currentBest.getEnergyPerInstr();

        case TargetMetric::MIN_E_X_T:
          return candidate.getEnergyTimeProd() > currentBest.getEnergyTimeProd();

        case TargetMetric::MIN_M_PLUS:
          return candidate.computePlusMetric(reference, k_) <
                 currentBest.computePlusMetric(reference, k_);

        case TargetMetric::MIN_E_WITH_PERF_LIMIT:
          return isConstrainedEnergyBetter(currentBest, candidate, reference);
      }

      return false;
    }

    TargetMetric getMetric() const
    {
      return metric_;
    }

    double getK() const
    {
      return k_;
    }

    double getMaxPerformanceLoss() const
    {
      return maxPerformanceLoss_;
    }

    bool hasPerformanceLimit() const
    {
      return metric_ == TargetMetric::MIN_E_WITH_PERF_LIMIT;
    }

    bool isFeasible(
      const PowAndPerfResult& candidate,
      const PowAndPerfResult& reference) const
    {
      if (!hasPerformanceLimit())
      {
        return true;
      }

      const double referenceIps = reference.getInstrPerSecond();
      const double candidateIps = candidate.getInstrPerSecond();

      if (!std::isfinite(referenceIps) || referenceIps <= 0.0)
      {
        return false;
      }

      const double minimumAcceptedIps =
        referenceIps * (1.0 - maxPerformanceLoss_);

      return std::isfinite(candidateIps) &&
             candidateIps >= minimumAcceptedIps;
    }

  private:
    bool isConstrainedEnergyBetter(
      const PowAndPerfResult& currentBest,
      const PowAndPerfResult& candidate,
      const PowAndPerfResult& reference) const
    {
      const double bestIps = currentBest.getInstrPerSecond();
      const double candidateIps = candidate.getInstrPerSecond();
      const bool bestAccepted = isFeasible(currentBest, reference);
      const bool candidateAccepted = isFeasible(candidate, reference);

      if (bestAccepted != candidateAccepted)
      {
        return candidateAccepted;
      }

      if (!candidateAccepted)
      {
        return candidateIps > bestIps;
      }

      return candidate.getEnergyPerInstr() < currentBest.getEnergyPerInstr();
    }

    TargetMetric metric_;
    double maxPerformanceLoss_;
    double k_;
};
