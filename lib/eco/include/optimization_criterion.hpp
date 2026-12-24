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

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>
#include "data_structures/power_and_perf_result.hpp"
#include "phase_model.hpp"
#include "reference_prefill.hpp"
#include "step_load_model.hpp"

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

    // Score windows on load-corrected step time. The model may keep learning during a search,
    // so results are corrected whenever they are compared, not when they are measured.
    void setLoadModel(std::shared_ptr<const StepLoadModel> model)
    {
      loadModel_ = std::move(model);
    }

    // Judge the performance limit on the latest prefill estimates instead of those the reference
    // window ended with. Like the load model, they keep improving during a search.
    void setPrefill(std::shared_ptr<const ReferencePrefill> prefill)
    {
      prefill_ = std::move(prefill);
    }

    // Score windows on the job's mix of prefill and decode (--phase-aware). It keeps learning too.
    void setPhaseModel(std::shared_ptr<const PhaseModel> model)
    {
      phaseModel_ = std::move(model);
    }

    PowAndPerfResult corrected(
      const PowAndPerfResult& result,
      const PowAndPerfResult& reference) const
    {
      if (phaseModel_) return phaseModel_->correct(result, reference);
      return loadModel_ ? loadModel_->correct(result, reference) : result;
    }

    // Best of the measured results, or the reference if none beats it.
    PowAndPerfResult pickBest(
      const std::vector<PowAndPerfResult>& results,
      const PowAndPerfResult& reference) const
    {
      PowAndPerfResult best = reference;
      for (const auto& result : results)
      {
        if (isBetter(best, result, reference)) best = result;
      }
      return best;
    }

    bool isBetter(
      const PowAndPerfResult& measuredBest,
      const PowAndPerfResult& measuredCandidate,
      const PowAndPerfResult& reference) const
    {
      const auto currentBest = corrected(measuredBest, reference);
      const auto candidate = corrected(measuredCandidate, reference);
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

    // Speed the performance limit is judged on, in instructions (tokens) per second.
    // Normally the measured rate. With decode-only windows whose reference also timed
    // prefill, it is the overall rate: time per token = 1/decode speed + prompt tokens
    // per token / prefill speed. With clock caps prefill speed is the reference's times the
    // clock ratio: prefill is compute-bound, and the one prefill a window may hold is a noisier
    // measure than that. With power caps it is the window's own, or, if the window saw no
    // complete prefill, assumed to have slowed down as much as decode.
    double speed(
      const PowAndPerfResult& result,
      const PowAndPerfResult& reference) const
    {
      const double decodeSpeed = corrected(result, reference).getInstrPerSecond();
      double referencePrefillSpeed = reference.getPromptTokensPerSecond();
      double promptTokensPerToken = reference.promptTokensPerToken_;
      if (prefill_ && prefill_->promptTokensPerToken() > 0.0)
      {
        promptTokensPerToken = prefill_->promptTokensPerToken();
      }
      if (prefill_ && reference.fullPrefillSpeedCap_ > 0.0 && prefill_->promptTokensPerSecond() > 0.0)
      {
        referencePrefillSpeed = prefill_->promptTokensPerSecond();
      }
      if (!hasPerformanceLimit() || referencePrefillSpeed <= 0.0 || promptTokensPerToken <= 0.0)
      {
        return decodeSpeed;
      }
      double prefillSpeed = result.getPromptTokensPerSecond();
      if (reference.fullPrefillSpeedCap_ > 0.0)
      {
        prefillSpeed = referencePrefillSpeed
          * std::min(1.0, result.appliedPowerCapInWatts_ / reference.fullPrefillSpeedCap_);
      }
      else if (prefillSpeed <= 0.0)
      {
        prefillSpeed = referencePrefillSpeed * decodeSpeed / reference.getInstrPerSecond();
      }
      if (!(decodeSpeed > 0.0) || !(prefillSpeed > 0.0))
      {
        return 0.0;
      }
      return 1.0 / (1.0 / decodeSpeed + promptTokensPerToken / prefillSpeed);
    }

    bool isFeasible(
      const PowAndPerfResult& candidate,
      const PowAndPerfResult& reference) const
    {
      if (!hasPerformanceLimit())
      {
        return true;
      }

      const double referenceIps = speed(reference, reference);
      const double candidateIps = speed(candidate, reference);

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
      const double bestIps = speed(currentBest, reference);
      const double candidateIps = speed(candidate, reference);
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
    std::shared_ptr<const StepLoadModel> loadModel_;
    std::shared_ptr<const ReferencePrefill> prefill_;
    std::shared_ptr<const PhaseModel> phaseModel_;
};
