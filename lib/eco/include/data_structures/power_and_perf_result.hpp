/*
   Copyright 2022-2024, Adam Krzywaniak.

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

#include "eco_constants.hpp"
#include "data_structures/decode_steps.hpp"
#include "data_structures/phase_steps.hpp"
#include <iostream>

struct PowAndPerfResult {
    PowAndPerfResult() = default;
    PowAndPerfResult(
        double instructions,
        double timeInSec,
        double powerLimit,
        double energy,
        double avgCorePower,
        double avgMemoryPower,
        double filteredPower) :
        instructionsCount_(instructions),
        periodInSeconds_(timeInSec),
        appliedPowerCapInWatts_(powerLimit),
        energyInJoules_(energy),
        averageCorePowerInWatts_(avgCorePower),
        averageMemoryPowerInWatts_(avgMemoryPower),
        filteredPowerOfLimitedDomainInWatts_(filteredPower)
        {
        }
    double getInstrPerSecond() const { return instructionsCount_/periodInSeconds_; }
    double getInstrPerJoule() const { return instructionsCount_/energyInJoules_; }
    double getEnergyPerInstr() const { return energyInJoules_/instructionsCount_; }
    double getEnergyTimeProd() const { return getInstrPerSecond() * getInstrPerSecond() / averageCorePowerInWatts_; }
    // Pure computation of the EDS (plus) metric relative to ref; does not touch myPlusMetric_.
    // Equals 1.0 when compared against itself.
    double computePlusMetric(const PowAndPerfResult& ref, double k) const;
    // Computes the metric and also caches it in myPlusMetric_ (for logging/compat).
    double checkPlusMetric(const PowAndPerfResult& ref, double k);
    friend std::ostream& operator<<(std::ostream&, const PowAndPerfResult&);
    bool isRightBetter(PowAndPerfResult&, TargetMetric = TargetMetric::MIN_E);
    double instructionsCount_ {0.01};
    double periodInSeconds_ {0.01};
    double appliedPowerCapInWatts_ {0.01};
    double energyInJoules_ {0.01};
    double averageCorePowerInWatts_ {0.01};
    double averageMemoryPowerInWatts_ {0.01};
    double filteredPowerOfLimitedDomainInWatts_ {0.01}; // assume that either Core or Memory is limited
    double myPlusMetric_ {1.0};

    // Decode-only windows: complete prefills seen during the window. They are not part of the
    // instructions, time and energy above. All 0 when prefill was not timed.
    double prefillPromptTokens_ {0.0};
    double prefillSeconds_ {0.0};
    double promptTokensPerToken_ {0.0}; // the app's prompt tokens per generated token so far
    DecodeSteps decodeSteps_; // decode-only engine steps in the window (--load-corrected); empty = not recorded
    PhaseSteps phaseSteps_; // vLLM steps finished in the window, by phase (--phase-aware)
    double clockMHz_ {0.0}; // mean SM clock in the window (--phase-aware with power caps); 0 = not recorded
    // Reference only, clock-cap mode: the clock (MHz) at which prefill ran at full speed; 0 = unknown.
    double fullPrefillSpeedCap_ {0.0};
    double getPromptTokensPerSecond() const { return prefillSeconds_ > 0.0 ? prefillPromptTokens_ / prefillSeconds_ : 0.0; }

    friend PowAndPerfResult& operator+=(PowAndPerfResult& left, const PowAndPerfResult& right)
    {
        left.clockMHz_ = (left.clockMHz_ * left.periodInSeconds_ + right.clockMHz_ * right.periodInSeconds_)
            / (left.periodInSeconds_ + right.periodInSeconds_);
        left.instructionsCount_ += right.instructionsCount_;
        left.periodInSeconds_ += right.periodInSeconds_;
        left.energyInJoules_ += right.energyInJoules_;
        left.averageCorePowerInWatts_ = left.energyInJoules_ / left.periodInSeconds_;
        // IMPORTANT:
        // Be aware that this operator is implemented for special use case so the assignment
        // of the latest powercap instead of accumulation of their values is intentional.
        left.appliedPowerCapInWatts_ = right.appliedPowerCapInWatts_;
        // INFO:
        // implementing below parameters handling only for the compatibility, but for now
        // it is expected that only above (instructions, time, energy and average power)
        // will be informative enough when accumulating several PowAndPerfResults
        left.filteredPowerOfLimitedDomainInWatts_ += right.filteredPowerOfLimitedDomainInWatts_;
        left.filteredPowerOfLimitedDomainInWatts_ /= 2;
        left.averageMemoryPowerInWatts_ += right.averageMemoryPowerInWatts_;
        left.averageMemoryPowerInWatts_ /= 2;
        left.prefillPromptTokens_ += right.prefillPromptTokens_;
        left.prefillSeconds_ += right.prefillSeconds_;
        addDecodeSteps(left.decodeSteps_, right.decodeSteps_);
        left.phaseSteps_ = left.phaseSteps_ + right.phaseSteps_;

        return left;
    }

};
