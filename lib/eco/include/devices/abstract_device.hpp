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

#include <string>
#include <vector>
#include <memory>
#include <set>
#include <optional>
#include <cpucounters.h>
#include "eco_constants.hpp"
#include "devices/kernel_counter.hpp"
#include "reference_prefill.hpp"
#include "phase_model.hpp"
#include "step_load_model.hpp"

/// Decode-only windows (DEPO --decode-only): how the reference and test windows treat 0-token slices.
struct DecodeWindowOptions
{
    bool enabled {false};
    /// Extend the reference window by up to this long until one complete prefill was timed (0 = never).
    double referencePrefillWaitSec {0.0};
    /// The same for test windows, but only while the decode speed is at least
    /// minRelativeDecodeSpeed of the reference's.
    double prefillWaitSec {0.0};
    double minRelativeDecodeSpeed {0.0};
    /// Give up on a window after this much 0-token time; 0 = 4 windows, at least 15 s.
    double maxSkipSec {0.0};
    /// Load-corrected speed (DEPO --load-corrected): record decode steps and learn from every window. Null = off.
    std::shared_ptr<StepLoadModel> loadModel;
    /// Performance limit: what is known about prefill, updated by every test window. Null = off.
    std::shared_ptr<ReferencePrefill> prefill;
};

class Device
{
public:
    Device() {}
    virtual ~Device() = default;
    virtual std::string getName() const = 0;
    virtual std::pair<unsigned, unsigned> getMinMaxLimitInWatts() const = 0;
    virtual double getPowerLimitInWatts() const = 0;
    virtual void setPowerLimitInMicroWatts(unsigned long limitInMicroW) = 0;
    virtual void reset() = 0;
    virtual unsigned long long int getPerfCounter() const = 0;
    virtual double getCurrentPowerInWatts(std::optional<Domain>) const = 0;
    virtual void restoreDefaultLimits() = 0;
    virtual std::string getDeviceTypeString() const = 0;
    // Multi-subdevice support (default: single logical device)
    virtual size_t getNumSubdevices() const { return 1; }
    virtual double getCurrentPowerInWattsForSubdevice(size_t /*index*/) const { return getCurrentPowerInWatts(std::nullopt); }
    /// Enforced NVML/RAPL power limit for subdevice \p index (watts); default mirrors getPowerLimitInWatts().
    virtual double getPowerLimitInWattsForSubdevice(size_t /*index*/) const { return getPowerLimitInWatts(); }
    virtual std::string getSubdeviceLabel(size_t index) const { return std::to_string(index); }
    /// Power signal used for Wait Phase (doWaitPhase) SMA trigger. Default is overall device power.
    virtual double getTriggerPowerInWatts() const { return getCurrentPowerInWatts(std::nullopt); }
    /*
      triggerPowerApiSample - used to trigger next sample from Power Management API

      This method is required for generalization of DeviceStateAccumulator.
      Intel RAPL API depends on explicit triggering of next energy counter reads while
      other vendors (like, e.g., NVIDIA in NVML) do it automatically in the library.
      This makes defining this method OPTIONAL for most of vendors - the method definition
      may be just left empty. For Intel it needs to have Rapl::sample() method call.
    */
    virtual void triggerPowerApiSample() = 0;

    /// True when multi-GPU async mode: each subdevice can have a different power cap (e.g. DEPO --async).
    virtual bool usesIndependentSubdevicePowerCaps() const { return false; }

    // Clock-cap mode (DEPO --clock-cap). Once enabled, the limit methods above work on
    // the SM clock cap in MHz instead of the power cap in watts:
    //   getMinMaxLimitInWatts()     -> lowest and highest SM clock (MHz), search bounds applied
    //   getPowerLimitInWatts()      -> clock cap in force (MHz); the max clock when none is set
    //   setPowerLimitInMicroWatts() -> caps the SM clock at value / 1e6 MHz
    //   restoreDefaultLimits()      -> removes the clock cap
    // so the search algorithms run unchanged. Returns false if the device cannot do it.
    virtual bool enableClockCapMode() { return false; }
    virtual bool isClockCapMode() const { return false; }
    /// How long after a cap change the power reading still shows the cap before it (see SettledPower).
    /// Clock caps: 1.5 s, chosen from tests on an RTX 4070 Ti and a 5070 Ti; 1 s was too short.
    /// Power caps: none, the reading followed within one refresh (RTX 4070 Ti).
    virtual double powerSettleSeconds() const { return isClockCapMode() ? 1.5 : 0.0; }
    /// Current SM clock (MHz), if the device reports one.
    virtual std::optional<unsigned> getCurrentSmClockMHz() const { return std::nullopt; }
    /// Highest SM clock the device can run (max boost, MHz), if the device reports one.
    virtual std::optional<unsigned> getMaxSmClockMHz() const { return std::nullopt; }
    /// Optional search range in watts. Empty means the hardware min/max.
    void setSearchBoundsInWatts(std::optional<std::pair<unsigned, unsigned>> bounds) { searchBoundsW_ = std::move(bounds); }
    /// How many test phases to accumulate at each candidate. 1 keeps the original single measurement.
    void setSearchSampleRepeats(int repeats) { searchSampleRepeats_ = repeats < 1 ? 1 : repeats; }
    int searchSampleRepeats() const { return searchSampleRepeats_; }
    /// GSS stops once its range is this narrow (limit units: W, or MHz in clock-cap mode).
    /// 0 keeps the original rule: 1/25 of the starting range.
    void setSearchStopRange(double units) { searchStopRange_ = units > 0.0 ? units : 0.0; }
    double searchStopRange() const { return searchStopRange_; }
    /// GSS stops once its range shrinks to this % of the starting range (0 = use searchStopRange or 1/25).
    void setSearchStopPercent(double pct) { searchStopPercent_ = (pct > 0.0 && pct < 100.0) ? pct : 0.0; }
    double searchStopPercent() const { return searchStopPercent_; }
    void setDecodeWindowOptions(const DecodeWindowOptions& options) { decodeWindowOptions_ = options; }
    const DecodeWindowOptions& decodeWindowOptions() const { return decodeWindowOptions_; }
    /// Prefill progress of the app, if its token counter reports it (--perf-counter tokens).
    virtual std::optional<DepoPromptState> getPromptState() const
    {
        return depoPerfCounterSource() == DepoPerfCounterSource::TOKENS ? readDepoPromptStateFiles() : std::nullopt;
    }
    /// Cumulative decode steps of the app, if its token counter records them (--load-corrected).
    virtual DecodeSteps getDecodeSteps() const { return readDepoDecodeStepFiles(); }
    /// Phase-aware scoring (DEPO --phase-aware): measures windows by phase and learns from them. Null = off.
    void setPhaseModel(std::shared_ptr<PhaseModel> model) { phaseModel_ = std::move(model); }
    const std::shared_ptr<PhaseModel>& phaseModel() const { return phaseModel_; }
    /// All finished vLLM steps of the app by phase, if its token counter records them (--phase-aware).
    virtual PhaseSteps getPhaseSteps() const { return readDepoPhaseStepFiles(); }
    std::pair<unsigned, unsigned> applySearchBounds(std::pair<unsigned, unsigned> hardware) const
    {
        if (!searchBoundsW_) return hardware;
        unsigned lo = hardware.first;
        unsigned hi = hardware.second;
        if (searchBoundsW_->first > lo) lo = searchBoundsW_->first;
        if (searchBoundsW_->second < hi) hi = searchBoundsW_->second;
        if (hi <= lo) return hardware;
        return {lo, hi};
    }
    /// Apply one limit per subdevice (micro-watts). Default: use the first entry as a single cap.
    virtual void setPowerLimitsPerGpuMicroWatts(const std::vector<unsigned long>& microWattsPerSubdevice)
    {
        if (!microWattsPerSubdevice.empty())
        {
            setPowerLimitInMicroWatts(microWattsPerSubdevice.front());
        }
    }
    virtual std::vector<unsigned long> getCurrentPerGpuCapsMicroWatts() const { return {}; }
    /// Sweep only subdevice \p focusIndex while the others stay at \p baselineCapsMicroW.
    /// Default: no-op (single device, or devices without independent subdevice caps).
    virtual void beginPerGpuSearchSession(size_t /*focusIndex*/, const std::vector<unsigned long>& /*baselineCapsMicroW*/) {}
    virtual void endPerGpuSearchSession() {}

private:
    std::optional<std::pair<unsigned, unsigned>> searchBoundsW_;
    int searchSampleRepeats_ {1};
    double searchStopRange_ {0.0};
    double searchStopPercent_ {0.0};
    DecodeWindowOptions decodeWindowOptions_;
    std::shared_ptr<PhaseModel> phaseModel_;
};
