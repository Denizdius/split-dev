#pragma once

#include <algorithm>
#include <vector>

#include "data_structures/power_and_perf_result.hpp"

// Phase-aware scoring (DEPO --phase-aware).
//
// Prefill and decode react differently to the clock, and a short window can hold much more of one
// phase than the whole job does. So the phases are measured separately and put together again in the
// proportions of the job. For every cap f DEPO asks: how long would the work so far have taken at f,
// and how much energy?
//
//   time(f)   = prompt tokens x prefill time per prompt token(f) + decode steps x time per decode step(f)
//   energy(f) = decode power(f) x (decode time(f) + q x prefill time(f)),   q = prefill power / decode power
//
// The amounts of work are the same for every f, so only the four measured quantities differ:
//  - Time per prompt token and per decode step: a + b / f, fitted through all windows of the search.
//    a is the part that does not depend on the clock (memory), b the part that does (compute). A window
//    without one of the phases needs no special case: that phase comes from the other windows,
//    or from before the search if no window saw it.
//  - q: one number, learned from how power moves with the share of prefill inside the windows.
//  - Decode power: the window's average power with the effect of its prefill share taken out.
class PhaseModel
{
  public:
    /// Starts a new search. fullSpeedCap: the clock (MHz) an uncapped GPU runs at; caps above it change nothing.
    void start(const PowAndPerfResult& reference, double fullSpeedCap)
    {
        windows_.clear();
        fullSpeedCap_ = fullSpeedCap;
        addWindow(reference);
    }

    void addWindow(const PowAndPerfResult& window) { windows_.push_back(window); }

    /// All steps of the app so far: the mix of prefill and decode to score for.
    void setWork(const PhaseSteps& work) { work_ = work; }
    const PhaseSteps& work() const { return work_; }

    double prefillSeconds(double cap) const
    {
        return work_.promptTokens * secondsPerUnit(cap, &PhaseSteps::prefillSeconds, &PhaseSteps::promptTokens);
    }

    double decodeSeconds(double cap) const
    {
        return work_.decodeSteps * secondsPerUnit(cap, &PhaseSteps::decodeSeconds, &PhaseSteps::decodeSteps);
    }

    /// q: prefill power / decode power, the average over the windows that saw the share of prefill change.
    double prefillPowerRatio() const
    {
        double sum = 0.0, weights = 0.0;
        for (const auto& window : windows_)
        {
            const auto& p = window.phasePower_;
            if (p.n < 2.0) continue;
            const double spread = p.shareShare - p.share * p.share / p.n;
            if (spread < MIN_SPREAD) continue;
            const double slope = (p.shareWatts - p.share * p.watts / p.n) / spread;
            const double decodeWatts = (p.watts - slope * p.share) / p.n;
            if (decodeWatts <= 0.0) continue;
            sum += spread * (slope / decodeWatts);
            weights += spread;
        }
        // Prefill drew 22-67% more power than decode in our fixed-clock logs; the bounds only stop outliers.
        return weights > 0.0 ? std::clamp(1.0 + sum / weights, 1.0, 2.0) : 1.0;
    }

    /// The window as if it had done the job's mix of prefill and decode. It is expressed relative to the
    /// reference (the reference itself stays as measured), so every metric can score it as usual.
    /// Returned unchanged if the window or the reference has no step data.
    PowAndPerfResult correct(const PowAndPerfResult& result, const PowAndPerfResult& reference) const
    {
        const Total own = total(result);
        const Total base = total(reference);
        if (own.seconds <= 0.0 || own.joules <= 0.0 || base.seconds <= 0.0 || base.joules <= 0.0) return result;
        PowAndPerfResult corrected = result;
        corrected.instructionsCount_ = reference.getInstrPerSecond() * (base.seconds / own.seconds) * result.periodInSeconds_;
        corrected.energyInJoules_ = reference.getEnergyPerInstr() * (own.joules / base.joules) * corrected.instructionsCount_;
        corrected.averageCorePowerInWatts_ = corrected.energyInJoules_ / result.periodInSeconds_;
        corrected.phasePower_ = {}; // corrected once
        return corrected;
    }

  private:
    static constexpr double MIN_SPREAD = 0.5; // about one reading in pure prefill and one in pure decode

    struct Total
    {
        double seconds {0.0};
        double joules {0.0};
    };

    /// Time and energy of the work so far at the window's cap.
    Total total(const PowAndPerfResult& window) const
    {
        const auto& p = window.phasePower_;
        if (p.n <= 0.0) return {};
        const double prefill = prefillSeconds(window.appliedPowerCapInWatts_);
        const double decode = decodeSeconds(window.appliedPowerCapInWatts_);
        const double q = prefillPowerRatio();
        const double decodeWatts = (p.watts / p.n) / (1.0 + (q - 1.0) * p.share / p.n);
        return {prefill + decode, decodeWatts * (decode + q * prefill)};
    }

    // a + b / cap, least squares through the windows, weighted by their seconds in this phase.
    // Neither part can be negative. With a single cap, the phase is assumed to follow the clock (a = 0).
    double secondsPerUnit(double cap, double PhaseSteps::*seconds, double PhaseSteps::*units) const
    {
        double w = 0.0, x = 0.0, y = 0.0, xx = 0.0, xy = 0.0;
        for (const auto& window : windows_)
        {
            const double weight = window.phaseSteps_.*seconds;
            if (weight <= 0.0 || window.phaseSteps_.*units <= 0.0) continue;
            const double xi = inverse(window.appliedPowerCapInWatts_);
            const double yi = weight / (window.phaseSteps_.*units);
            w += weight;
            x += weight * xi;
            y += weight * yi;
            xx += weight * xi * xi;
            xy += weight * xi * yi;
        }
        if (w <= 0.0)
        {
            // Not in any window, only before the search (uncapped): take that speed and let it follow the clock.
            if (windows_.empty() || work_.*seconds <= 0.0 || work_.*units <= 0.0) return 0.0;
            return work_.*seconds / (work_.*units) * inverse(cap) / inverse(windows_.front().appliedPowerCapInWatts_);
        }
        const double spread = xx - x * x / w;
        double b = spread > 1e-9 * xx ? (xy - x * y / w) / spread : y / x;
        b = std::clamp(b, 0.0, y / x); // y / x is the slope of a line through the average with a = 0
        const double a = (y - b * x) / w;
        return a + b * inverse(cap);
    }

    double inverse(double cap) const
    {
        return 1.0 / (fullSpeedCap_ > 0.0 ? std::min(cap, fullSpeedCap_) : cap);
    }

    std::vector<PowAndPerfResult> windows_;
    double fullSpeedCap_ {0.0};
    PhaseSteps work_;
};
