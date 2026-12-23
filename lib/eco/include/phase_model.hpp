#pragma once

#include <algorithm>
#include <array>
#include <cmath>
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
//    without one of the phases needs no special case: that phase comes from the other windows.
//    Decode steps also take longer with more running requests, which change a lot inside a batch. So their
//    fit has a third part, c x running requests, and every cap is scored at the average number of the job.
//  - q: one number, learned from how power moves with the share of prefill inside the windows.
//  - Decode power: the window's average power with the effect of its prefill share taken out.
class PhaseModel
{
  public:
    /// Starts a new search. fullSpeedCap: the clock (MHz) an uncapped GPU runs at; caps above it change nothing.
    /// work: all steps of the app so far. Before the first search they all ran uncapped, so they all count
    /// towards the speed of the reference; later searches add their own reference window.
    void start(const PowAndPerfResult& reference, double fullSpeedCap, const PhaseSteps& work)
    {
        uncapped_ = windows_.empty() ? work : uncapped_ + reference.phaseSteps_;
        fullSpeedCap_ = fullSpeedCap;
        work_ = work;
        windows_ = {reference};
        windows_.front().phaseSteps_ = uncapped_;
    }

    void addWindow(const PowAndPerfResult& window) { windows_.push_back(window); }

    /// All steps of the app so far: the mix of prefill and decode to score for.
    void setWork(const PhaseSteps& work) { work_ = work; }
    const PhaseSteps& work() const { return work_; }

    double prefillSeconds(double cap) const
    {
        return work_.promptTokens * secondsPerUnit(cap, &PhaseSteps::prefillSeconds, &PhaseSteps::promptTokens, nullptr);
    }

    double decodeSeconds(double cap) const
    {
        return work_.decodeSteps * secondsPerUnit(cap, &PhaseSteps::decodeSeconds, &PhaseSteps::decodeSteps, &PhaseSteps::decodeRequests);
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

    // a + b / cap + c x running requests, least squares through the windows, weighted by their work in
    // this phase. No part can be negative.
    double secondsPerUnit(double cap, double PhaseSteps::*seconds, double PhaseSteps::*units, double PhaseSteps::*requests) const
    {
        std::array<double, 3> xy {};                // part x time
        std::array<std::array<double, 3>, 3> xx {}; // part x part
        const double scale = fullCap();             // keeps the parts of similar size
        const auto parts = [&](double atCap, const PhaseSteps& steps) {
            return std::array<double, 3> {scale / limited(atCap), 1.0, requests && steps.*units > 0.0 ? steps.*requests / (steps.*units) : 0.0};
        };
        for (const auto& window : windows_)
        {
            const auto& steps = window.phaseSteps_;
            if (steps.*seconds <= 0.0 || steps.*units <= 0.0) continue;
            const auto x = parts(window.appliedPowerCapInWatts_, steps);
            for (int i = 0; i < 3; ++i)
            {
                xy[i] += x[i] * (steps.*seconds);
                for (int k = 0; k < 3; ++k) xx[i][k] += steps.*units * x[i] * x[k];
            }
        }
        const auto fit = nonNegativeFit(xx, xy);
        const auto x = parts(cap, work_);
        return fit[0] * x[0] + fit[1] * x[1] + fit[2] * x[2];
    }

    // Improves one part at a time until nothing changes. The part that follows the clock goes first, so if all
    // windows ran at one cap, it gets all of the time.
    static std::array<double, 3> nonNegativeFit(const std::array<std::array<double, 3>, 3>& xx, const std::array<double, 3>& xy)
    {
        std::array<double, 3> fit {};
        for (int round = 0; round < 100000; ++round)
        {
            double change = 0.0;
            for (int i = 0; i < 3; ++i)
            {
                if (xx[i][i] <= 0.0) continue;
                const double rest = xy[i] - xx[i][0] * fit[0] - xx[i][1] * fit[1] - xx[i][2] * fit[2];
                const double better = std::max(0.0, fit[i] + rest / xx[i][i]);
                change = std::max(change, std::abs(better - fit[i]) * xx[i][i]);
                fit[i] = better;
            }
            if (change <= 1e-13 * xy[1]) break;
        }
        return fit;
    }

    /// The cap of the uncapped reference, which is the first window.
    double fullCap() const { return windows_.empty() ? 1.0 : limited(windows_.front().appliedPowerCapInWatts_); }
    double limited(double cap) const { return fullSpeedCap_ > 0.0 ? std::min(cap, fullSpeedCap_) : cap; }

    std::vector<PowAndPerfResult> windows_;
    double fullSpeedCap_ {0.0};
    PhaseSteps work_;
    PhaseSteps uncapped_; // all steps known to have run uncapped
};
