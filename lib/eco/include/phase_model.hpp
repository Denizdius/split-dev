#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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
//   energy(f) = decode power(f) x (decode time(f) + q(f) x prefill time(f)),   q = prefill power / decode power
//
// The amounts of work are the same for every f, so only the four measured quantities differ:
//  - Time per prompt token and per decode step: a + b / f, fitted through all windows of the search.
//    a is the part that does not depend on the clock (memory), b the part that does (compute). A window
//    without one of the phases needs no special case: that phase comes from the other windows.
//    Decode steps also take longer with more running requests, which change a lot inside a batch. So their
//    fit has a third part, c x running requests, and every cap is scored at the average number of the job.
//  - q(f): the power of each phase is a + b x f^3, fitted through the power readings of all windows. Prefill
//    computes more, so its power rises faster with the clock: q can be 1.2 at full speed and 0.95 at 2100 MHz.
//  - Decode power: the window's own average power with the effect of its prefill share taken out.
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

    /// q: prefill power / decode power at this cap. 1 if no reading saw prefill, or none saw decode.
    double prefillPowerRatio(double cap) const
    {
        // Parts: decode power that follows the clock, fixed decode power, and the same two for prefill.
        std::array<double, 4> xy {};
        std::array<std::array<double, 4>, 4> xx {};
        for (const auto& window : windows_)
        {
            const auto& p = window.phasePower_;
            const std::array<double, 2> x {cubed(window.appliedPowerCapInWatts_), 1.0};
            const double decodeDecode = p.n - 2.0 * p.share + p.shareShare; // sums of (1 - share)^2 ...
            const double decodePrefill = p.share - p.shareShare;            // ... and (1 - share) x share
            for (int i = 0; i < 2; ++i)
            {
                xy[i] += x[i] * (p.watts - p.shareWatts);
                xy[i + 2] += x[i] * p.shareWatts;
                for (int k = 0; k < 2; ++k)
                {
                    xx[i][k] += x[i] * x[k] * decodeDecode;
                    xx[i][k + 2] += x[i] * x[k] * decodePrefill;
                    xx[i + 2][k] += x[i] * x[k] * decodePrefill;
                    xx[i + 2][k + 2] += x[i] * x[k] * p.shareShare;
                }
            }
        }
        const auto fit = nonNegativeFit(xx, xy);
        const double decodeWatts = fit[0] * cubed(cap) + fit[1];
        const double prefillWatts = fit[2] * cubed(cap) + fit[3];
        if (decodeWatts <= 0.0 || prefillWatts <= 0.0) return 1.0;
        return std::clamp(prefillWatts / decodeWatts, 0.5, 2.0); // the bounds only stop outliers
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
        const double q = prefillPowerRatio(window.appliedPowerCapInWatts_);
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
    template <std::size_t N>
    static std::array<double, N> nonNegativeFit(const std::array<std::array<double, N>, N>& xx, const std::array<double, N>& xy)
    {
        std::array<double, N> fit {};
        for (int round = 0; round < 100000; ++round)
        {
            double change = 0.0;
            for (std::size_t i = 0; i < N; ++i)
            {
                if (xx[i][i] <= 0.0) continue;
                double rest = xy[i];
                for (std::size_t k = 0; k < N; ++k) rest -= xx[i][k] * fit[k];
                const double better = std::max(0.0, fit[i] + rest / xx[i][i]);
                change = std::max(change, std::abs(better - fit[i]) * xx[i][i]);
                fit[i] = better;
            }
            if (change <= 1e-13 * *std::max_element(xy.begin(), xy.end())) break;
        }
        return fit;
    }

    /// The cap of the uncapped reference, which is the first window.
    double fullCap() const { return windows_.empty() ? 1.0 : limited(windows_.front().appliedPowerCapInWatts_); }
    double cubed(double cap) const { return std::pow(limited(cap) / fullCap(), 3.0); }
    double limited(double cap) const { return fullSpeedCap_ > 0.0 ? std::min(cap, fullSpeedCap_) : cap; }

    std::vector<PowAndPerfResult> windows_;
    double fullSpeedCap_ {0.0};
    PhaseSteps work_;
    PhaseSteps uncapped_; // all steps known to have run uncapped
};
