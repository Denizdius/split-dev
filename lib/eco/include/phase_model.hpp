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
//   time(f)   = prefill time(f) + decode time(f)
//   energy(f) = power(f) x time(f)
//
//   prefill time(f) = prompt tokens x (a + b / f)
//   decode time(f)  = decode steps  x (a + b / f + c / f^3 + d x running requests)
//   power(f)        = a + b x f^3 + c x f^9
//
// Each curve is a least-squares fit through all windows of the search, and no part can be negative:
//  - A window without one of the phases needs no special case: that phase comes from the other windows.
//  - Prefill follows the clock. Decode often waits for memory near full speed and follows the clock only
//    further down; 1 / f^3 has that shape. Running requests change a lot inside a batch, so every cap is
//    scored at the average number of the job.
//  - Power grows about with f^3 (frequency x voltage^2). Some GPUs climb far more steeply near full speed;
//    that is what f^9 is for. Both phases share this curve: it picks as well as one curve per phase, and it
//    needs no guess about which phase a power reading (an average over about 1 s) belongs to.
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
        const auto parts = [this](double f, const PhaseSteps&) { return std::array<double, 2> {1.0 / speed(f), 1.0}; };
        return work_.promptTokens * secondsPerUnit<2>(cap, &PhaseSteps::prefillSeconds, &PhaseSteps::promptTokens, parts);
    }

    double decodeSeconds(double cap) const
    {
        const auto parts = [this](double f, const PhaseSteps& steps) {
            const double running = steps.decodeSteps > 0.0 ? steps.decodeRequests / steps.decodeSteps : 0.0;
            return std::array<double, 4> {1.0 / speed(f), 1.0, std::pow(speed(f), -3.0), running};
        };
        return work_.decodeSteps * secondsPerUnit<4>(cap, &PhaseSteps::decodeSeconds, &PhaseSteps::decodeSteps, parts);
    }

    /// Power of the GPU at this cap.
    double watts(double cap) const
    {
        const auto parts = [this](double f) { return std::array<double, 3> {std::pow(speed(f), 3.0), 1.0, std::pow(speed(f), 9.0)}; };
        std::array<double, 3> xy {};                // part x power
        std::array<std::array<double, 3>, 3> xx {}; // part x part
        for (const auto& window : windows_)
        {
            if (window.phaseSteps_.seconds() <= 0.0) continue; // the GPU may have been idle
            const auto x = parts(window.appliedPowerCapInWatts_);
            const double weight = window.periodInSeconds_;
            for (std::size_t i = 0; i < 3; ++i)
            {
                xy[i] += weight * x[i] * window.averageCorePowerInWatts_;
                for (std::size_t k = 0; k < 3; ++k) xx[i][k] += weight * x[i] * x[k];
            }
        }
        return sumOfParts(nonNegativeFit(xx, xy), parts(cap));
    }

    /// The window as if it had done the job's mix of prefill and decode. It is expressed relative to the
    /// reference (the reference itself stays as measured), so every metric can score it as usual.
    /// Returned unchanged if the window or the reference has no step data.
    PowAndPerfResult correct(const PowAndPerfResult& result, const PowAndPerfResult& reference) const
    {
        if (result.phaseSteps_.seconds() <= 0.0 || reference.phaseSteps_.seconds() <= 0.0) return result;
        const double cap = result.appliedPowerCapInWatts_, full = reference.appliedPowerCapInWatts_;
        const double time = (prefillSeconds(cap) + decodeSeconds(cap)) / (prefillSeconds(full) + decodeSeconds(full));
        const double energy = time * watts(cap) / watts(full);
        if (!(time > 0.0) || !(energy > 0.0)) return result;
        PowAndPerfResult corrected = result;
        corrected.instructionsCount_ = reference.getInstrPerSecond() / time * result.periodInSeconds_;
        corrected.energyInJoules_ = reference.getEnergyPerInstr() * energy * corrected.instructionsCount_;
        corrected.averageCorePowerInWatts_ = corrected.energyInJoules_ / result.periodInSeconds_;
        corrected.phaseSteps_ = {}; // corrected once
        return corrected;
    }

  private:
    // Time per unit of work at this cap, fitted through the windows and weighted by their work in this phase.
    template <std::size_t N, typename Parts>
    double secondsPerUnit(double cap, double PhaseSteps::*seconds, double PhaseSteps::*units, const Parts& parts) const
    {
        std::array<double, N> xy {};                // part x time
        std::array<std::array<double, N>, N> xx {}; // part x part
        for (const auto& window : windows_)
        {
            const auto& steps = window.phaseSteps_;
            if (steps.*seconds <= 0.0 || steps.*units <= 0.0) continue;
            const auto x = parts(window.appliedPowerCapInWatts_, steps);
            for (std::size_t i = 0; i < N; ++i)
            {
                xy[i] += x[i] * (steps.*seconds);
                for (std::size_t k = 0; k < N; ++k) xx[i][k] += steps.*units * x[i] * x[k];
            }
        }
        return sumOfParts(nonNegativeFit(xx, xy), parts(cap, work_));
    }

    template <std::size_t N>
    static double sumOfParts(const std::array<double, N>& fit, const std::array<double, N>& x)
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < N; ++i) sum += fit[i] * x[i];
        return sum;
    }

    // Least squares without negative parts: solves every subset of the parts and keeps the best one. A larger
    // subset must be really better, so if all windows ran at one cap, the first part gets everything:
    // time then follows the clock, and power f^3.
    template <std::size_t N>
    static std::array<double, N> nonNegativeFit(const std::array<std::array<double, N>, N>& xx, const std::array<double, N>& xy)
    {
        std::array<double, N> best {};
        double bestGain = 0.0; // how much of the squared sum is explained
        for (unsigned subset = 1; subset < (1U << N); ++subset)
        {
            std::array<double, N> fit {};
            if (!solve(xx, xy, subset, fit)) continue;
            double gain = 0.0;
            for (std::size_t i = 0; i < N; ++i) gain += fit[i] * xy[i];
            if (gain <= bestGain * (1.0 + 1e-12)) continue;
            bestGain = gain;
            best = fit;
        }
        return best;
    }

    // Gauss-Jordan elimination over the parts in the subset. False if they cannot be told apart or one is negative.
    template <std::size_t N>
    static bool solve(std::array<std::array<double, N>, N> xx, std::array<double, N> xy, unsigned subset, std::array<double, N>& fit)
    {
        const auto used = [subset](std::size_t i) { return (subset >> i & 1U) != 0; };
        const auto original = xx;
        for (std::size_t i = 0; i < N; ++i)
        {
            if (!used(i)) continue;
            if (xx[i][i] <= 1e-9 * original[i][i]) return false;
            for (std::size_t row = 0; row < N; ++row)
            {
                if (row == i || !used(row)) continue;
                const double factor = xx[row][i] / xx[i][i];
                for (std::size_t k = 0; k < N; ++k) xx[row][k] -= factor * xx[i][k];
                xy[row] -= factor * xy[i];
            }
        }
        for (std::size_t i = 0; i < N; ++i)
        {
            if (!used(i)) continue;
            fit[i] = xy[i] / xx[i][i];
            if (fit[i] < 0.0) return false;
        }
        return true;
    }

    /// The cap of the uncapped reference, which is the first window.
    double fullCap() const { return windows_.empty() ? 1.0 : limited(windows_.front().appliedPowerCapInWatts_); }
    double speed(double cap) const { return limited(cap) / fullCap(); } // 1 = uncapped
    double limited(double cap) const { return fullSpeedCap_ > 0.0 ? std::min(cap, fullSpeedCap_) : cap; }

    std::vector<PowAndPerfResult> windows_;
    double fullSpeedCap_ {0.0};
    PhaseSteps work_;
    PhaseSteps uncapped_; // all steps known to have run uncapped
};
