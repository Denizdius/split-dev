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
//   energy(f) = prefill power(f) x prefill time(f) + decode power(f) x decode time(f)
//
//   prefill time(f) = prompt tokens x (a + b / f)
//   decode time(f)  = decode steps  x (a + b / f + c / f^3 + d x running requests)
//   power(f)        = a + b x f^3 + c x f^9, one curve for prefill and one for decode
//
// Each curve is a least-squares fit through all windows of the search, and no part can be negative:
//  - A window without one of the phases needs no special case: that phase comes from the other windows.
//  - Prefill follows the clock. Decode often waits for memory near full speed and follows the clock only
//    further down; 1 / f^3 has that shape. Running requests change a lot inside a batch, so every cap is
//    scored at the average number of the job.
//  - Power grows about with f^3 (frequency x voltage^2). Some GPUs climb far more steeply near full speed;
//    that is what f^9 is for.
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

    struct Watts
    {
        double prefill {0.0};
        double decode {0.0};
    };

    /// Power of both phases at this cap. A reading taken while a share s of the time was prefill counts as
    /// s x prefill power + (1 - s) x decode power. A phase that no reading saw gets the power of the other.
    Watts watts(double cap) const
    {
        const auto curve = [this](double f) { return std::array<double, 3> {std::pow(speed(f), 3.0), 1.0, std::pow(speed(f), 9.0)}; };
        std::array<double, 6> xy {}; // decode's three parts, then prefill's
        std::array<std::array<double, 6>, 6> xx {};
        for (const auto& window : windows_)
        {
            const auto& p = window.phasePower_;
            const auto x = curve(window.appliedPowerCapInWatts_);
            const double decodeDecode = p.n - 2.0 * p.share + p.shareShare; // sums over the readings of (1 - s)^2,
            const double decodePrefill = p.share - p.shareShare;            // (1 - s) x s
            const double prefillPrefill = p.shareShare;                     // and s^2
            for (int i = 0; i < 3; ++i)
            {
                xy[i] += x[i] * (p.watts - p.shareWatts);
                xy[i + 3] += x[i] * p.shareWatts;
                for (int k = 0; k < 3; ++k)
                {
                    xx[i][k] += x[i] * x[k] * decodeDecode;
                    xx[i][k + 3] += x[i] * x[k] * decodePrefill;
                    xx[i + 3][k] += x[i] * x[k] * decodePrefill;
                    xx[i + 3][k + 3] += x[i] * x[k] * prefillPrefill;
                }
            }
        }
        const auto fit = nonNegativeFit(xx, xy);
        const auto x = curve(cap);
        Watts result {fit[3] * x[0] + fit[4] * x[1] + fit[5] * x[2], fit[0] * x[0] + fit[1] * x[1] + fit[2] * x[2]};
        if (result.prefill <= 0.0) result.prefill = result.decode;
        if (result.decode <= 0.0) result.decode = result.prefill;
        return result;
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

    /// Time and energy of the work so far at the window's cap; nothing if the window saw no step.
    Total total(const PowAndPerfResult& window) const
    {
        if (window.phasePower_.n <= 0.0) return {};
        const double cap = window.appliedPowerCapInWatts_;
        const double prefill = prefillSeconds(cap), decode = decodeSeconds(cap);
        const auto power = watts(cap);
        return {prefill + decode, power.prefill * prefill + power.decode * decode};
    }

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
        const auto fit = nonNegativeFit(xx, xy);
        const auto x = parts(cap, work_);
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
