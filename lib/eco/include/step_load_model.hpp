#pragma once

#include <cmath>
#include <limits>
#include <vector>

#include "data_structures/decode_steps.hpp"
#include "data_structures/power_and_perf_result.hpp"

// Load-corrected decode speed (DEPO --load-corrected).
//
// Tokens per second depends on how many requests happen to run during a window, which hides the
// effect of the cap. The model is: step time = k x (1 + rho x running). Every window has its own k
// (its cap), and one rho, a property of the workload, is shared by all of them. rho is refitted
// after each window of a search. The speed of a window is then its work, the sum of
// (1 + rho x running) over its steps, per second of step time.
class StepLoadModel
{
  public:
    static constexpr double MIN_STEPS = 10.0; // fewer steps than this give no usable speed

    void addWindow(const DecodeSteps& steps)
    {
        if (countSteps(steps) < MIN_STEPS) return;
        windows_.push_back(steps);
        fit();
    }

    void clear()
    {
        windows_.clear();
        rho_ = 0.0;
    }

    double rho() const { return rho_; }
    size_t windowCount() const { return windows_.size(); }

    /// Work per second of step time; 0 when there are too few steps.
    double speed(const DecodeSteps& steps) const
    {
        if (countSteps(steps) < MIN_STEPS) return 0.0;
        double work = 0.0, seconds = 0.0;
        for (const auto& [running, group] : steps)
        {
            work += group.count * (1.0 + rho_ * running);
            seconds += group.seconds;
        }
        return seconds > 0.0 ? work / seconds : 0.0;
    }

    /// The window as it would have been under the reference's load: the same time and power, with the
    /// token count set by the corrected speed. Every metric can then be scored on it as usual.
    /// Returned unchanged when either side has no step data.
    PowAndPerfResult correct(const PowAndPerfResult& result, const PowAndPerfResult& reference) const
    {
        const double own = speed(result.decodeSteps_);
        const double base = speed(reference.decodeSteps_);
        if (own <= 0.0 || base <= 0.0) return result;
        PowAndPerfResult corrected = result;
        corrected.instructionsCount_ = reference.getInstrPerSecond() * (own / base) * result.periodInSeconds_;
        corrected.decodeSteps_.clear(); // corrected once
        return corrected;
    }

  private:
    static double countSteps(const DecodeSteps& steps)
    {
        double n = 0.0;
        for (const auto& entry : steps) n += entry.second.count;
        return n;
    }

    // Least squares on log step time, weighted by steps. For a given rho the best k of a window is
    // the weighted mean of its residuals, so only rho needs a search: 0, then 1e-4 to 1 on a log grid.
    void fit()
    {
        constexpr int GRID = 160;
        double best = squaredError(0.0);
        rho_ = 0.0;
        for (int i = 0; i <= GRID; ++i)
        {
            const double rho = std::pow(10.0, -4.0 + 4.0 * i / GRID);
            const double error = squaredError(rho);
            // Without any spread in running requests every rho fits equally well; keep 0 then.
            if (error < best * (1.0 - 1e-9) - 1e-12)
            {
                best = error;
                rho_ = rho;
            }
        }
    }

    double squaredError(double rho) const
    {
        double total = 0.0;
        for (const auto& steps : windows_)
        {
            double weight = 0.0, sum = 0.0, sumSquares = 0.0;
            for (const auto& [running, group] : steps)
            {
                const double residual = std::log(group.seconds / group.count) - std::log1p(rho * running);
                weight += group.count;
                sum += group.count * residual;
                sumSquares += group.count * residual * residual;
            }
            total += sumSquares - sum * sum / weight;
        }
        return total;
    }

    std::vector<DecodeSteps> windows_;
    double rho_ {0.0};
};
