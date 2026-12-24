#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "data_structures/decode_steps.hpp"
#include "data_structures/power_and_perf_result.hpp"

// Load-corrected decode speed (DEPO --load-corrected).
//
// Tokens per second depends on how many requests happen to run during a window, which hides the
// effect of the cap. The model is: step time = k x load(running). Every window has its own k (its
// cap), and one load curve, a property of the workload, is shared by all of them. It is refitted
// after each window of a search. The speed of a window is then its work, the sum of load(running)
// over its steps, per second of step time.
//
// One window sees only a narrow range of running requests, and the slope inside it says little about
// the distance to a window with half as many. Comparing windows needs the effect of the cap apart
// from that of the load. With clock caps it is known well enough for that: step time grows as
// (full-speed clock / clock)^beta with one beta from 0 (memory-bound) to 1 (compute-bound), so
// log load(running) can be a quadratic fitted across all windows. With power caps the curve is
// 1 + rho x running, fitted inside the windows only.
class StepLoadModel
{
  public:
    static constexpr double MIN_STEPS = 10.0; // fewer steps than this give no usable speed

    /// cap: the window's cap, in MHz with clock caps.
    void addWindow(const DecodeSteps& steps, double cap = 0.0)
    {
        if (countSteps(steps) < MIN_STEPS) return;
        windows_.push_back({steps, cap});
        fit();
    }

    /// The clock (MHz) an uncapped window runs at. Turns on the fit across clocks; 0 = power caps.
    void setFullSpeedClock(double mhz)
    {
        fullSpeedClock_ = mhz;
        fit();
    }

    void clear()
    {
        windows_.clear();
        fullSpeedClock_ = 0.0;
        rho_ = linear_ = quadratic_ = 0.0;
    }

    double rho() const { return rho_; }
    size_t windowCount() const { return windows_.size(); }

    /// Relative step time with this many running requests.
    double load(double running) const
    {
        return fullSpeedClock_ > 0.0 ? std::exp(running * (linear_ + quadratic_ * running)) : 1.0 + rho_ * running;
    }

    /// Average load of the steps; 0 when there are none.
    double averageLoad(const DecodeSteps& steps) const
    {
        const double n = countSteps(steps);
        return n > 0.0 ? work(steps) / n : 0.0;
    }

    /// Work per second of step time; 0 when there are too few steps.
    double speed(const DecodeSteps& steps) const
    {
        if (countSteps(steps) < MIN_STEPS) return 0.0;
        double seconds = 0.0;
        for (const auto& entry : steps) seconds += entry.second.seconds;
        return seconds > 0.0 ? work(steps) / seconds : 0.0;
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
    struct Window
    {
        DecodeSteps steps;
        double cap;
    };

    static double countSteps(const DecodeSteps& steps)
    {
        double n = 0.0;
        for (const auto& entry : steps) n += entry.second.count;
        return n;
    }

    double work(const DecodeSteps& steps) const
    {
        double sum = 0.0;
        for (const auto& [running, group] : steps) sum += group.count * load(running);
        return sum;
    }

    void fit()
    {
        if (windows_.empty()) return;
        if (fullSpeedClock_ > 0.0) fitAcrossClocks();
        else fitWithinWindows();
    }

    // Least squares on log step time, weighted by steps, with one intercept for all windows:
    // log step time = c + a x n + b x n^2 + beta x log(full-speed clock / clock), n = running / most running.
    void fitAcrossClocks()
    {
        double most = 1.0;
        for (const auto& window : windows_) most = std::max(most, static_cast<double>(window.steps.rbegin()->first));

        std::vector<Row> rows;
        for (const auto& [steps, cap] : windows_)
        {
            const double slowdown = cap > 0.0 && cap < fullSpeedClock_ ? std::log(fullSpeedClock_ / cap) : 0.0;
            for (const auto& [running, group] : steps)
            {
                const double n = running / most;
                rows.push_back({{n, n * n, slowdown}, std::log(group.seconds / group.count), group.count});
            }
        }
        auto [a, b, beta] = solve(rows);
        if (beta < 0.0 || beta > 1.0)
        {
            const double fixed = beta < 0.0 ? 0.0 : 1.0;
            for (auto& row : rows)
            {
                row.y -= fixed * row.x[2];
                row.x[2] = 0.0;
            }
            const auto again = solve(rows);
            a = again[0];
            b = again[1];
        }
        linear_ = a / most;
        quadratic_ = b / (most * most);
    }

    struct Row
    {
        std::array<double, 3> x;
        double y;
        double weight;
    };

    // Weighted least squares with an intercept. A tiny ridge keeps terms at 0 that the data say nothing about.
    static std::array<double, 3> solve(const std::vector<Row>& rows)
    {
        constexpr std::array<double, 3> RIDGE {1e-6, 1e-5, 1e-6};
        double total = 0.0, meanY = 0.0;
        std::array<double, 3> mean {};
        for (const auto& row : rows)
        {
            total += row.weight;
            meanY += row.weight * row.y;
            for (int i = 0; i < 3; ++i) mean[i] += row.weight * row.x[i];
        }
        meanY /= total;
        for (auto& m : mean) m /= total;

        double A[3][4] = {};
        for (const auto& row : rows)
        {
            for (int i = 0; i < 3; ++i)
            {
                const double xi = row.weight / total * (row.x[i] - mean[i]);
                for (int j = 0; j < 3; ++j) A[i][j] += xi * (row.x[j] - mean[j]);
                A[i][3] += xi * (row.y - meanY);
            }
        }
        for (int i = 0; i < 3; ++i) A[i][i] += RIDGE[i];

        // Gauss elimination; the ridge makes the matrix positive definite, so no pivoting is needed.
        for (int i = 0; i < 3; ++i)
        {
            for (int r = i + 1; r < 3; ++r)
            {
                const double factor = A[r][i] / A[i][i];
                for (int c = i; c < 4; ++c) A[r][c] -= factor * A[i][c];
            }
        }
        std::array<double, 3> x {};
        for (int i = 2; i >= 0; --i)
        {
            double rest = A[i][3];
            for (int c = i + 1; c < 3; ++c) rest -= A[i][c] * x[c];
            x[i] = rest / A[i][i];
        }
        return x;
    }

    // Least squares on log step time, weighted by steps. For a given rho the best k of a window is
    // the weighted mean of its residuals, so only rho needs a search: 0, then 1e-4 to 1 on a log grid.
    void fitWithinWindows()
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
        for (const auto& [steps, cap] : windows_)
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

    std::vector<Window> windows_;
    double fullSpeedClock_ {0.0};
    double rho_ {0.0};                         // power caps
    double linear_ {0.0}, quadratic_ {0.0};    // clock caps: log load = running x (linear + quadratic x running)
};
