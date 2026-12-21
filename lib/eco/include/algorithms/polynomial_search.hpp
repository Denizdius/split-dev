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

// Polynomial fit search, ported from GitLab akrz/split branch
// akrz/plynomial_search_algorithm (commit d7e8b8e) onto split-dev's
// OptimizationCriterion and measureCandidate (testPhaseRepeats).
//
// It measures 5 caps evenly spread over the search range (highest first),
// fits a quadratic of energy per instruction and of instructions per second
// against the cap, picks the cap the models predict to be best for the
// criterion, and measures that cap once to validate it. If that cap was
// already sampled, the validation is pooled with the sample. The best measured
// result (reference, samples or validation) wins, so a poor fit can never
// beat what was actually measured.
//
// Difference from the GitLab prototype: it fitted energy and duration per
// window. DEPO windows have a fixed length, so those two only track power and
// the prototype always picked the lowest cap for --en and --edp. Fitting the
// per-instruction quantities (the ones GSS and Linear Search score) keeps
// throughput in the model.

#pragma once

#include "algorithms/abstract_search_algorithm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

class PolynomialSearchAlgorithm : public SearchAlgorithm
{
  public:
    unsigned long operator() (
      std::shared_ptr<Device> device,
      DeviceStateAccumulator& deviceState,
      Trigger& trigger,
      const OptimizationCriterion& criterion,
      const PowAndPerfResult& reference,
      int& procStatus,
      int childProcID,
      int powerSamplingPeriodInMilliSeconds,
      int tuningTimeWindowInMilliSeconds,
      Logger& logger) const
    {
        const auto [minLimitInWatts, maxLimitInWatts] = device->getMinMaxLimitInWatts();
        const long long minMicro = static_cast<long long>(minLimitInWatts * 1e6);
        const long long maxMicro = static_cast<long long>(maxLimitInWatts * 1e6);
        if (minMicro >= maxMicro)
        {
            return static_cast<unsigned long>(maxMicro);
        }

        std::vector<PowAndPerfResult> samples;
        auto measure = [&](long long limitMicro) {
            return measureCandidate(
                static_cast<unsigned long>(limitMicro),
                device,
                deviceState,
                trigger,
                reference,
                procStatus,
                childProcID,
                powerSamplingPeriodInMilliSeconds,
                tuningTimeWindowInMilliSeconds,
                logger);
        };

        for (const long long cap : sampleCaps(minMicro, maxMicro))
        {
            if (!procStatus) break;
            samples.push_back(measure(cap));
            updateChildStatus(childProcID, procStatus);
        }

        if (procStatus && samples.size() >= MIN_POINTS_FOR_MODEL)
        {
            const auto epi = fitQuadratic(samples, [](const PowAndPerfResult& r) { return r.getEnergyPerInstr(); });
            const auto ips = fitQuadratic(samples, [&](const PowAndPerfResult& r) { return criterion.speed(r, reference); });
            const long long predicted = predictBestCap(minMicro, maxMicro, epi, ips, criterion, reference);
            std::cout << "#--------------------------------\n"
                      << "# Polynomial search predicted cap: " << predicted / 1e6 << " (W, or MHz in clock-cap mode)\n"
                      << "#--------------------------------\n";
            auto validation = measure(predicted);
            // A validation at a cap that was already sampled is pooled with that
            // sample, so one lucky window can't decide the cap on its own.
            auto same = std::find_if(samples.begin(), samples.end(), [&](const PowAndPerfResult& r) {
                return std::lround(r.appliedPowerCapInWatts_) == std::lround(validation.appliedPowerCapInWatts_);
            });
            if (same != samples.end()) *same += validation;
            else samples.push_back(validation);
        }

        PowAndPerfResult bestResult = reference;
        for (const auto& r : samples)
        {
            if (criterion.isBetter(bestResult, r, reference)) bestResult = r;
        }

        if (!(bestResult.appliedPowerCapInWatts_ > 0.0))
        {
            return static_cast<unsigned long>(maxMicro);
        }
        return static_cast<unsigned long>(bestResult.appliedPowerCapInWatts_ * 1e6);
    }

    static constexpr int SAMPLE_COUNT = 5;
    static constexpr size_t MIN_POINTS_FOR_MODEL = 3;

    // SAMPLE_COUNT caps from max down to min, evenly spaced, without duplicates.
    static std::vector<long long> sampleCaps(long long minMicro, long long maxMicro)
    {
        std::vector<long long> caps;
        for (int i = 0; i < SAMPLE_COUNT; ++i)
        {
            const double t = static_cast<double>(i) / (SAMPLE_COUNT - 1);
            const long long cap = std::llround(maxMicro - t * (maxMicro - minMicro));
            if (caps.empty() || caps.back() != cap) caps.push_back(cap);
        }
        return caps;
    }

    struct QuadraticModel
    {
        double c0 {0.0};
        double c1 {0.0};
        double c2 {0.0};
        double minW {0.0};
        double maxW {1.0};

        double operator()(double capW) const
        {
            const double z = (capW - minW) / std::max(1e-9, maxW - minW);
            return c0 + c1 * z + c2 * z * z;
        }
    };

    // Least-squares quadratic in the cap, normalised to [0, 1] over the sampled caps.
    template <typename Getter>
    static QuadraticModel fitQuadratic(const std::vector<PowAndPerfResult>& samples, Getter getter)
    {
        QuadraticModel m;
        const auto [lo, hi] = std::minmax_element(samples.begin(), samples.end(),
            [](const PowAndPerfResult& l, const PowAndPerfResult& r) {
                return l.appliedPowerCapInWatts_ < r.appliedPowerCapInWatts_;
            });
        m.minW = lo->appliedPowerCapInWatts_;
        m.maxW = hi->appliedPowerCapInWatts_;

        double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, y0 = 0, y1 = 0, y2 = 0;
        const double denom = std::max(1e-9, m.maxW - m.minW);
        for (const auto& s : samples)
        {
            const double z = (s.appliedPowerCapInWatts_ - m.minW) / denom;
            const double y = getter(s);
            if (!std::isfinite(y)) continue;
            const double z2 = z * z;
            s0 += 1; s1 += z; s2 += z2; s3 += z2 * z; s4 += z2 * z2;
            y0 += y; y1 += y * z; y2 += y * z2;
        }

        std::array<std::array<double, 4>, 3> a {{{s0, s1, s2, y0},
                                                 {s1, s2, s3, y1},
                                                 {s2, s3, s4, y2}}};
        if (!solve3x3(a, m.c0, m.c1, m.c2))
        {
            m.c0 = y0 / std::max(1.0, s0);
            m.c1 = 0.0;
            m.c2 = 0.0;
        }
        return m;
    }

    // Scans the range in 1% steps and returns the cap the models rate best.
    static long long predictBestCap(long long minMicro, long long maxMicro,
                              const QuadraticModel& epi, const QuadraticModel& ips,
                              const OptimizationCriterion& criterion,
                              const PowAndPerfResult& reference)
    {
        const long long step = std::max(1LL, (maxMicro - minMicro) / 100);
        const double refIps = criterion.speed(reference, reference);
        const double refPower = reference.averageCorePowerInWatts_;
        const double k = criterion.getK();
        const double minIps = refIps * (1.0 - criterion.getMaxPerformanceLoss());

        long long bestCap = maxMicro;
        double bestScore = std::numeric_limits<double>::infinity();
        long long fastestCap = maxMicro;
        double fastestIps = -std::numeric_limits<double>::infinity();
        bool anyFeasible = false;

        for (long long cap = minMicro; cap <= maxMicro; cap += step)
        {
            const double w = cap / 1e6;
            const double e = epi(w);
            const double r = ips(w);
            if (!std::isfinite(e) || !std::isfinite(r) || e <= 0.0 || r <= 0.0) continue;

            if (r > fastestIps) { fastestIps = r; fastestCap = cap; }

            double score = e; // lower is better
            switch (criterion.getMetric())
            {
                case TargetMetric::MIN_E:
                    break;
                case TargetMetric::MIN_E_X_T:
                    score = -(r / e); // ips^2 / power, power = e * ips
                    break;
                case TargetMetric::MIN_M_PLUS:
                    score = (1.0 / k) * (refIps / r) * ((k - 1.0) * (e * r / refPower) + 1.0);
                    break;
                case TargetMetric::MIN_E_WITH_PERF_LIMIT:
                    if (r < minIps) continue;
                    break;
            }
            anyFeasible = true;
            if (score < bestScore) { bestScore = score; bestCap = cap; }
        }

        if (!anyFeasible) return fastestCap;
        return bestCap;
    }

  private:
    static bool solve3x3(std::array<std::array<double, 4>, 3>& a, double& x0, double& x1, double& x2)
    {
        for (int col = 0; col < 3; ++col)
        {
            int pivot = col;
            for (int row = col + 1; row < 3; ++row)
            {
                if (std::abs(a[row][col]) > std::abs(a[pivot][col])) pivot = row;
            }
            if (std::abs(a[pivot][col]) < 1e-12) return false;
            if (pivot != col) std::swap(a[pivot], a[col]);
            const double div = a[col][col];
            for (int j = col; j < 4; ++j) a[col][j] /= div;
            for (int row = 0; row < 3; ++row)
            {
                if (row == col) continue;
                const double f = a[row][col];
                for (int j = col; j < 4; ++j) a[row][j] -= f * a[col][j];
            }
        }
        x0 = a[0][3];
        x1 = a[1][3];
        x2 = a[2][3];
        return true;
    }
};
