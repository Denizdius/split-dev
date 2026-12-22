#pragma once

#include <algorithm>

#include "data_structures/power_and_perf_result.hpp"

// The power of a measurement window without the readings that still show the clock before it.
//
// After a clock change NVML's power reading moves to the new level in steps, over more than a second,
// so a window that starts right away reads a mix of both clocks. Work and time count from the start
// of the window; only the power comes from the later slices.
class SettledPower
{
  public:
    static constexpr double MIN_MEASURED_S = 0.5; // one refresh of the reading

    /// settleSeconds: how long after a cap change power readings are not used; 0 = use all.
    explicit SettledPower(double settleSeconds) : settleSeconds_(settleSeconds) {}

    /// Windows that would end before the reading has settled are extended to this.
    int windowUs(int requestedUs) const
    {
        return settleSeconds_ > 0.0
            ? std::max(requestedUs, static_cast<int>((settleSeconds_ + MIN_MEASURED_S) * 1e6)) : requestedUs;
    }

    /// Call for every slice in order. counted: whether the slice is part of the window's result.
    void add(const PowAndPerfResult& slice, bool counted = true)
    {
        elapsedSeconds_ += slice.periodInSeconds_;
        if (!counted || elapsedSeconds_ <= settleSeconds_) return;
        joules_ += slice.energyInJoules_;
        seconds_ += slice.periodInSeconds_;
    }

    /// Sets the window's power and energy. Left as measured if no slice came late enough.
    void apply(PowAndPerfResult& window) const
    {
        if (settleSeconds_ <= 0.0 || seconds_ <= 0.0) return;
        window.averageCorePowerInWatts_ = joules_ / seconds_;
        window.energyInJoules_ = window.averageCorePowerInWatts_ * window.periodInSeconds_;
    }

  private:
    double settleSeconds_;
    double elapsedSeconds_ {0.0};
    double joules_ {0.0}, seconds_ {0.0};
};
