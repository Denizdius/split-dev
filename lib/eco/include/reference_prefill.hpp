#pragma once

#include <optional>

#include "data_structures/power_and_perf_result.hpp"
#include "devices/kernel_counter.hpp"

// Prefill speed of the reference, pooled over all prefills that ran uncapped: everything before
// the first search, and the uncapped reference window of every later one. One window often holds a
// single short prefill, or none, which is too little to judge every candidate by.
class ReferencePrefill
{
  public:
    /// clockMode: the criterion scales the uncapped speed by the clock, so a capped reference
    /// (--keep-cap) takes the pooled speed too.
    explicit ReferencePrefill(bool clockMode) : clockMode_(clockMode) {}

    /// Whether a prefill speed is known already, so that the reference window need not wait for one.
    bool isTimed(const std::optional<DepoPromptState>& now) const
    {
      return tokens_ > 0.0 || (!started_ && now && now->promptTokens > 0 && now->prefillSeconds > 0.0);
    }

    /// Sets the prefill speed of a reference window that has just ended.
    void apply(PowAndPerfResult& reference, const std::optional<DepoPromptState>& now, bool uncapped)
    {
      if (uncapped && !started_ && now)
      {
        tokens_ = static_cast<double>(now->promptTokens);
        seconds_ = now->prefillSeconds;
        started_ = true;
      }
      else if (uncapped)
      {
        tokens_ += reference.prefillPromptTokens_;
        seconds_ += reference.prefillSeconds_;
      }
      if (tokens_ > 0.0 && seconds_ > 0.0
          && (uncapped || clockMode_ || reference.getPromptTokensPerSecond() <= 0.0))
      {
        reference.prefillPromptTokens_ = tokens_;
        reference.prefillSeconds_ = seconds_;
      }
    }

  private:
    bool clockMode_;
    bool started_ {false};
    double tokens_ {0.0};
    double seconds_ {0.0};
};
