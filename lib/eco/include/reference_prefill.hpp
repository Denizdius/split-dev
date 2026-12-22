#pragma once

#include <algorithm>
#include <optional>

#include "data_structures/power_and_perf_result.hpp"
#include "devices/kernel_counter.hpp"

// What the performance limit knows about prefill: its uncapped speed, and how many prompt tokens
// the app has per generated token. One window often holds a single short prefill, or none, so both
// are pooled: every prefill before the first search, then those of the uncapped reference windows
// and, with clock caps, of the test windows. They keep improving during a search, because a search
// that starts inside the first batch has seen all of its prompts but only part of its answers.
class ReferencePrefill
{
  public:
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
      if (reference.promptTokensPerToken_ > 0.0) promptTokensPerToken_ = reference.promptTokensPerToken_;
      if (tokens_ > 0.0 && seconds_ > 0.0
          && (uncapped || reference.getPromptTokensPerSecond() <= 0.0))
      {
        reference.prefillPromptTokens_ = tokens_;
        reference.prefillSeconds_ = seconds_;
      }
    }

    /// Learns from a test window. fullSpeedCap: the clock (MHz) at which prefill runs at full speed; its
    /// prefill time is scaled to that clock. 0 (power caps): the uncapped time is unknown and left out.
    void addTestWindow(const PowAndPerfResult& window, double fullSpeedCap)
    {
      if (window.promptTokensPerToken_ > 0.0) promptTokensPerToken_ = window.promptTokensPerToken_;
      if (fullSpeedCap > 0.0 && window.prefillSeconds_ > 0.0)
      {
        tokens_ += window.prefillPromptTokens_;
        seconds_ += window.prefillSeconds_ * std::min(1.0, window.appliedPowerCapInWatts_ / fullSpeedCap);
      }
    }

    /// Uncapped prefill speed; 0 when none was timed.
    double promptTokensPerSecond() const { return seconds_ > 0.0 ? tokens_ / seconds_ : 0.0; }
    /// Latest estimate; 0 when unknown.
    double promptTokensPerToken() const { return promptTokensPerToken_; }

  private:
    bool started_ {false};
    double tokens_ {0.0};
    double seconds_ {0.0};
    double promptTokensPerToken_ {0.0};
};
