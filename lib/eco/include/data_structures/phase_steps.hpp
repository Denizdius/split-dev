#pragma once

// Finished vLLM steps, split into the two phases (DEPO --phase-aware).
// Prefill steps are counted in prompt tokens, decode steps in steps.
struct PhaseSteps
{
    double prefillSeconds {0.0};
    double promptTokens {0.0};
    double decodeSeconds {0.0};
    double decodeSteps {0.0};
    double decodeRequests {0.0}; // running requests, summed over the decode steps

    double seconds() const { return prefillSeconds + decodeSeconds; }
};

inline PhaseSteps operator+(const PhaseSteps& a, const PhaseSteps& b)
{
    return {a.prefillSeconds + b.prefillSeconds, a.promptTokens + b.promptTokens,
            a.decodeSeconds + b.decodeSeconds, a.decodeSteps + b.decodeSteps,
            a.decodeRequests + b.decodeRequests};
}

/// Steps finished between two readings of the cumulative counter.
inline PhaseSteps operator-(const PhaseSteps& now, const PhaseSteps& before)
{
    return {now.prefillSeconds - before.prefillSeconds, now.promptTokens - before.promptTokens,
            now.decodeSeconds - before.decodeSeconds, now.decodeSteps - before.decodeSteps,
            now.decodeRequests - before.decodeRequests};
}

// Power readings of a window against the share of prefill (0 to 1) at that moment, kept as sums
// so that a line can be fitted through them.
struct PhasePower
{
    double n {0.0}, share {0.0}, watts {0.0}, shareShare {0.0}, shareWatts {0.0};

    void add(double prefillShare, double power)
    {
        n += 1.0;
        share += prefillShare;
        watts += power;
        shareShare += prefillShare * prefillShare;
        shareWatts += prefillShare * power;
    }

    PhasePower& operator+=(const PhasePower& other)
    {
        n += other.n;
        share += other.share;
        watts += other.watts;
        shareShare += other.shareShare;
        shareWatts += other.shareWatts;
        return *this;
    }
};
