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
