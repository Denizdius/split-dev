#pragma once

#include <map>

// Engine steps that only decoded, grouped by how many requests were running.
struct DecodeStepGroup
{
    double count {0.0};
    double seconds {0.0};
};

using DecodeSteps = std::map<int, DecodeStepGroup>; // running requests -> steps

inline void addDecodeSteps(DecodeSteps& sum, const DecodeSteps& more)
{
    for (const auto& [running, group] : more)
    {
        sum[running].count += group.count;
        sum[running].seconds += group.seconds;
    }
}

/// Steps counted between two readings of a cumulative counter.
inline DecodeSteps decodeStepsSince(const DecodeSteps& before, const DecodeSteps& now)
{
    DecodeSteps delta;
    for (const auto& [running, group] : now)
    {
        const auto old = before.find(running);
        const double count = group.count - (old == before.end() ? 0.0 : old->second.count);
        const double seconds = group.seconds - (old == before.end() ? 0.0 : old->second.seconds);
        if (count > 0.0 && seconds > 0.0) delta[running] = {count, seconds};
    }
    return delta;
}
