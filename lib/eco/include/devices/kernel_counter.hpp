/*
   Copyright 2025, Deniz Karabacak.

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

#pragma once

#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

#include "data_structures/decode_steps.hpp"
#include "data_structures/phase_steps.hpp"

// Kernel counter files written by the CUPTI injection library (flushed periodically, atomically via rename):
//   kernels_count.<pid>                  total launches of that process
//   kernels_gpu_<domain-bus-dev>.<pid>   launches on one GPU, keyed by lowercase-hex PCI bus ID (e.g. kernels_gpu_0000-65-00.1234)
//   tokens_count.<pid>                   generated tokens of that process, written by the vLLM token counter
//                                        (profiling_injection/token_counter) when DEPO runs with --perf-counter tokens
//   prompt_state.<pid>                   "<prompt tokens of prefilled requests> <requests in flight> <prefill seconds>
//                                        <prompt tokens> <generated tokens of finished requests>" of that process,
//                                        written by the same counter for decode-only windows (DEPO_PROMPT_STATE=1)
//   decode_steps.<pid>                   lines "<running requests> <decode steps> <seconds>", cumulative, written by the
//                                        same counter for load-corrected speed (DEPO_DECODE_STEPS=1)
//   phase_steps.<pid>                    "<prefill seconds> <prompt tokens> <decode seconds> <decode steps>
//                                        <running requests summed over the decode steps>", cumulative,
//                                        written by vLLM's engine process for --phase-aware (DEPO_PHASE_STEPS=1)
// Each process writes its own files so workers cannot overwrite each other.
// DEPO sums those files. A missing directory or a half-written file contributes nothing; *.tmp files are ignored.

/// What DEPO uses as its "instructions" (work) counter on NVIDIA GPUs.
enum class DepoPerfCounterSource
{
    KERNELS, ///< kernel launches seen by the CUPTI injection (cuLaunchKernel*, not CUDA Graph replays)
    GRAPHS,  ///< as KERNELS, plus the kernel nodes of every CUDA Graph launch (INJECTION_COUNT_GRAPHS=1)
    TOKENS,  ///< generated tokens reported by the vLLM front end; no CUPTI injection
};

inline DepoPerfCounterSource& depoPerfCounterSource()
{
    static DepoPerfCounterSource source = DepoPerfCounterSource::KERNELS;
    return source;
}

inline const char* depoPerfCounterSourceName(DepoPerfCounterSource s)
{
    switch (s)
    {
        case DepoPerfCounterSource::GRAPHS: return "graphs";
        case DepoPerfCounterSource::TOKENS: return "tokens";
        default: return "kernels";
    }
}

inline bool hasDepoKernelCounterPrefix(const std::string& name, const std::string& prefix)
{
    if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".tmp") == 0)
    {
        return false;
    }
    return name == prefix || name.rfind(prefix + ".", 0) == 0;
}

inline bool isDepoKernelCounterFile(const std::string& name)
{
    if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".tmp") == 0)
    {
        return true; // stale temporary files are removed on clear as well
    }
    return name == "kernels_count" || name.rfind("kernels_count.", 0) == 0 || name.rfind("kernels_gpu_", 0) == 0
        || name.rfind("tokens_count.", 0) == 0 || name.rfind("prompt_state.", 0) == 0
        || name.rfind("decode_steps.", 0) == 0 || name.rfind("phase_steps.", 0) == 0;
}

/// Sum the first-line values of all regular files in the cwd whose name matches \p prefix(.<pid>).
inline unsigned long long sumDepoKernelCountFilesWithPrefix(const std::string& prefix)
{
    namespace fs = std::filesystem;
    unsigned long long sum = 0;
    std::error_code ec;
    fs::directory_iterator it(".", ec);
    if (ec)
    {
        return 0;
    }
    const fs::directory_iterator end;
    for (; it != end; it.increment(ec))
    {
        if (ec)
        {
            break;
        }
        if (!it->is_regular_file())
        {
            continue;
        }
        const std::string name = it->path().filename().string();
        if (!hasDepoKernelCounterPrefix(name, prefix))
        {
            continue;
        }
        std::ifstream in(it->path());
        if (!in)
        {
            continue;
        }
        std::string line;
        if (!std::getline(in, line) || line.empty())
        {
            continue;
        }
        try
        {
            const long long value = std::stoll(line);
            if (value > 0)
            {
                sum += static_cast<unsigned long long>(value);
            }
        }
        catch (const std::exception&)
        {
        }
    }
    return sum;
}

inline unsigned long long sumDepoKernelCountFiles()
{
    return sumDepoKernelCountFilesWithPrefix("kernels_count");
}

inline unsigned long long sumDepoTokenCountFiles()
{
    return sumDepoKernelCountFilesWithPrefix("tokens_count");
}

/// Prefill progress of the vLLM front end, see prompt_state.<pid> above.
struct DepoPromptState
{
    unsigned long long promptTokens {0};     ///< prompt tokens of requests that produced their first token
    unsigned long long requestsInFlight {0}; ///< 0 means the engine is idle, not prefilling
    double prefillSeconds {0.0};             ///< engine time spent on those prompt tokens
    unsigned long long finishedPromptTokens {0}; ///< prompt and generated tokens of finished requests
    unsigned long long finishedTokens {0};
};

/// Sum of all prompt_state.<pid> files in the cwd; nullopt if no process writes one.
inline std::optional<DepoPromptState> readDepoPromptStateFiles()
{
    namespace fs = std::filesystem;
    std::optional<DepoPromptState> sum;
    std::error_code ec;
    for (fs::directory_iterator it(".", ec), end; !ec && it != end; it.increment(ec))
    {
        if (!hasDepoKernelCounterPrefix(it->path().filename().string(), "prompt_state"))
        {
            continue;
        }
        std::ifstream in(it->path());
        DepoPromptState one;
        if (in >> one.promptTokens >> one.requestsInFlight >> one.prefillSeconds
               >> one.finishedPromptTokens >> one.finishedTokens)
        {
            if (!sum) sum.emplace();
            sum->promptTokens += one.promptTokens;
            sum->requestsInFlight += one.requestsInFlight;
            sum->prefillSeconds += one.prefillSeconds;
            sum->finishedPromptTokens += one.finishedPromptTokens;
            sum->finishedTokens += one.finishedTokens;
        }
    }
    return sum;
}

/// Sum of all decode_steps.<pid> files in the cwd.
inline DecodeSteps readDepoDecodeStepFiles()
{
    namespace fs = std::filesystem;
    DecodeSteps sum;
    std::error_code ec;
    for (fs::directory_iterator it(".", ec), end; !ec && it != end; it.increment(ec))
    {
        if (!hasDepoKernelCounterPrefix(it->path().filename().string(), "decode_steps"))
        {
            continue;
        }
        std::ifstream in(it->path());
        int running = 0;
        DecodeStepGroup group;
        while (in >> running >> group.count >> group.seconds)
        {
            addDecodeSteps(sum, {{running, group}});
        }
    }
    return sum;
}

/// Sum of all phase_steps.<pid> files in the cwd.
inline PhaseSteps readDepoPhaseStepFiles()
{
    namespace fs = std::filesystem;
    PhaseSteps sum;
    std::error_code ec;
    for (fs::directory_iterator it(".", ec), end; !ec && it != end; it.increment(ec))
    {
        if (!hasDepoKernelCounterPrefix(it->path().filename().string(), "phase_steps"))
        {
            continue;
        }
        std::ifstream in(it->path());
        PhaseSteps one;
        if (in >> one.prefillSeconds >> one.promptTokens >> one.decodeSeconds >> one.decodeSteps >> one.decodeRequests)
        {
            sum = sum + one;
        }
    }
    return sum;
}

/// Work counter for the configured source (kernels and graphs share the kernels_count files).
inline unsigned long long sumDepoPerfCounterFiles()
{
    return depoPerfCounterSource() == DepoPerfCounterSource::TOKENS ? sumDepoTokenCountFiles()
                                                                     : sumDepoKernelCountFiles();
}

/// \p busKey is the PCI bus ID in file-name form, e.g. "0000-65-00".
inline unsigned long long sumDepoPerGpuKernelCountFiles(const std::string& busKey)
{
    return sumDepoKernelCountFilesWithPrefix("kernels_gpu_" + busKey);
}

inline void clearDepoKernelCounterFiles()
{
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::directory_iterator it(".", ec);
    if (ec)
    {
        return;
    }
    const fs::directory_iterator end;
    for (; it != end; it.increment(ec))
    {
        if (ec)
        {
            break;
        }
        if (!it->is_regular_file())
        {
            continue;
        }
        if (isDepoKernelCounterFile(it->path().filename().string()))
        {
            fs::remove(it->path(), ec);
        }
    }
}
