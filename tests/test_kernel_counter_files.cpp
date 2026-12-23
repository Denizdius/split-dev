#include "check.hpp"
#include "devices/kernel_counter.hpp"

#include <filesystem>
#include <fstream>
#include <unistd.h>

static void writeFile(const std::string& name, const std::string& content)
{
    std::ofstream(name) << content;
}

int main()
{
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("depo_kc_test_" + std::to_string(getpid()));
    fs::create_directories(dir);
    fs::current_path(dir);

    writeFile("kernels_count.1", "10");
    writeFile("kernels_count.2", "5");
    writeFile("kernels_count.3.tmp", "999");
    writeFile("kernels_gpu_0000-65-00.1", "7");
    writeFile("kernels_gpu_0000-65-00.2", "1");
    writeFile("kernels_gpu_0000-b3-00.1", "4");
    writeFile("kernels_gpu_0000-65-00.9.tmp", "500");

    CHECK(sumDepoKernelCountFiles() == 15ULL);
    CHECK(sumDepoPerGpuKernelCountFiles("0000-65-00") == 8ULL);
    CHECK(sumDepoPerGpuKernelCountFiles("0000-b3-00") == 4ULL);
    CHECK(sumDepoPerGpuKernelCountFiles("0000-ff-00") == 0ULL);

    // Token counter files (vLLM token counter) are read only in tokens mode.
    writeFile("tokens_count.1", "300");
    writeFile("tokens_count.2", "200");
    writeFile("tokens_count.2.tmp", "9999");
    CHECK(sumDepoTokenCountFiles() == 500ULL);
    CHECK(sumDepoKernelCountFiles() == 15ULL);
    CHECK(sumDepoPerfCounterFiles() == 15ULL);
    depoPerfCounterSource() = DepoPerfCounterSource::GRAPHS;
    CHECK(sumDepoPerfCounterFiles() == 15ULL);
    depoPerfCounterSource() = DepoPerfCounterSource::TOKENS;
    CHECK(sumDepoPerfCounterFiles() == 500ULL);
    depoPerfCounterSource() = DepoPerfCounterSource::KERNELS;

    // Prompt state: absent, then summed over processes; half-written files are ignored.
    CHECK(!readDepoPromptStateFiles().has_value());
    writeFile("prompt_state.1", "1000 8 0.5 600 60");
    writeFile("prompt_state.2", "500 0 0.25 500 40");
    writeFile("prompt_state.3", "7");
    writeFile("prompt_state.4.tmp", "9 9");
    const auto promptState = readDepoPromptStateFiles();
    CHECK(promptState && promptState->promptTokens == 1500ULL && promptState->requestsInFlight == 8ULL);
    CHECK(promptState->prefillSeconds == 0.75 && promptState->finishedPromptTokens == 1100ULL && promptState->finishedTokens == 100ULL);

    // Decode steps per running count, summed over processes; a cut-off last line is ignored.
    CHECK(readDepoDecodeStepFiles().empty());
    writeFile("decode_steps.1", "8 100 1.5\n7 10 0.125\n");
    writeFile("decode_steps.2", "8 50 0.5\n6 3");
    const auto steps = readDepoDecodeStepFiles();
    CHECK(steps.size() == 2 && steps.at(8).count == 150.0 && steps.at(8).seconds == 2.0 && steps.at(7).count == 10.0);

    // Prefill and decode steps, summed over processes; an incomplete file is ignored.
    CHECK(readDepoPhaseStepFiles().seconds() == 0.0);
    writeFile("phase_steps.1", "1.5 8192 0.25 30 240");
    writeFile("phase_steps.2", "0.5 100 0.25 2 16");
    writeFile("phase_steps.3", "0.5 100");
    const auto phases = readDepoPhaseStepFiles();
    CHECK(phases.prefillSeconds == 2.0 && phases.promptTokens == 8292.0 && phases.decodeSeconds == 0.5 && phases.decodeSteps == 32.0 && phases.decodeRequests == 256.0);

    clearDepoKernelCounterFiles();
    CHECK(readDepoPhaseStepFiles().seconds() == 0.0);
    CHECK(readDepoDecodeStepFiles().empty());
    CHECK(!readDepoPromptStateFiles().has_value());
    CHECK(sumDepoTokenCountFiles() == 0ULL);
    CHECK(sumDepoKernelCountFiles() == 0ULL);
    CHECK(sumDepoPerGpuKernelCountFiles("0000-65-00") == 0ULL);

    fs::current_path(fs::temp_directory_path());
    fs::remove_all(dir);
    return TEST_RESULT();
}
