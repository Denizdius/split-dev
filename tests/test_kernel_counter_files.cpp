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

    // Files of other programs stay, also when they end in .tmp.
    writeFile("report.tex.tmp", "mine");
    writeFile("notes.txt", "mine");

    clearDepoKernelCounterFiles();
    CHECK(fs::exists("report.tex.tmp"));
    CHECK(fs::exists("notes.txt"));
    CHECK(!fs::exists("kernels_count.3.tmp"));
    CHECK(!fs::exists("kernels_gpu_0000-65-00.9.tmp"));
    CHECK(!fs::exists("tokens_count.2.tmp"));
    CHECK(sumDepoTokenCountFiles() == 0ULL);
    CHECK(sumDepoKernelCountFiles() == 0ULL);
    CHECK(sumDepoPerGpuKernelCountFiles("0000-65-00") == 0ULL);

    // One DEPO per directory.
    int first = -1, second = -1;
    CHECK(lockDepoCounterDirectory(first));
    CHECK(!lockDepoCounterDirectory(second));
    close(first);
    close(second);
    CHECK(lockDepoCounterDirectory(first));
    close(first);

    fs::current_path(fs::temp_directory_path());
    fs::remove_all(dir);
    return TEST_RESULT();
}
