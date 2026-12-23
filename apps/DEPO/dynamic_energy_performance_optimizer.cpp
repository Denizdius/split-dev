/*
   Copyright 2022, Adam Krzywaniak.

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

#include "eco.hpp"
#include "child_status.hpp"
#ifdef WITH_CUDA
#include "devices/cuda_device.hpp"
#include "devices/multi_cuda_device.hpp"
#endif
#include "devices/intel_device.hpp"
#include "devices/kernel_counter.hpp"

#include "data_structures/results_container.hpp"
#include <boost/program_options.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <optional>
#include <vector>
#include <sstream>
#include <algorithm>
#include <cstdio>

namespace po = boost::program_options;

inline std::pair<TargetMetric, SearchType>
parseArgs(po::variables_map& map)
{
    auto search = SearchType::LINEAR_SEARCH;
    auto metric = TargetMetric::MIN_E;

    const bool perfLimit = map.count("max-perf-loss") > 0;
    if (perfLimit && (map.count("edp") || map.count("eds")))
    {
        throw std::invalid_argument("--max-perf-loss works with the energy metric only; "
                                    "remove it or remove --edp/--eds");
    }
    if (map.count("no-tuning"))
    {
        std::cout << "Running application with power and energy consumption monitoring only.\n";
    }
    else
    {
        if (map.count("poly"))
        {
            map.erase("poly");
            std::cout << "Using Polynomial Fit Search algorithm as selected.\n";
            search = SearchType::POLYNOMIAL_SEARCH;
        }
        else if (map.count("gss"))
        {
            map.erase("gss");
            std::cout << "Using Golden Section Search algorithm as selected.\n";
            search = SearchType::GOLDEN_SECTION_SEARCH;
        }
        else if (map.count("ls"))
        {
            map.erase("ls");
            std::cout << "Using Linear Search algorithm as selected.\n";
            search = SearchType::LINEAR_SEARCH;
        }
        else
        {
            std::cout << "Using Linear Search algorithm by default.\n";
        }
        if (perfLimit)
        {
            map.erase("en");
            std::cout << "Using ENERGY metric with a performance-loss limit of "
                      << map["max-perf-loss"].as<double>() << "%.\n";
            metric = TargetMetric::MIN_E_WITH_PERF_LIMIT;
        }
        else if (map.count("en"))
        {
            map.erase("en");
            std::cout << "Using ENERGY metric as selected.\n";
            metric = TargetMetric::MIN_E;
        }
        else if (map.count("edp"))
        {
            map.erase("edp");
            std::cout << "Using ENERGY DELAY PRODUCT metric as selected.\n";
            metric = TargetMetric::MIN_E_X_T;
        }
        else if (map.count("eds"))
        {
            map.erase("eds");
            std::cout << "Using ENERGY DELAY SUM metric as selected.\n";
            metric = TargetMetric::MIN_M_PLUS;
        }
        else
        {
            std::cout << "Using ENERGY metric by default.\n";
        }
    }
    return std::make_pair(metric, search);
}

static std::vector<int> parseGpuIdList(const std::string& s)
{
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        if (item.empty() || item.size() > 4 || item.find_first_not_of("0123456789") != std::string::npos)
        {
            ids.clear();
            break;
        }
        ids.push_back(std::stoi(item));
    }
    if (ids.empty())
    {
        throw std::invalid_argument("--gpu needs one GPU ID or a comma-separated list such as 0,1 (got '" + s + "')");
    }
    return ids;
}

std::optional<std::vector<int>> checkIfDeviceTypeIsGPU(po::variables_map& map)
{
    std::optional<std::vector<int>> gpuIDs = std::nullopt;
    if (map.count("gpu"))
    {
        auto val = map["gpu"].as<std::string>();
        gpuIDs = parseGpuIdList(val);
        map.erase("gpu");
        std::cout << "Using GPU(s) with ID(s)=";
        for (size_t i = 0; i < gpuIDs->size(); ++i)
        {
            std::cout << gpuIDs->at(i) << (i + 1 < gpuIDs->size() ? "," : "");
        }
        std::cout << " backend for NVIDIA optimization.\n";
    }
    return gpuIDs;
}

// DEPO's own options come first; the first argument that is not one of them
// starts the application command. Options are parsed only up to that point, so
// the app keeps its own dash options (bash -c, python -m, vllm serve --model).
int findAppStart(int argc, char* argv[])
{
    int idx = 1;
    while (idx < argc)
    {
        const std::string arg(argv[idx]);
        if (arg.rfind("--", 0) != 0)
        {
            break;
        }
        if (arg == "--")
        {
            return idx + 1 <= argc ? idx + 1 : argc;
        }
        // options that take a separate value
        idx += (arg == "--gpu" || arg == "--max-perf-loss" || arg == "--perf-counter") ? 2 : 1;
    }
    return idx < argc ? idx : argc;
}

// Leave argv[0] followed by the application command only.
void dropDepoOptions(int& argc, char* argv[], int appStart)
{
    int out = 1;
    for (int i = appStart; i < argc; ++i)
    {
        argv[out++] = argv[i];
    }
    for (int i = out; i < argc; ++i)
    {
        argv[i] = nullptr;
    }
    argc = out;
}


static inline std::string readPathInfo()
{
    std::fstream tmpfile;
    tmpfile.open("/tmp/depo_gpu_path", std::ios::in);
    if (tmpfile.is_open()) {
        std::string path;
        std::stringstream ss;
        while (getline(tmpfile, path))
        {
            ss << path << "\n";
        }
        tmpfile.close();
        std::string tmp = ss.str();
        tmp.erase(std::remove(tmp.begin(), tmp.end(), '\n'), tmp.cend());
        return tmp;
    }
    return "";
}


// --max-perf-loss works with the energy metric only, in config.yaml as well.
static void rejectOtherMetricInConfig()
{
    if (!std::filesystem::exists("config.yaml")) return; // reported when Eco loads it
    const auto configured = YAML::LoadFile("config.yaml")["targetMetric"];
    if (configured && configured.as<int>() != 0)
    {
        throw std::invalid_argument("--max-perf-loss works with the energy metric only, but config.yaml has targetMetric: "
                                    + configured.as<std::string>() + "; set it to 0 or remove --max-perf-loss");
    }
}

// Wrong command line: say what is wrong and stop before the application starts.
static int rejectOptions(const std::exception& e)
{
    std::cerr << "[DEPO] Wrong option: " << e.what()
              << ". The application was not started. See DEPO --help.\n";
    return 1;
}

int main (int argc, char *argv[])
{
    // Must run before any thread exists so SIGINT/SIGTERM reach only Eco's watcher thread.
    Eco::blockTerminationSignals();
    // Flush stdout line-by-line so redirected logs update immediately.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    auto search = SearchType::LINEAR_SEARCH;
    auto metric = TargetMetric::MIN_E;
    po::options_description desc("Allowed options");
    desc.add_options()
        ("help", "produce help message")
        ("gss", "use Golden Section Search algorithm")
        ("ls", "use Linear search algorithm")
        ("poly", "use Polynomial Fit Search algorithm (5 caps, quadratic fit, 1 validation)")
        ("en", "use Energy metric")
        ("edp", "use Energy Delay Product metric")
        ("eds", "use Energy SumDelay  metric")
        ("max-perf-loss", po::value<double>(),
            "minimize energy while losing at most this much performance, in percent")
        ("no-tuning", "run app only checking the power and energy consumption")
        ("persistent-kernel", "start tuning only after kernel activity stays present for about 2 seconds")
        ("log", "print one line per GPU search and at the start of each execution phase")
        ("keep-cap", "keep power caps after the execution phase and search the next period around them")
        ("clock-cap", "search SM clock caps (MHz) instead of power caps, from the sustained clock down to clockSearchMinPercent of the max clock (one NVIDIA GPU)")
    ;
#ifdef WITH_CUDA
    desc.add_options()
        ("gpu", po::value<std::string>(), "use GPU backend; accept single ID (e.g., 0) or comma-separated list (e.g., 0,1,2)")
        ("async", "multi-GPU only: same Linear/GSS as single-GPU, once per GPU (other GPUs fixed); CUPTI counts all targets; caps may differ. Not /tmp/trigger_file async tuning")
        ("pair-check", "async only: before the execution phase, keep both GPUs at the lower cap when that scores better")
        ("perf-counter", po::value<std::string>()->default_value("kernels"),
            "work counter: kernels (CUPTI kernel launches), graphs (kernels plus the kernel nodes of each CUDA Graph launch), "
            "or tokens (generated tokens from vLLM via profiling_injection/token_counter; no CUPTI injection)");
#endif
    po::variables_map optionsMap;
    const int appStart = findAppStart(argc, argv);
    try
    {
        // A misspelled option such as -gss would otherwise be taken for the application.
        if (appStart < argc && argv[appStart][0] == '-' && std::string(argv[appStart - 1]) != "--")
        {
            throw std::invalid_argument("unrecognised option '" + std::string(argv[appStart])
                                        + "'; DEPO options start with --");
        }
        for (int i = 1; i < appStart; ++i)
        {
            const std::string given(argv[i]);
            const std::string arg = given.substr(0, given.find('='));
            if (arg == "--en-perf-limit" || arg == "--en-perf-3")
            {
                throw std::invalid_argument(arg + " was removed; use --max-perf-loss <percent> alone, e.g. --max-perf-loss 3");
            }
        }
        po::store(po::parse_command_line(appStart, argv, desc), optionsMap);
        po::notify(optionsMap);
    }
    catch (const std::exception& e)
    {
        return rejectOptions(e);
    }

    // print help and exit
    if (optionsMap.count("help"))
    {
        std::cout << desc << "\n";
        return 1;
    }
    // read metric and search algorithm
    try
    {
        std::tie(metric, search) = parseArgs(optionsMap);
        if (optionsMap.count("max-perf-loss"))
        {
            rejectOtherMetricInConfig();
        }
    }
    catch (const std::exception& e)
    {
        return rejectOptions(e);
    }
    const double maxPerformanceLossPercent = optionsMap.count("max-perf-loss")
        ? optionsMap["max-perf-loss"].as<double>() : 0.0; // only used with the performance-loss limit
    if (!(maxPerformanceLossPercent >= 0.0 && maxPerformanceLossPercent < 100.0))
    {
        return rejectOptions(std::invalid_argument("--max-perf-loss must be in range [0, 100)"));
    }
    const double maxPerformanceLoss = maxPerformanceLossPercent / 100.0;
    std::optional<std::vector<int>> gpuIDs;
    bool wantAsyncMultiGpu = false;
#ifdef WITH_CUDA
    try
    {
        gpuIDs = checkIfDeviceTypeIsGPU(optionsMap);
        const std::string counterName = optionsMap["perf-counter"].as<std::string>();
        if (counterName == "kernels")
            depoPerfCounterSource() = DepoPerfCounterSource::KERNELS;
        else if (counterName == "graphs")
            depoPerfCounterSource() = DepoPerfCounterSource::GRAPHS;
        else if (counterName == "tokens")
            depoPerfCounterSource() = DepoPerfCounterSource::TOKENS;
        else
            throw std::invalid_argument("--perf-counter must be kernels, graphs or tokens (got '" + counterName + "')");
    }
    catch (const std::exception& e)
    {
        return rejectOptions(e);
    }
    wantAsyncMultiGpu = optionsMap.count("async") > 0;
    if (wantAsyncMultiGpu && gpuIDs.has_value() && gpuIDs->size() == 1)
    {
        std::cerr << "[DEPO] Warning: --async applies only with multiple GPUs (--gpu 0,1,...); ignoring --async.\n";
    }
#endif
    dropDepoOptions(argc, argv, appStart);
    if (argc < 2 && !optionsMap.count("help"))
    {
        std::cerr << "[DEPO] No application command given.\n";
        return 1;
    }

#ifdef WITH_CUDA
    int directoryLock = -1; // held until DEPO ends
    if (gpuIDs.has_value() && !lockDepoCounterDirectory(directoryLock))
    {
        std::cerr << "[DEPO] Another DEPO is running in this directory and their counter files would mix; "
                  << "start this one in its own directory. The application was not started.\n";
        return 1;
    }
#endif

    // temporary fix
    std::ofstream watchdog ("/proc/sys/kernel/nmi_watchdog", std::ios::out | std::ios::trunc);
    watchdog << "0";
    watchdog.close();

    std::shared_ptr<Device> device;
#ifdef WITH_CUDA
    if (gpuIDs.has_value())
    {
        try
        {
            if (gpuIDs->size() > 1)
            {
                device = std::make_shared<MultiCudaDevice>(*gpuIDs, wantAsyncMultiGpu);
            }
            else
            {
                device = std::make_shared<CudaDevice>(gpuIDs->front());
            }
        }
        catch (const std::exception& e)
        {
            std::cerr << "[DEPO] GPU setup failed: " << e.what() << "\n";
            return 1;
        }

        std::string path = readPathInfo();
        if (path == "")
        {
            std::cerr << "`/tmp/depo_gpu_path` is empty. You should probably run `./build.sh` in `split/profiling_injection` directory.";
            std::cerr << "\nClosing DEPO called for GPU backend.\n";
            return 1;
        }

        // The counter files belong in DEPO's working directory, also when the app changes its own.
        std::error_code ec;
        const std::string cwd = std::filesystem::current_path(ec).string();
        setenv("DEPO_COUNTER_DIR", cwd.c_str(), 1);

        if (depoPerfCounterSource() == DepoPerfCounterSource::TOKENS)
        {
            // No CUPTI injection: the app's vLLM front end writes tokens_count.<pid> into this directory.
            // token_counter/sitecustomize.py is loaded by every Python process started with this PYTHONPATH
            // and patches vLLM's OutputProcessor when (and only if) vLLM imports it.
            std::string pythonPath = path + "/token_counter";
            if (const char* old = getenv("PYTHONPATH"); old != nullptr && old[0] != '\0')
            {
                pythonPath += std::string(":") + old;
            }
            setenv("PYTHONPATH", pythonPath.c_str(), 1);
            setenv("DEPO_TOKEN_COUNTER", "1", 1);
            setenv("DEPO_TOKEN_FLUSH_MS", "50", 0);
            unsetenv("CUDA_INJECTION64_PATH");
            std::cout << "[DEPO] --perf-counter tokens: work = generated tokens from vLLM (tokens_count.<pid> in "
                      << cwd << "), no CUPTI injection. PYTHONPATH=" << getenv("PYTHONPATH") << "\n";
        }
        else
        {
            // Default only; a user-provided value wins. The injection library flushes counter files
            // at most every INJECTION_FLUSH_MS. INJECTION_KERNEL_COUNT is left unset on purpose:
            // if set, it adds a flush every N launches, which raises the write rate at high launch rates.
            int e1 = setenv("INJECTION_FLUSH_MS", "50", 0);
            setenv("INJECTION_COUNT_GRAPHS",
                   depoPerfCounterSource() == DepoPerfCounterSource::GRAPHS ? "1" : "0", 1);
            path = path + "/libinjection_2.so";

            int e2 = setenv("CUDA_INJECTION64_PATH", path.c_str(), 1);
            std::cout << "ENV1 status: " << e1 << ", INJECTION_FLUSH_MS=" << getenv("INJECTION_FLUSH_MS")
                      << "\nENV2 status: " << e2 << ", value: " << getenv("CUDA_INJECTION64_PATH") << "\n"
                      << "[DEPO] --perf-counter " << depoPerfCounterSourceName(depoPerfCounterSource())
                      << (depoPerfCounterSource() == DepoPerfCounterSource::GRAPHS
                              ? ": kernel launches plus the kernel nodes of each CUDA Graph launch\n"
                              : ": kernel launches (CUDA Graph replays not counted)\n");
        }
    }
    else
    {
        device = std::make_shared<IntelDevice>();
    }
#else
    device = std::make_shared<IntelDevice>();
#endif

    std::unique_ptr<Eco> eco = std::make_unique<Eco>(device);
    eco->installSignalHandling();
    if (optionsMap.count("clock-cap") || eco->clockCapRequestedInConfig())
    {
        if (device->getNumSubdevices() > 1)
        {
            std::cerr << "[DEPO] --clock-cap supports one GPU only for now.\n";
            return 1;
        }
        if (!eco->enableClockCap())
        {
            std::cerr << "[DEPO] --clock-cap needs an NVIDIA GPU (--gpu N) whose SM clock can be capped (root).\n";
            return 1;
        }
        std::cout << "[DEPO] --clock-cap: searching SM clock caps. In power_log.csv the P_cap[W] column holds the clock cap in MHz.\n";
    }
    if (optionsMap.count("persistent-kernel"))
    {
        eco->enablePersistentKernelTrigger();
        std::cout << "[DEPO] --persistent-kernel: tuning waits for sustained kernel activity.\n";
    }
    if (optionsMap.count("log"))
    {
        eco->enableDecisionLog();
        std::cout << "[DEPO] --log: one line per GPU search and at each execution phase.\n";
    }
    if (optionsMap.count("keep-cap"))
    {
        eco->enableKeepCap();
        std::cout << "[DEPO] --keep-cap: caps stay on between periods. Later searches stay within keepCapBandW of the kept cap.\n";
    }
    if (optionsMap.count("pair-check"))
    {
        if (!wantAsyncMultiGpu)
        {
            std::cerr << "[DEPO] Warning: --pair-check applies only with --async and more than one GPU; ignoring --pair-check.\n";
        }
        else
        {
            eco->enablePairCheck();
            std::cout << "[DEPO] --pair-check: the split caps are compared with both GPUs at the lower cap before the execution phase.\n";
        }
    }
    std::stringstream ssout;
    std::stringstream applicationCommand;
    for (int i=1; i<argc; i++) {
        applicationCommand <<  argv[i] << " ";
        std::cout <<  argv[i] << " ";
    }
    ssout << "# " << applicationCommand.str() << "\n";

    FinalPowerAndPerfResult result;
    bool printPowerLogWithDynamicMetrics = true;
    if (optionsMap.count("no-tuning"))
    {
        result = eco->runAppWithSampling(argv, argc);
        printPowerLogWithDynamicMetrics = false;
    }
    else
    {
        result = eco->runAppWithSearch(argv, metric, search, argc, maxPerformanceLoss);
    }
    if (appStartFailed())
    {
        std::cerr << "[DEPO] The application could not be started; no result is written.\n";
        return 127;
    }
    ssout << std::fixed << std::setprecision(3)
         << "# Energy[J]\ttime[s]\tPower[W]\n"
         << result.energy << "\t" << result.time_.totalTime_ << "\t" << result.pkgPower <<"\n";
    const auto perGpuCaps = eco->lastPerGpuCapsWatts();
    if (!perGpuCaps.empty())
    {
        ssout << "#";
        const char* capUnit = eco->isClockCapMode() ? "[MHz]" : "[W]";
        for (size_t i = 0; i < perGpuCaps.size(); ++i)
            ssout << " cap_gpu" << i << capUnit;
        ssout << "\n";
        for (size_t i = 0; i < perGpuCaps.size(); ++i)
        {
            if (i) ssout << "\t";
            ssout << perGpuCaps[i];
        }
        ssout << "\n";
    }

    eco->logToResultFile(ssout);
    eco->plotPowerLog(result, applicationCommand.str(), printPowerLogWithDynamicMetrics);

#ifdef WITH_CUDA
    if (gpuIDs.has_value())
    {
        unsetenv("INJECTION_KERNEL_COUNT");
        unsetenv("CUDA_INJECTION64_PATH");
        unsetenv("INJECTION_FLUSH_MS");
        unsetenv("INJECTION_COUNT_GRAPHS");
        unsetenv("DEPO_TOKEN_COUNTER");
        unsetenv("DEPO_COUNTER_DIR");
        unsetenv("DEPO_TOKEN_FLUSH_MS");
    }
#endif

    // Pass on the application's exit code (128+signal if it was killed).
    const int appExit = lastChildExitCode();
    return appExit > 0 ? appExit : 0;
}
