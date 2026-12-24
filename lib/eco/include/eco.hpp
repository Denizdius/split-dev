/*
   Copyright 2022-2024, Adam Krzywaniak.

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

#include <chrono>
#include <memory>
#include <set>
#include <optional>
#include <vector>
#include <functional>
#include <atomic>
#include <thread>
// Workaround: below two has to be included in such order to ensure no warnings
//             about macro redefinitions. Some of the macros in Rapl.hpp are already
//             defined in types.h included by cpucounters.h but not all of them.
#include "device_state.hpp"
//----------------------------------------------------------------------------------
#include "algorithms/linear_search.hpp"
#include "algorithms/golden_section_search.hpp"
#include "algorithms/polynomial_search.hpp"
#include "data_structures/power_and_perf_result.hpp"
#include "eco_constants.hpp"
#include "optimization_criterion.hpp"
#include "data_structures/final_power_and_perf_result.hpp"
#include "params_config.hpp"
#include "data_structures/data_filter.hpp"
#include "logging/both_stream.hpp"
#include "logging/log.hpp"
#include "trigger.hpp"


template <class F>
inline auto measureDuration(F&& fun)
{
    const auto start = std::chrono::high_resolution_clock::now();
    fun();
    return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
}

static inline
void validateExecStatus(int status) {
    if (status) {
        std::cerr << "execv failed with error " << errno
                  << " " << strerror(errno) << std::endl;
    }
}

using Algorithm = std::function<unsigned long(
  std::shared_ptr<Device>,
  DeviceStateAccumulator&,
  Trigger&,
  const OptimizationCriterion&,
  const PowAndPerfResult&,
  int&,
  int,
  int,
  int,
  Logger&)>;

class Eco
{
  public:
    FinalPowerAndPerfResult runAppWithSampling(char* const*, int = 1);
    FinalPowerAndPerfResult runAppWithSearch(
      char* const*,
      TargetMetric,
      SearchType,
      int = 1,
      double = 0.03);
    void plotPowerLog(std::optional<FinalPowerAndPerfResult>, std::string = "", bool=false);
    std::string getDeviceName() const { return device_->getName(); }

    void staticEnergyProfiler(char* const* argv, int argc);

    Eco() = delete;
    Eco(std::shared_ptr<Device>);
    virtual ~Eco();
    std::string getResultFileName() const { return logger_.getResultFileName(); }
    void logToResultFile(std::stringstream& ss) { logger_.logToResultFile(ss); }

    double getK() { return cfg_.k_; } // temporary getter until Eco is reorganised
    void setCustomK(double k) { cfg_.k_ = k; } // temporary setter until Eco is reorganised
    int getNumIterations() { return cfg_.numIterations_; }
    void enablePersistentKernelTrigger() { cfg_.persistentKernelTrigger_ = true; }
    void enableDecisionLog() { logDecisions_ = true; }
    void enableKeepCap() { keepCap_ = true; }
    void enablePairCheck() { pairCheck_ = true; }
    // Clock-cap mode: search SM clock caps (MHz) instead of power caps. False if the device can't.
    bool enableClockCap() { return device_->enableClockCapMode(); }
    bool clockCapRequestedInConfig() const { return cfg_.clockCap_ != 0; }
    // Decode-only windows: test windows skip 0-token slices like the reference window does.
    // False unless the work counter is generated tokens (--perf-counter tokens).
    bool enableDecodeOnlyWindows();
    // Score windows on load-corrected step time. False unless decode-only windows are on.
    bool enableLoadCorrectedSpeed();
    // --load-corrected / --no-load-corrected: overrides loadCorrectedSpeed from config.yaml.
    void setLoadCorrection(bool on) { cfg_.loadCorrectedSpeed_ = on ? 1 : 0; }
    bool loadCorrectionRequested() const { return cfg_.loadCorrectedSpeed_ > 0; }
    // Follows decode-only windows with clock caps unless it was set explicitly.
    bool loadCorrectionWanted() const
    {
        return cfg_.loadCorrectionOn(device_->decodeWindowOptions().enabled, isClockCapMode());
    }
    bool decodeOnlyRequestedInConfig() const { return cfg_.decodeOnlyWindows_ != 0; }
    bool isClockCapMode() const { return device_->isClockCapMode(); }
    // Call first thing in main(), before any thread is created: blocks SIGINT/SIGTERM
    // in the calling thread (inherited by later threads) so only the watcher sees them.
    static void blockTerminationSignals();
    // Starts a watcher thread that, on SIGINT/SIGTERM, forwards the signal to the
    // monitored app, restores the default power limits and _exit()s with 128+signo.
    void installSignalHandling();
    const std::vector<double>& lastPerGpuCapsWatts() const { return lastPerGpuCapsW_; }

  protected:
  private:
    ParamsConfig cfg_; // stores defaults values of params or reads it from config.yaml
    bool logDecisions_ {false};
    bool keepCap_ {false};
    bool pairCheck_ {false};
    bool collectClockSamples_ {false}; // checkPowerAndPerformance records the SM clock while set
    std::vector<unsigned> clockSamples_;
    std::thread signalThread_;
    std::atomic<bool> signalThreadStop_ {false};
    std::vector<double> lastPerGpuCapsW_;
    Trigger trigger_;
    std::shared_ptr<Device> device_;
    CrossDomainQuantity idleAvPow_;

    DeviceStateAccumulator devStateGlobal_;
    std::vector<FinalPowerAndPerfResult> fullAppRunResultsContainer_;
    Logger logger_;

    WatchdogStatus defaultWatchdog;
    void modifyWatchdog(WatchdogStatus);
    WatchdogStatus readWatchdog();
    std::vector<int> prepareListOfPowerCapsInMicroWatts(/*Domain = PowerCapDomain::PKG*/);
    void singleAppRunAndPowerSample(char* const*);
    FinalPowerAndPerfResult multipleAppRunAndPowerSample(char* const*, int, std::optional<std::reference_wrapper<std::stringstream>> = std::nullopt);
    PowAndPerfResult checkPowerAndPerformance(int usPeriod, double powerSettleSeconds = 0.0);
    PowAndPerfResult measureReferenceWindow(int usPeriod, pid_t childPid, int& procStatus);
    void reportResult(double = 0.0, double = 0.0);
    void waitForTuningTrigger(int&, int);
    void execPhase(long long, int&, int, PowAndPerfResult&,
        const std::optional<std::vector<unsigned long>>& perGpuCapsMicroW = std::nullopt);
    int mainAppProcess(char* const*, int&);
    int& adjustHighPowLimit(PowAndPerfResult, int&);

};
