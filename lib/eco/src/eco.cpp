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

#include <iostream>
#include <iomanip>
#include <numeric>
#include <chrono>
#include <cmath>
#include <sstream>
#include "eco.hpp"
#include "child_status.hpp"
#include "devices/abstract_device.hpp"
#include "devices/kernel_counter.hpp"
#include "reference_prefill.hpp"
#include <sys/wait.h>
#include <csignal>
#include <unistd.h>
#include <sys/stat.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include "plot_builder.hpp"
#include "logging/log.hpp"

#include <atomic>
#include <filesystem>

namespace fs = std::filesystem;
std::atomic<bool> external_trigger_flag(false);
std::atomic<bool> stop_flag(false);
const std::string trigger_file_path = "/tmp/trigger_file";

namespace {

void printMultiGpuMonitoringHeader(const std::shared_ptr<Device>& device)
{
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "#t[ms]";
    for (size_t i = 0; i < device->getNumSubdevices(); ++i)
    {
        const auto label = device->getSubdeviceLabel(i);
        // Prefer "gpu0" style labels from device; avoid double "gpu" prefixing.
        std::cout << "\tCap_" << label << "[W]"
                  << "\tP_" << label << "[W]";
    }
    std::cout << "\n";
}

void printMultiGpuMonitoringRow(const std::shared_ptr<Device>& device, double timeMs)
{
    std::cout << std::fixed << std::setprecision(0) << timeMs << "\t" << std::setprecision(2);
    for (size_t i = 0; i < device->getNumSubdevices(); ++i)
    {
        std::cout << "\t" << device->getPowerLimitInWattsForSubdevice(i)
                  << "\t" << device->getCurrentPowerInWattsForSubdevice(i);
    }
    std::cout << "\n";
}

} // namespace

void monitor_trigger_file() {
    auto last_write_time = fs::last_write_time(trigger_file_path);

    while (!stop_flag.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(1));

        if (fs::exists(trigger_file_path)) {
            auto current_write_time = fs::last_write_time(trigger_file_path);
            if (current_write_time != last_write_time) {
                last_write_time = current_write_time;
                external_trigger_flag.store(true);
            }
        }
    }
}

// Phase-aware: at least this many test windows for the uncapped reference (9.6 s with 3.2 s windows).
static constexpr int PHASE_AWARE_REFERENCE_WINDOWS = 3;

// Decode-only windows with a performance limit: longest extension of the reference window to time a prefill,
// if the app has not finished one before.
static constexpr double REFERENCE_PREFILL_WAIT_S = 10.0;
static constexpr char FLUSH_AND_RETURN[] = "\r                                                                                     \r";

Eco::Eco(std::shared_ptr<Device> d) :
    device_(d), devStateGlobal_(d), trigger_(cfg_), logger_(d->getDeviceTypeString())
{
    defaultWatchdog = readWatchdog();
    if (defaultWatchdog == WatchdogStatus::ENABLED)
    {
        modifyWatchdog(WatchdogStatus::DISABLED);
    }
    device_->reset();
    device_->setSearchSampleRepeats(cfg_.testPhaseRepeats_);
}

namespace {
// pid of the monitored app while one is running (0 otherwise); read by the signal watcher.
std::atomic<pid_t> g_monitoredChild {0};
}

void Eco::blockTerminationSignals()
{
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
}

void Eco::installSignalHandling()
{
    if (signalThread_.joinable()) return;
    blockTerminationSignals(); // also covers callers that skipped the early call
    signalThread_ = std::thread([this] {
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGINT);
        sigaddset(&set, SIGTERM);
        const timespec timeout {0, 200 * 1000 * 1000};
        while (!signalThreadStop_.load())
        {
            const int sig = sigtimedwait(&set, nullptr, &timeout);
            if (sig < 0) continue; // timeout or EINTR
            requestTermination();
            const pid_t child = g_monitoredChild.load();
            const char msg[] = "\n[DEPO] Termination signal received: stopping the app and restoring default power limits.\n";
            if (write(STDERR_FILENO, msg, sizeof(msg) - 1) < 0) { /* ignore */ }
            if (child > 0)
            {
                // The app runs in its own process group (see mainAppProcess), so this also
                // reaches its workers, e.g. vLLM's EngineCore. Fall back to the pid alone
                // if the group is not set up yet.
                if (kill(-child, sig) != 0) kill(child, sig);
                // Give it up to 10 s to exit cleanly, then kill the whole group.
                for (int i = 0; i < 100; ++i)
                {
                    int raw = 0;
                    if (waitpid(child, &raw, WNOHANG) == child) break;
                    usleep(100 * 1000);
                }
                if (kill(-child, 0) == 0)
                {
                    kill(-child, SIGKILL);
                }
                else
                {
                    kill(child, SIGKILL); // no-op if already gone
                }
            }
            // The main thread may be applying a cap right now; restore twice to cover it.
            device_->restoreDefaultLimits();
            usleep(200 * 1000);
            device_->restoreDefaultLimits();
            modifyWatchdog(defaultWatchdog);
            _exit(128 + sig);
        }
    });
}

Eco::~Eco() {
    signalThreadStop_.store(true);
    if (signalThread_.joinable()) signalThread_.join();
    device_->restoreDefaultLimits();
    modifyWatchdog(defaultWatchdog);
}

static inline int readLimitFromFile (std::string fileName) {
    std::ifstream limitFile (fileName.c_str());
    std::string line;
    int limit = -1;
    if (limitFile.is_open()){
        while ( getline (limitFile, line) ){
            limit = atoi(line.c_str());
        }
        limitFile.close();
    } else {
        std::cerr << "cannot read the limit file: " << fileName << "\n"
                  << "file not open\n";
    }
    return limit;
}

static inline void writeLimitToFile (std::string fileName, int limit) {
    std::ofstream outfile (fileName.c_str(), std::ios::out | std::ios::trunc);
    if (outfile.is_open()){
        outfile << limit;
    } else {
        std::cerr << "cannot write the limit to file " << fileName << "\n"
                  << "file not open\n";
    }
    outfile.close();
}

std::vector<int> Eco::prepareListOfPowerCapsInMicroWatts(/*Domain dom*/) { // domain is unused, probably to be removed
    std::vector<int> powerLimitsVec;

    const auto minmax = device_->getMinMaxLimitInWatts();
    unsigned lowPowLimit_uW = minmax.first * 1000000;
    unsigned highPowLimit_uW = minmax.second * 1000000;

    int step = ((highPowLimit_uW - lowPowLimit_uW)/ 100) * cfg_.percentStep_;
    for (int limit_uW = highPowLimit_uW; limit_uW >= lowPowLimit_uW; limit_uW -= step) {
        powerLimitsVec.push_back(limit_uW);
    }
    std::cout << "Vector generated, length: " << powerLimitsVec.size() << "\n";
    return powerLimitsVec;
}

using MS = std::chrono::milliseconds;


void Eco::singleAppRunAndPowerSample(char* const* argv) {
    devStateGlobal_.resetState();

    // Un-mute on every way out, so the next search phase prints to the console again.
    struct ConsoleMuteGuard {
        Logger& logger; bool active;
        ~ConsoleMuteGuard() { if (active) logger.setMuteConsole(false); }
    } muteGuard {logger_, device_->getNumSubdevices() > 1};
    if (device_->getNumSubdevices() > 1)
    {
        logger_.setMuteConsole(true); // avoid duplicate lines from BothStream (console + file)
        printMultiGpuMonitoringHeader(device_);
    }

    int fd = open("EP_stdout.txt", O_WRONLY|O_TRUNC|O_CREAT, 0644);
    if (fd < 0)
    {
        perror("open");
        std::abort();
    }
    pid_t childProcId = fork();

    if (childProcId < 0)
    {
        std::cerr << "fork failed\n";
        perror("fork");
        close(fd);
        return;
    }
    if (childProcId > 0) setpgid(childProcId, childProcId); // same as the child does; avoids a race
    g_monitoredChild.store(childProcId);

    if (childProcId == 0) {
        // Child process
        int ret = mainAppProcess(argv, fd);
        std::exit(ret);
    }
    // Parent process
    int status;
    pid_t result;
    while (true) {
        result = waitpid(childProcId, &status, WNOHANG);
        if (result == 0) {
            // child alive - monitored app is running
            usleep(cfg_.msPause_ * 1000);
            devStateGlobal_.sample();
            auto tmp = devStateGlobal_.getCurrentPowerAndPerf();
            logger_.logPowerLogLine(devStateGlobal_, tmp);
            if (device_->getNumSubdevices() > 1)
            {
                printMultiGpuMonitoringRow(device_, devStateGlobal_.getTimeSinceObjectCreation());
            }
        } else if (result == -1) {
            // waitpid error
            perror("waitpid");
            break;
        } else {
            // child finished
            recordChildExit(status);
            if (WIFEXITED(status)) {
                int exitCode = WEXITSTATUS(status);
                if (exitCode != 0)
                {
                    // child process failed for some reason so we may stop the STEP application
                    std::cout << "Terminating StEP due to unsuccesful monitored app execution (exit code: " << exitCode << ")\n";
                    g_monitoredChild.store(0);
                    device_->restoreDefaultLimits();
                    std::exit(exitCode);
                }
            } else if (WIFSIGNALED(status)) {
                int sig = WTERMSIG(status);
                std::cout << "Child was killed by signal " << sig << "\n";
            } else {
                std::cout << "Child ended unexpectedly\n";
            }
            break;
        }
    }

    g_monitoredChild.store(0);
    close(fd);
}

PowAndPerfResult Eco::checkPowerAndPerformance(int usPeriod, double powerSettleSeconds)
{
    SettledPower settledPower(powerSettleSeconds);
    usPeriod = settledPower.windowUs(usPeriod);
    auto pause = cfg_.msPause_ * 1000;
    auto sampleClock = [this] {
        if (!collectClockSamples_) return;
        if (const auto mhz = device_->getCurrentSmClockMHz()) clockSamples_.push_back(*mhz);
    };
    usleep(pause);
    devStateGlobal_.sample();
    sampleClock();
    auto resultAccumulator = devStateGlobal_.getCurrentPowerAndPerf(trigger_);
    settledPower.add(resultAccumulator);
    while (usPeriod > pause){
        usleep(pause);
        devStateGlobal_.sample();
        sampleClock();
        auto tmp = devStateGlobal_.getCurrentPowerAndPerf(trigger_);
        logger_.logPowerLogLine(devStateGlobal_, tmp);
        resultAccumulator += tmp;
        settledPower.add(tmp);
        usPeriod -= pause;
    }

    settledPower.apply(resultAccumulator);
    return resultAccumulator;
}

PowAndPerfResult Eco::measureReferenceWindow(int usPeriod, pid_t childPid, int& procStatus)
{
    if (depoPerfCounterSource() != DepoPerfCounterSource::TOKENS)
    {
        // Uncapped before the first search, but later searches come from a capped phase.
        return checkPowerAndPerformance(usPeriod, device_->powerSettleSeconds());
    }

    const auto sampleClock = [this] {
        if (!collectClockSamples_) return;
        if (const auto mhz = device_->getCurrentSmClockMHz()) clockSamples_.push_back(*mhz);
    };
    if (device_->phaseModel())
    {
        referencePeakWatts_ = 0.0;
        const auto onSlice = [&](const PowAndPerfResult& slice) {
            sampleClock();
            referencePeakWatts_ = std::max(referencePeakWatts_, slice.averageCorePowerInWatts_);
        };
        const auto reference = PhaseWindow::measure(
            usPeriod, cfg_.msPause_, devStateGlobal_, trigger_, logger_, procStatus, childPid, onSlice);
        std::cout << "[DEPO] Phase-aware reference window: " << PhaseWindow::summary(reference) << ".\n";
        return reference;
    }

    auto options = device_->decodeWindowOptions();
    options.prefillWaitSec = options.referencePrefillWaitSec;
    TokenWindow window(devStateGlobal_, trigger_, logger_, cfg_.msPause_);
    const auto result = window.measure(usPeriod, options, 0.0, procStatus, childPid, sampleClock);

    if (options.enabled)
    {
        std::ostringstream oss;
        oss << "[DEPO] Decode-only reference window: " << window.summary(result);
        if (result.promptTokensPerToken_ > 0.0)
        {
            oss << std::fixed << std::setprecision(1) << "; " << result.promptTokensPerToken_
                << " prompt tokens per generated token";
        }
        std::cout << oss.str() << ".\n";
    }
    else if (window.skippedSeconds() > 0.0)
    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1)
            << "[DEPO] Reference window skipped " << window.skippedSeconds()
            << " s of 0-token (prefill) slices.\n";
        std::cout << oss.str();
    }

    return result;
}

bool Eco::enableDecodeOnlyWindows()
{
    if (depoPerfCounterSource() != DepoPerfCounterSource::TOKENS) return false;
    DecodeWindowOptions options;
    options.enabled = true;
    device_->setDecodeWindowOptions(options);
    setenv("DEPO_PROMPT_STATE", "1", 1); // read by the app's token counter
    return true;
}

bool Eco::enableLoadCorrectedSpeed()
{
    auto options = device_->decodeWindowOptions();
    if (!options.enabled) return false;
    options.loadModel = std::make_shared<StepLoadModel>();
    device_->setDecodeWindowOptions(options);
    setenv("DEPO_DECODE_STEPS", "1", 1);
    return true;
}

bool Eco::enablePhaseAware()
{
    if (depoPerfCounterSource() != DepoPerfCounterSource::TOKENS) return false;
    device_->setPhaseModel(std::make_shared<PhaseModel>());
    const auto curve = PhaseModel::powerCurve(); // TEST ONLY
    if (curve != "default" && curve != "quadratic" && curve != "f3")
    {
        std::cerr << "[DEPO] DEPO_POWER_CURVE must be quadratic or f3.\n";
        return false;
    }
    std::cout << "[DEPO] TEST BUILD, phase-aware power curve: " << curve << ".\n";
    setenv("DEPO_PHASE_STEPS", "1", 1); // read by the app's token counter
    return true;
}

// TODO: try to exclude printing from ECO
static inline
void printLine() {
    std::cout << "-----------------------------------------------"
              << "---------------------------------------------\n"; 
}

static inline
void printHeader() {
    printLine();
    std::cout << "Cap\tE\tP\tfilterP\tips\tmin(E)\tmin(Et)\tEDS\n";
    printLine();
}

static inline
void logCurrentRangeGSS(int a, int leftCandidate, int rightCandidate, int b) {
    std::cout << "--------------------------------\n"
              << "Current GSS range: |"
              << a/1000000 << " "
              << leftCandidate/1000000 << " "
              << rightCandidate/1000000 << " "
              << b/1000000 << "|\n"
              << "--------------------------------\n";
}

void Eco::reportResult(double waitTime, double testTime) {
    auto&& totalE = devStateGlobal_.getEnergySinceReset();
    auto&& totalTime = devStateGlobal_.getTimeSinceReset<std::chrono::milliseconds>() / 1000.0;
    std::cout << "Total E: " << totalE;
    // ----------------------------------------------------------------------------------------
    // Below code is temporary disabled as it uses method specific to some
    // class of systems with two Intel CPUs treated as a single device.
    // Ultimately the Device shall represent single CPU and the energy readings
    // shall be combined in DeviceStateAccumulator. If a system consist of
    // multiple CPUs used by the same application it shall be reflected as multiple
    // Device object instances within DeviceStateAccumulator.
    //
    //  || || || || || || || || || || || || || || || || ||
    //  \/ \/ \/ \/ \/ \/ \/ \/ \/ \/ \/ \/ \/ \/ \/ \/ \/
    //
    // auto&& energyVec = devStateGlobal_.getTotalEnergyVec(Domain::PKG);
    // int pkgID = 0;
    // for (auto&& pkgE : energyVec) {
    //     pkgID++;
    //     std::cout << "\nPKG" << pkgID << ": " << pkgE << ", (" << (pkgE/totalE)*100 << "%)";
    // }
    // ----------------------------------------------------------------------------------------
    std::cout << "\nTotal P: " << totalE / totalTime <<
                 "\nTotal t: " << totalTime << "s\n";
    if (waitTime != 0.0 || testTime != 0.0) {
        std::cout << "Wait time: " << waitTime << "s, (" << (waitTime/totalTime)*100 << "%)\n"
                  << "Test time: " << testTime << "s, (" << (testTime/totalTime)*100 << "%)\n";
    }
}

void Eco::waitForTuningTrigger(int& status, int childPID) {
    updateChildStatus(childPID, status);
    // Fallback baseline for immediate modes: if perf counter never increments (e.g., injection disabled),
    // allow tuning to start once filtered power rises noticeably over its initial baseline.
    double baselineFilteredPowerW = -1.0;
    const double powerRiseEpsilonW = cfg_.tuningStartPowerRiseW_; // minimal rise above baseline to consider activity
    const auto waitStartedAt = std::chrono::steady_clock::now();
    // About 2 seconds of back-to-back samples that each saw new kernels.
    const int persistentSamplesNeeded = std::max(
        3, (2000 + std::max(cfg_.msPause_, 1) - 1) / std::max(cfg_.msPause_, 1));
    // With the external start trigger, poll in short windows so tuning starts
    // within about a second of the signal instead of up to one test phase later.
    double triggerSeenAt = -1.0; // seconds since the wait started; -1 = no trigger yet
    const int waitWindowUs = cfg_.tuningStartOnTrigger_
        ? std::min(cfg_.usTestPhasePeriod_, 500 * 1000) : cfg_.usTestPhasePeriod_;
    while (status)
    {
        auto papResult = checkPowerAndPerformance(waitWindowUs);
        (void)papResult;
        updateChildStatus(childPID, status);
        if (!status)
        {
            break;
        }
        const double elapsedSec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - waitStartedAt).count();
        if (cfg_.tuningStartDelaySec_ > 0 && elapsedSec < cfg_.tuningStartDelaySec_)
        {
            continue;
        }
        // Start on an external signal, e.g. the workload touching /tmp/trigger_file
        // when vLLM starts generating. Overrides the other start rules.
        if (cfg_.tuningStartOnTrigger_)
        {
            if (triggerSeenAt < 0.0 && external_trigger_flag.exchange(false))
            {
                triggerSeenAt = elapsedSec;
            }
            if (triggerSeenAt >= 0.0 && elapsedSec - triggerSeenAt >= cfg_.tuningStartAfterTriggerSec_)
            {
                std::cout << "[DEPO] Starting tuning after " << elapsedSec << " s ("
                          << (elapsedSec - triggerSeenAt) << " s after the external trigger).\n";
                break;
            }
            if (cfg_.tuningStartTriggerMaxWaitSec_ > 0 && elapsedSec >= cfg_.tuningStartTriggerMaxWaitSec_)
            {
                std::cerr << "[DEPO] Warning: no external trigger within "
                          << cfg_.tuningStartTriggerMaxWaitSec_
                          << " s (tuningStartTriggerMaxWaitSec); starting tuning anyway.\n";
                break;
            }
            continue;
        }
        const bool persistentMode = cfg_.persistentKernelTrigger_ && !cfg_.doWaitPhase_;
        if (persistentMode && cfg_.persistentKernelMaxWaitSec_ > 0
            && elapsedSec >= cfg_.persistentKernelMaxWaitSec_)
        {
            std::cerr << "[DEPO] Warning: --persistent-kernel saw no sustained kernel activity within "
                      << cfg_.persistentKernelMaxWaitSec_
                      << " s (persistentKernelMaxWaitSec); starting tuning anyway.\n";
            break;
        }
        // The wait phase keeps its own steady-power rule. Persistent kernels
        // replace the immediate-mode trigger, which otherwise fires while the model is loading.
        if (cfg_.persistentKernelTrigger_ && !cfg_.doWaitPhase_)
        {
            if (trigger_.consecutiveActiveSamples() >= persistentSamplesNeeded)
            {
                std::cout << "[DEPO] Starting tuning after " << elapsedSec
                          << " s. Persistent kernel samples: "
                          << trigger_.consecutiveActiveSamples() << ".\n";
                break;
            }
            continue;
        }
        if (trigger_.isDeviceReadyForTuning())
        {
            std::cout << "[DEPO] Starting tuning after " << elapsedSec << " s.\n";
            break;
        }
        // Immediate-mode fallback: if doWaitPhase is off and we detect a significant rise in filtered power
        // compared to the first observed value, proceed to tuning even without perf-counter activity.
        if (!cfg_.doWaitPhase_)
        {
            // Trigger GPU power (GPU0 on multi-GPU), not the sum over GPUs: a summed
            // reading moves by more than the threshold from noise alone.
            const double currentFilteredPowerW = device_->getTriggerPowerInWatts();
            if (baselineFilteredPowerW < 0.0)
            {
                baselineFilteredPowerW = currentFilteredPowerW;
            }
            else if (currentFilteredPowerW > (baselineFilteredPowerW + powerRiseEpsilonW))
            {
                std::cout << "[DEPO] Starting tuning after " << elapsedSec
                          << " s on a power rise.\n";
                break;
            }
        }
    }
    // std::cout << "\n";
    printLine();
}

void Eco::execPhase(
    long long powerCap_uW,
    int& status,
    int childPID,
    PowAndPerfResult& refResult,
    const std::optional<std::vector<unsigned long>>& perGpuCapsMicroW)
{
    if (isTerminationRequested())
    {
        status = 0;
        return;
    }
    int repetitionPeriodInUs = cfg_.repeatTuningPeriodInSec_ * 1e6 + cfg_.usTestPhasePeriod_;
    if (perGpuCapsMicroW.has_value()
        && perGpuCapsMicroW->size() == device_->getNumSubdevices()
        && device_->usesIndependentSubdevicePowerCaps())
    {
        device_->setPowerLimitsPerGpuMicroWatts(*perGpuCapsMicroW);
    }
    else
    {
        device_->setPowerLimitInMicroWatts(static_cast<unsigned long>(powerCap_uW));
    }
    printLine();
    // Console: print per-subdevice current powers when applicable
    // Un-mute on every way out, so the next search phase prints to the console again.
    struct ConsoleMuteGuard {
        Logger& logger; bool active;
        ~ConsoleMuteGuard() { if (active) logger.setMuteConsole(false); }
    } muteGuard {logger_, device_->getNumSubdevices() > 1};
    if (device_->getNumSubdevices() > 1)
    {
        logger_.setMuteConsole(true); // avoid duplicate lines from BothStream (console + file)
        printMultiGpuMonitoringHeader(device_);
    }
    while (status && repetitionPeriodInUs > 0)
    {
        auto papResult = checkPowerAndPerformance(cfg_.usTestPhasePeriod_);
        repetitionPeriodInUs = trigger_.isTuningPeriodic() ? repetitionPeriodInUs - cfg_.usTestPhasePeriod_ : repetitionPeriodInUs;

        logger_.logPowerLogLine(devStateGlobal_, papResult, refResult);
        if (device_->getNumSubdevices() > 1)
        {
            printMultiGpuMonitoringRow(device_, devStateGlobal_.getTimeSinceObjectCreation());
        }
        updateChildStatus(childPID, status);
        if (external_trigger_flag.load())
        {
            std::cout << "[INFO] External trigger received during execution phase. Re-tuning parameters...\n";
            external_trigger_flag.store(false);
            break;
        }
    }
    std::cout << "\n";
    printLine();
}

int& Eco::adjustHighPowLimit(PowAndPerfResult firstResult, int& currHighLimit_uW)
{
    // // check if default power cap is higher than max power cap (TDP)
    // if (currHighLimit_uW < dynamic_cast<IntelDevice*>(device_.get())->getDefaultCaps().defaultConstrPKG_->longPower)
    // {
    //     currHighLimit_uW = dynamic_cast<IntelDevice*>(device_.get())->getDefaultCaps().defaultConstrPKG_->longPower;
    // // if (currHighLimit_uW < defaultPowerLimitInWatts_) {
    // //     currHighLimit_uW = defaultPowerLimitInWatts_;
    // }
    // reduce starting high power limit according to first result's average power
    if ((firstResult.averageCorePowerInWatts_ * 1000000) < (currHighLimit_uW/2)) {
        currHighLimit_uW = (firstResult.averageCorePowerInWatts_ * 1000000) * 2.0;
    }
    return currHighLimit_uW;
}

int Eco::mainAppProcess(char* const* argv, int& stdoutFileDescriptor)
{
    if (dup2(stdoutFileDescriptor, 1) < 0) {
        perror("dup2");
        abort();
    }
    close(stdoutFileDescriptor);

    // Own process group, so a termination signal can be sent to the app and all
    // the processes it spawns (vLLM workers) at once.
    setpgid(0, 0);

    // the monitored app must not inherit the blocked termination signals
    sigset_t unblock;
    sigemptyset(&unblock);
    sigaddset(&unblock, SIGINT);
    sigaddset(&unblock, SIGTERM);
    pthread_sigmask(SIG_UNBLOCK, &unblock, nullptr);

    int execStatus = execvp(argv[1], argv+1);
    validateExecStatus(execStatus);
    return execStatus;
}

FinalPowerAndPerfResult Eco::runAppWithSearch(
    char* const* argv,
    TargetMetric targerMetric,
    SearchType searchType,
    int argc,
    double maxPerformanceLoss)
{
    // this is redirecting the original output of the tuned application to txt file
    int fd = open("redirected.txt", O_WRONLY|O_TRUNC|O_CREAT, 0644);
    if (fd < 0) { perror("open"); abort(); }
    // ----------------------------------------------------------------------------
    if (!fs::exists(trigger_file_path))
    {
        std::ofstream trigger_file(trigger_file_path);
        trigger_file.close();
    }
    try
    {
        fs::permissions(trigger_file_path,  fs::perms::owner_read | fs::perms::owner_write |
                                            fs::perms::group_read | fs::perms::group_write |
                                            fs::perms::others_read | fs::perms::others_write);
    }
    catch (const fs::filesystem_error& e)
    {
        std::cerr << "Failed to change file permissions: " << e.what() << "\n";
    }
    std::thread monitor_thread(monitor_trigger_file);
    // ----------------------------------------------------------------------------
    devStateGlobal_.resetState();

    double waitTime = 0.0, testTime = 0.0;
    long long bestResultCapInMicroWatts = -1;
    pid_t childProcId = fork();
    if (childProcId > 0) setpgid(childProcId, childProcId); // same as the child does; avoids a race
    g_monitoredChild.store(childProcId > 0 ? childProcId : 0);
    if (childProcId >= 0) //fork successful
    {
        if (childProcId == 0) // child process
        {
            mainAppProcess(argv, fd);
        }
        else  // parent process
        {
            int status = 1;
            printHeader();
            waitTime = measureDuration([&, this] {
                waitForTuningTrigger(status, childProcId);
            });
            //----------------------------------------------------------------------------
            Algorithm algorithm;
            if (searchType == SearchType::LINEAR_SEARCH)
            {
                algorithm = LinearSearchAlgorithm();
            }
            else if (searchType == SearchType::POLYNOMIAL_SEARCH)
            {
                algorithm = PolynomialSearchAlgorithm();
            }
            else
            {
                algorithm = GoldenSectionSearchAlgorithm();
            }
            //----------------------------------------------------------------------------
            OptimizationCriterion criterion(targerMetric, maxPerformanceLoss, cfg_.k_);
            const auto loadModel = device_->decodeWindowOptions().loadModel;
            criterion.setLoadModel(loadModel);
            criterion.setPhaseModel(device_->phaseModel());
            const auto referencePrefill = std::make_shared<ReferencePrefill>();
            if (device_->decodeWindowOptions().enabled && criterion.hasPerformanceLimit())
            {
                criterion.setPrefill(referencePrefill);
                // The limit covers prefill too, which needs a prefill speed in the reference.
                auto options = device_->decodeWindowOptions();
                // Test windows need their own only with power caps; with clock caps it follows the clock.
                options.prefillWaitSec = device_->isClockCapMode() ? 0.0 : cfg_.decodeOnlyPrefillWaitSec_;
                // The token rate that this check uses is what the load correction does not trust.
                options.prefill = referencePrefill;
                options.minRelativeDecodeSpeed = loadModel ? 0.0 : 1.0 - maxPerformanceLoss;
                device_->setDecodeWindowOptions(options);
                if (!device_->isClockCapMode() && options.prefillWaitSec <= 0.0)
                {
                    std::cout << "[DEPO] Note: with power caps, set decodeOnlyPrefillWaitSec (e.g. 10) for a strict limit; "
                              << "windows without a complete prefill assume it slowed only as much as decode.\n";
                }
            }
            // Phase-aware: everything is compared with the reference, so it has to see both phases.
            const int referenceWindows = device_->phaseModel()
                ? std::max(cfg_.referenceRunMultiplier_, PHASE_AWARE_REFERENCE_WINDOWS) : cfg_.referenceRunMultiplier_;
            // Reference window with the prefill speed pooled over the uncapped time so far.
            auto measureReference = [&](bool uncapped) {
                auto options = device_->decodeWindowOptions();
                if (!options.enabled || !criterion.hasPerformanceLimit())
                {
                    return measureReferenceWindow(referenceWindows * cfg_.usTestPhasePeriod_, childProcId, status);
                }
                options.referencePrefillWaitSec =
                    referencePrefill->isTimed(device_->getPromptState()) ? 0.0 : REFERENCE_PREFILL_WAIT_S;
                device_->setDecodeWindowOptions(options);
                auto reference = measureReferenceWindow(referenceWindows * cfg_.usTestPhasePeriod_, childProcId, status);
                referencePrefill->apply(reference, device_->getPromptState(), uncapped);
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(0) << "[DEPO] Reference prefill speed: "
                    << reference.getPromptTokensPerSecond() << " prompt tok/s over " << std::setprecision(2)
                    << reference.prefillSeconds_ << " s of prefill.\n";
                std::cout << oss.str();
                return reference;
            };
            PowAndPerfResult referenceRun;
            std::vector<unsigned long> keptCapsMicro;
            auto depoLog = [&](const std::string& msg) {
                if (!logDecisions_) return;
                const double tSec = devStateGlobal_.getTimeSinceObjectCreation() / 1000.0;
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(1) << "[DEPO] t=" << tSec << "s " << msg << "\n";
                std::cout << oss.str() << std::flush;
            };
            // Optional fixed search range from config (searchMinPowerW / searchMaxPowerW),
            // clipped to the device's own range. Used as the base for every search.
            std::optional<std::pair<unsigned, unsigned>> baseBounds;
            const bool clockMode = device_->isClockCapMode();
            const char* unit = clockMode ? " MHz" : " W";
            // Clock-cap mode: the floor is a share of the max SM clock; the top is the
            // sustained clock, measured in each uncapped reference window unless fixed in config.
            unsigned clockFloorMHz = 0;
            if (clockMode)
            {
                device_->setSearchBoundsInWatts(std::nullopt);
                const auto hw = device_->getMinMaxLimitInWatts();
                const unsigned maxClk = device_->getMaxSmClockMHz().value_or(hw.second);
                clockFloorMHz = static_cast<unsigned>(std::ceil(maxClk * cfg_.clockSearchMinPercent_ / 100.0));
                clockFloorMHz = std::max(clockFloorMHz, hw.first);
                device_->setSearchStopPercent(cfg_.clockSearchStopPercent_);
                device_->setSearchStopRange(cfg_.clockSearchStopMHz_);
                if (cfg_.clockSearchMaxMHz_ > 0)
                {
                    const unsigned hi = std::min(static_cast<unsigned>(cfg_.clockSearchMaxMHz_), hw.second);
                    if (hi > clockFloorMHz) baseBounds = std::make_pair(clockFloorMHz, hi);
                }
                else
                {
                    baseBounds = std::make_pair(clockFloorMHz, hw.second); // until the first reference window
                }
                std::cout << "[DEPO] Clock-cap mode: max SM clock " << maxClk << " MHz, floor "
                          << clockFloorMHz << " MHz (" << cfg_.clockSearchMinPercent_ << "%), top "
                          << (cfg_.clockSearchMaxMHz_ > 0 ? std::to_string(cfg_.clockSearchMaxMHz_) + " MHz"
                                                         : std::string("= sustained clock, measured in the reference window"))
                          << ".\n";
            }
            else if (cfg_.searchMinPowerW_ > 0 || cfg_.searchMaxPowerW_ > 0)
            {
                device_->setSearchBoundsInWatts(std::nullopt);
                const auto hwRange = device_->getMinMaxLimitInWatts();
                unsigned lo = cfg_.searchMinPowerW_ > 0 ? static_cast<unsigned>(cfg_.searchMinPowerW_) : hwRange.first;
                unsigned hi = cfg_.searchMaxPowerW_ > 0 ? static_cast<unsigned>(cfg_.searchMaxPowerW_) : hwRange.second;
                lo = std::max(lo, hwRange.first);
                hi = std::min(hi, hwRange.second);
                if (hi > lo)
                {
                    baseBounds = std::make_pair(lo, hi);
                    std::cout << "[DEPO] Search range " << lo << "-" << hi << " W.\n";
                }
                else
                {
                    std::cerr << "[DEPO] Warning: searchMinPowerW/searchMaxPowerW leave no valid range on this device ("
                              << hwRange.first << "-" << hwRange.second << " W); using the full range.\n";
                }
            }
            auto resetBounds = [&]() { device_->setSearchBoundsInWatts(baseBounds); };
            resetBounds();
            auto narrowToKept = [&](double centerW) {
                resetBounds();
                const auto hw = device_->getMinMaxLimitInWatts();
                const int bandCfg = clockMode ? cfg_.keepCapBandMHz_ : cfg_.keepCapBandW_;
                const int band = bandCfg < 1 ? 1 : bandCfg;
                int lo = static_cast<int>(std::lround(centerW)) - band;
                int hi = static_cast<int>(std::lround(centerW)) + band;
                if (lo < static_cast<int>(hw.first)) lo = static_cast<int>(hw.first);
                if (hi > static_cast<int>(hw.second)) hi = static_cast<int>(hw.second);
                if (hi <= lo) return;
                device_->setSearchBoundsInWatts(std::make_pair(
                    static_cast<unsigned>(lo), static_cast<unsigned>(hi)));
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(0)
                    << "keep-cap search band " << lo << "-" << hi
                    << unit << " around " << std::setprecision(1) << centerW << unit;
                depoLog(oss.str());
            };
            while (status)
            {
                std::optional<std::vector<unsigned long>> perGpuCapsForExec;
                testTime += measureDuration([&, this] {
                    // The reference window always runs uncapped. Against a reference at the cap that --keep-cap
                    // held, every search would allow the performance loss once more.
                    if (keepCap_) device_->restoreDefaultLimits();
                    const bool measureSustained = clockMode && cfg_.clockSearchMaxMHz_ <= 0;
                    clockSamples_.clear();
                    collectClockSamples_ = clockMode;
                    if (loadModel) loadModel->clear(); // learn anew in every search
                    referenceRun = measureReference(true);
                    collectClockSamples_ = false;
                    logger_.logPowerLogLine(devStateGlobal_, referenceRun);
                    unsigned sustained = 0;
                    if (!clockSamples_.empty())
                    {
                        std::vector<unsigned> sorted = clockSamples_;
                        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
                        sustained = sorted[sorted.size() / 2];
                    }
                    if (measureSustained)
                    {
                        if (sustained > 0)
                        {
                            device_->setSearchBoundsInWatts(std::nullopt);
                            const unsigned hwMax = device_->getMinMaxLimitInWatts().second;
                            const unsigned hi = std::min(sustained, hwMax);
                            if (hi > clockFloorMHz)
                            {
                                baseBounds = std::make_pair(clockFloorMHz, hi);
                            }
                            else
                            {
                                std::cerr << "[DEPO] Warning: sustained clock " << sustained
                                          << " MHz is not above the floor " << clockFloorMHz
                                          << " MHz; searching up to the max clock instead.\n";
                                baseBounds = std::make_pair(clockFloorMHz, hwMax);
                            }
                            std::cout << "[DEPO] Sustained SM clock " << sustained << " MHz (median of "
                                      << clockSamples_.size() << " samples); clock search range "
                                      << baseBounds->first << "-" << baseBounds->second << " MHz.\n";
                        }
                        else
                        {
                            std::cerr << "[DEPO] Warning: no SM clock readings in the reference window; "
                                      << "searching up to the max clock.\n";
                        }
                        resetBounds();
                    }
                    if (clockMode)
                    {
                        // Prefill ran at the sustained clock, also when clockSearchMaxMHz fixes a different top.
                        referenceRun.fullPrefillSpeedCap_ = sustained > 0 ? sustained : device_->getMaxSmClockMHz().value_or(0);
                        if (loadModel) loadModel->setFullSpeedClock(referenceRun.fullPrefillSpeedCap_);
                    }
                    if (const auto& phases = device_->phaseModel())
                    {
                        phases->start(referenceRun, clockMode ? referenceRun.fullPrefillSpeedCap_ : 0.0, device_->getPhaseSteps());
                        if (referenceRun.phaseSteps_.seconds() <= 0.0)
                        {
                            const bool noClock = !clockMode && referenceRun.clockMHz_ <= 0.0;
                            std::cerr << "[DEPO] Warning: --phase-aware "
                                      << (noClock ? "cannot read the GPU clock" : "saw no vLLM steps in the reference window")
                                      << "; this search scores plain windows.\n";
                        }
                        if (!clockMode && cfg_.searchMaxPowerW_ <= 0)
                        {
                            // Caps above what the GPU draws hardly change anything, and the search could not compare them.
                            device_->setSearchBoundsInWatts(std::nullopt);
                            const auto hw = device_->getMinMaxLimitInWatts();
                            const unsigned lo = std::max(static_cast<unsigned>(std::max(cfg_.searchMinPowerW_, 0)), hw.first);
                            const unsigned hi = std::min(static_cast<unsigned>(std::ceil(referencePeakWatts_)), hw.second);
                            if (hi > lo) baseBounds = std::make_pair(lo, hi);
                            std::cout << "[DEPO] The GPU draws up to " << hi << " W uncapped; "
                                      << (hi > lo ? "searching power caps " + std::to_string(lo) + "-" + std::to_string(hi) + " W.\n"
                                                  : "no power cap in the search range can slow it down.\n");
                            resetBounds();
                        }
                    }
                    if (device_->usesIndependentSubdevicePowerCaps())
                    {
                        Device* m = device_.get();
                        device_->setSearchBoundsInWatts(std::nullopt);
                        const auto hw = device_->getMinMaxLimitInWatts();
                        const unsigned long maxU = static_cast<unsigned long>(hw.second) * 1000000UL;
                        resetBounds();
                        const bool resume = keepCap_ && !keptCapsMicro.empty();
                        std::vector<unsigned long> caps = resume
                            ? keptCapsMicro
                            : std::vector<unsigned long>(m->getNumSubdevices(), maxU);
                        m->setPowerLimitsPerGpuMicroWatts(caps);
                        for (size_t gi = 0; gi < m->getNumSubdevices() && status; ++gi)
                        {
                            if (resume) narrowToKept(static_cast<double>(caps[gi]) / 1e6);
                            m->beginPerGpuSearchSession(gi, caps);
                            // A kept cap is no reference (see above): lift it on this GPU. The others stay capped.
                            if (resume) device_->setPowerLimitInMicroWatts(maxU);
                            // Earlier GPUs are already capped, so re-measure the reference for this GPU.
                            // Measured inside the session so its applied cap is this GPU's cap, not the
                            // average across GPUs (the algorithms return it if nothing beats it).
                            const PowAndPerfResult gpuReference =
                                measureReference(gi == 0 && !resume); // later GPUs run with earlier ones capped
                            logger_.logPowerLogLine(devStateGlobal_, gpuReference);
                            const unsigned bestMicro = algorithm(
                                device_,
                                devStateGlobal_,
                                trigger_,
                                criterion,
                                gpuReference,
                                status,
                                childProcId,
                                cfg_.msPause_,
                                cfg_.msTestPhasePeriod_,
                                logger_);
                            m->endPerGpuSearchSession();
                            resetBounds();
                            caps[gi] = bestMicro;
                            m->setPowerLimitsPerGpuMicroWatts(caps);
                            std::ostringstream chosen;
                            chosen << std::fixed << std::setprecision(1)
                                   << "search gpu" << gi << " chose " << (bestMicro / 1e6) << " W";
                            for (size_t j = 0; j < caps.size(); ++j)
                            {
                                if (j == gi) continue;
                                chosen << "; gpu" << j << " held at " << (caps[j] / 1e6) << " W";
                            }
                            depoLog(chosen.str());
                        }
                        if (pairCheck_ && status && caps.size() > 1)
                        {
                            const unsigned long lo = *std::min_element(caps.begin(), caps.end());
                            const unsigned long hi = *std::max_element(caps.begin(), caps.end());
                            if (hi > lo + 1000000UL)
                            {
                                auto scoreOf = [&](PowAndPerfResult& sample) {
                                    if (targerMetric == TargetMetric::MIN_E ||
                                        targerMetric == TargetMetric::MIN_E_WITH_PERF_LIMIT)
                                        return sample.getEnergyPerInstr();
                                    if (targerMetric == TargetMetric::MIN_E_X_T) return sample.getEnergyTimeProd();
                                    return sample.computePlusMetric(referenceRun, cfg_.k_);
                                };
                                auto pairWindow = [&] {
                                    return device_->decodeWindowOptions().enabled
                                        ? measureReferenceWindow(cfg_.usTestPhasePeriod_, childProcId, status)
                                        : checkPowerAndPerformance(cfg_.usTestPhasePeriod_);
                                };
                                auto splitSample = pairWindow();
                                logger_.logPowerLogLine(devStateGlobal_, splitSample, referenceRun);
                                const double splitScore = scoreOf(splitSample);
                                const auto splitCaps = caps;
                                std::vector<unsigned long> equal(caps.size(), lo);
                                m->setPowerLimitsPerGpuMicroWatts(equal);
                                auto equalSample = pairWindow();
                                logger_.logPowerLogLine(devStateGlobal_, equalSample, referenceRun);
                                const double equalScore = scoreOf(equalSample);
                                const bool equalBetter = criterion.isBetter(splitSample, equalSample, referenceRun);
                                if (equalBetter) caps = equal;
                                else m->setPowerLimitsPerGpuMicroWatts(splitCaps);
                                std::ostringstream decision;
                                decision << std::fixed << std::setprecision(1)
                                         << "pair check split";
                                for (unsigned long cap : splitCaps) decision << " " << (cap / 1e6);
                                decision << " W E=" << std::setprecision(0) << splitSample.energyInJoules_
                                         << " J score=" << std::setprecision(3) << splitScore
                                         << "; equal " << (lo / 1e6)
                                         << " W E=" << std::setprecision(0) << equalSample.energyInJoules_
                                         << " J score=" << std::setprecision(3) << equalScore
                                         << (equalBetter ? "; kept equal caps" : "; kept split caps");
                                std::cout << "[DEPO] " << decision.str() << "\n";
                            }
                        }
                        const unsigned long long sumCaps =
                            std::accumulate(caps.begin(), caps.end(), 0ULL);
                        bestResultCapInMicroWatts = static_cast<long long>(
                            sumCaps / std::max<size_t>(1, caps.size()));
                        perGpuCapsForExec = caps;
                    }
                    else
                    {
                        if (keepCap_ && !lastPerGpuCapsW_.empty())
                            narrowToKept(lastPerGpuCapsW_.front());
                        bestResultCapInMicroWatts = static_cast<long long>(algorithm(
                            device_,
                            devStateGlobal_,
                            trigger_,
                            criterion,
                            referenceRun,
                            status,
                            childProcId,
                            cfg_.msPause_,
                            cfg_.msTestPhasePeriod_,
                            logger_));
                        resetBounds();
                        std::ostringstream chosen;
                        chosen << std::fixed << std::setprecision(1)
                               << "search chose " << (bestResultCapInMicroWatts / 1e6) << unit
                               << (clockMode ? "" : " for every GPU");
                        depoLog(chosen.str());
                    }
                });
                if (perGpuCapsForExec)
                {
                    lastPerGpuCapsW_.clear();
                    std::ostringstream capsMsg;
                    capsMsg << std::fixed << std::setprecision(1) << "execution phase";
                    for (size_t i = 0; i < perGpuCapsForExec->size(); ++i)
                    {
                        const double watts = perGpuCapsForExec->at(i) / 1e6;
                        lastPerGpuCapsW_.push_back(watts);
                        capsMsg << " gpu" << i << "=" << watts << " W";
                    }
                    depoLog(capsMsg.str());
                    if (keepCap_) keptCapsMicro = *perGpuCapsForExec;
                }
                else if (bestResultCapInMicroWatts > 0)
                {
                    const double watts = bestResultCapInMicroWatts / 1e6;
                    lastPerGpuCapsW_.assign(device_->getNumSubdevices(), watts);
                    std::ostringstream capsMsg;
                    capsMsg << std::fixed << std::setprecision(1)
                            << "execution phase cap " << watts << unit;
                    depoLog(capsMsg.str());
                    if (keepCap_)
                        keptCapsMicro.assign(device_->getNumSubdevices(),
                            static_cast<unsigned long>(bestResultCapInMicroWatts));
                }
                execPhase(bestResultCapInMicroWatts, status, childProcId, referenceRun, perGpuCapsForExec);
                if (!keepCap_)
                {
                    keptCapsMicro.clear();
                    device_->restoreDefaultLimits();
                }
            }
        }
    }
    else
    {
        std::cerr << "fork failed" << std::endl;
        // TODO: handle errors
        // return 1;
    }
    g_monitoredChild.store(0);
    reportResult(waitTime, testTime);
    double totalTimeInSeconds = devStateGlobal_.getTimeSinceReset<std::chrono::milliseconds>() / 1000.0;
    std::cout << "[INFO] actual total time " << totalTimeInSeconds << "\n";
    stop_flag.store(true);
    monitor_thread.join();


    return FinalPowerAndPerfResult(bestResultCapInMicroWatts / 1.0e6,
                                devStateGlobal_.getEnergySinceReset(),
                                devStateGlobal_.getEnergySinceReset() / totalTimeInSeconds,
                                // devStateGlobal_.getEnergySinceReset(Domain::PP0) / totalTimeInSeconds,
                                // devStateGlobal_.getEnergySinceReset(Domain::PP1) / totalTimeInSeconds,
                                // devStateGlobal_.getEnergySinceReset(Domain::DRAM) / totalTimeInSeconds,
                                0.0,
                                0.0,
                                0.0,
                                TimeResult(totalTimeInSeconds, waitTime, testTime),
                                0.0,
                                0.0);
}


FinalPowerAndPerfResult Eco::runAppWithSampling(char* const* argv, int argc) {
    singleAppRunAndPowerSample(argv);
    reportResult();
    double totalTimeInSeconds = devStateGlobal_.getTimeSinceReset<std::chrono::milliseconds>() / 1000.0;

    return FinalPowerAndPerfResult(device_->getPowerLimitInWatts(),
                                devStateGlobal_.getEnergySinceReset(),
                                devStateGlobal_.getEnergySinceReset() / totalTimeInSeconds,
                                // devStateGlobal_.getEnergySinceReset(Domain::PP0) / totalTimeInSeconds,
                                // devStateGlobal_.getEnergySinceReset(Domain::PP1) / totalTimeInSeconds,
                                // devStateGlobal_.getEnergySinceReset(Domain::DRAM) / totalTimeInSeconds,
                                0.0,
                                0.0,
                                0.0,
                                totalTimeInSeconds,
                                devStateGlobal_.getPerfCounterSinceReset(),
                                0.0 // num of cycles is not needed, so might be removed in the future
                                );
}

FinalPowerAndPerfResult Eco::multipleAppRunAndPowerSample(char* const* argv, int numIterations, std::optional<std::reference_wrapper<std::stringstream>> stream) {
    FinalPowerAndPerfResult sum;
    for(auto i = 0; i < cfg_.numIterations_; i++) {
        const auto tmp = runAppWithSampling(argv);
        if (stream.has_value())
        {
            stream.value().get() << "# " << std::fixed << std::setprecision(3) << tmp << "\n";
        }
        sum += tmp;
    }
    std::cout << FLUSH_AND_RETURN;
    sum /= cfg_.numIterations_;
    return sum;
}

WatchdogStatus Eco::readWatchdog() {
    if (readLimitFromFile("/proc/sys/kernel/nmi_watchdog") > 0) {
        return WatchdogStatus::ENABLED;
    } else {
        return WatchdogStatus::DISABLED;
    }
}

void Eco::modifyWatchdog(WatchdogStatus status) {
    std::ofstream watchdog ("/proc/sys/kernel/nmi_watchdog", std::ios::out | std::ios::trunc);
    watchdog << (status == WatchdogStatus::ENABLED) ? "1" : "0";
    watchdog.close();
}

static bool isGnuplotInPath()
{
    const char* pathEnv = std::getenv("PATH");
    if (!pathEnv) return false;
    std::stringstream ss(pathEnv);
    std::string dir;
    while (std::getline(ss, dir, ':'))
    {
        if (dir.empty()) dir = ".";
        if (access((dir + "/gnuplot").c_str(), X_OK) == 0) return true;
    }
    return false;
}

void Eco::plotPowerLog(std::optional<FinalPowerAndPerfResult> results, std::string appCommand, bool plotDynamicMetrics)
{
    logger_.flush();
    const auto f = logger_.getPowerFileName();
    // std::string imgFileName = outPowerFileName_;
    std::cout << "Processing " << f << " file...\n";
    const bool hasGnuplot = isGnuplotInPath();
    if (!hasGnuplot)
    {
        std::cout << "[DEPO] gnuplot not found in PATH; skipping PNG plot generation.\n";
    }
    else
    {
        std::string imgFileName = f;
        PlotBuilder p(imgFileName.replace(imgFileName.end() - 3,
                                          imgFileName.end(),
                                          "png"));
        p.setPlotTitle(device_->getDeviceTypeString() + " power log: " + device_->getName() + " running " + appCommand, 16);
        std::stringstream ss;
        if(results)
        {
            ss << std::fixed << std::setprecision(3)
            << "Total E: " << results->energy << " J"
            << "    Total time: " << results->time_.totalTime_ << " s"
            << "    av. Power: " << results->pkgPower << " W";
            // << "    last powercap: " << results->powercap << " W";
        }
        Series powerCap (f, 1, 2, "P cap [W]");
        Series currPower (f, 1, 3, "P[W]");
        Series smaPower (f, 1, 4, "SMA P[W]");
        Series currENG (f, 1, 7, "ENG");
        Series currEDP (f, 1, 8, "EDP");
        Series currPERF (f, 1, 9, "PERF");

        // In clock-cap mode column 2 holds MHz, which does not share the power axis.
        const bool clockMode = device_->isClockCapMode();
        if (!plotDynamicMetrics)
        {
            p.setSimpleSubtitle(ss.str(), 12);
            if (clockMode) p.plotPowerLog({currPower, smaPower});
            else p.plotPowerLog({powerCap, currPower,smaPower});
        }
        else
        {
            Series dyn_en (f, 1, 11, "Dyn. EN");
            Series dyn_edp (f, 1, 12, "Dyn. EDP");
            Series dyn_eds (f, 1, 13, "Dyn. EDS");
            Series dyn_perf (f, 1, 10, "Dyn. Perf");
            p.setSimpleSubtitle(ss.str(), 12, 0.92);
            p.plotPowerLogWithDynamicMetrics(
                clockMode ? std::vector<Series>{currPower, smaPower} : std::vector<Series>{powerCap, currPower, smaPower},
                {dyn_en, dyn_edp, dyn_eds, dyn_perf});
        }
    }
    // If per-subdevice CSVs exist, render PNGs per GPU using same styles minimal
    if (device_->getNumSubdevices() > 1)
    {
        if (hasGnuplot)
        {
            for (size_t i = 0; i < device_->getNumSubdevices(); ++i)
            {
                const auto csv = logger_.getPerSubdeviceFileName(i);
                std::string img = csv;
                PlotBuilder ps(img.replace(img.end()-3, img.end(), "png"));
                ps.setPlotTitle(device_->getSubdeviceLabel(i) + " power log: " + device_->getName(), 16);
                Series pcap(csv, 1, 2, "P cap [W]");
                Series pav(csv, 1, 3, "P[W]");
                ps.plotPowerLog({pcap, pav});
            }
        }
        // Produce average_result.csv and summed_results.csv
        // Here we approximate averages over entire run using totals from devStateGlobal_
        double totalTime = devStateGlobal_.getTimeSinceReset<std::chrono::milliseconds>() / 1000.0;
        // Use overall energy as sum energy; average power is sum_energy / time; average per GPU is that divided by N
        // Since DeviceStateAccumulator currently integrates summed power for all subdevices (MultiCuda sums),
        // treat energySinceReset as total energy across GPUs.
        double totalEnergy = devStateGlobal_.getEnergySinceReset();
        size_t n = device_->getNumSubdevices();
        const auto outDir = logger_.getOutputDir();
        std::ofstream avgf(outDir + "average_result.csv", std::ios::out | std::ios::trunc);
        avgf << "avg_energy_per_gpu[J],avg_power_per_gpu[W],time[s]\n"
             << (totalEnergy / n) << "," << (totalEnergy / totalTime / n) << "," << totalTime << "\n";
        avgf.close();
        std::ofstream sumf(outDir + "summed_results.csv", std::ios::out | std::ios::trunc);
        sumf << "total_energy[J],avg_power_total[W],time[s]\n"
             << totalEnergy << "," << (totalEnergy / totalTime) << "," << totalTime << "\n";
        sumf.close();
    }
}

void Eco::staticEnergyProfiler(char* const* argv, int argc)
{
    std::vector<FinalPowerAndPerfResult> resultsVec;

    int testId = 0;
    constexpr int cooldownBetweenTestsInSec = 5;

    auto cooldownBetweenTests = [&] {
        logger_.clearCurrentTestId();
        // std::this_thread::sleep_for(std::chrono::seconds(cooldownBetweenTestsInSec));
        checkPowerAndPerformance(cooldownBetweenTestsInSec * 1e6);
    };

    auto runAppWithTestId = [&](int currentTestId) {
        logger_.setCurrentTestId(currentTestId);
        auto result = runAppWithSampling(argv);
        logger_.clearCurrentTestId();
        return result;
    };

    const auto warmupTestId = ++testId;
    const auto warmup = runAppWithTestId(warmupTestId);
    cooldownBetweenTests();

    std::stringstream stream;
    stream << "# examined application: ";
    for (int i=1; i<argc; i++) {
        stream << argv[i] << " ";
    }
    stream << "\n";
    stream << "# P_cap\tE\tP_av\ttime\tEDP\tdE\tdt\t%dE\t%dt\tP/(cycl/s)\ttest_id\n";
    stream << "# [W]\t[J]\t[W]\t[s]\t[Js]\t[J]\t[s]\t[%J]\t[%s][(cycl)/J]\t[(cycl/s)^2/W)]\t[-]\n";

    stream << "# " << std::fixed << std::setprecision(3) << warmup << "\t" << warmupTestId << "\n";
    stream << "# warmup done #\n";

    FinalPowerAndPerfResult reference;
    for(auto i = 0; i < cfg_.numIterations_; i++)
    {
        const auto currentTestId = ++testId;
        auto tmp = runAppWithTestId(currentTestId);
        cooldownBetweenTests();

        reference += tmp;
        stream << "# " << std::fixed << std::setprecision(3) << tmp << "\t" << currentTestId << "\n";
    }
    reference /= cfg_.numIterations_;
    resultsVec.push_back(reference);
    stream << reference << "\t\n";

    auto powerLimitsVec = prepareListOfPowerCapsInMicroWatts();
    for (auto& currentLimit : powerLimitsVec) {
        device_->setPowerLimitInMicroWatts(currentLimit);

        FinalPowerAndPerfResult avResult;
        for (auto i = 0; i < cfg_.numIterations_; i++)
        {
            const auto currentTestId = ++testId;
            auto tmp = runAppWithTestId(currentTestId);
            cooldownBetweenTests();

            avResult += tmp;
            stream << "# " << std::fixed << std::setprecision(3) << tmp << "\t" << currentTestId << "\n";
        }

        std::cout << FLUSH_AND_RETURN;
        avResult /= cfg_.numIterations_;

        auto k = getK();
        auto mPlus = EnergyTimeResult(avResult.energy,
                                        avResult.time_.totalTime_,
                                        avResult.pkgPower).checkPlusMetric(reference.getEnergyAndTime(), k);
        auto mPlusDynamic = (1.0/k) * (reference.getInstrPerSec() / avResult.getInstrPerSec()) *
                            ((k-1.0) * (avResult.getEnergyPerInstr() / reference.getEnergyPerInstr()) + 1.0);
        auto&& timeDelta = avResult.time_.totalTime_ - reference.time_.totalTime_;
        resultsVec.emplace_back((double)currentLimit / 1000000,
                                 avResult.energy,
                                 avResult.pkgPower,
                                 avResult.pp0power,
                                 avResult.pp1power,
                                 avResult.dramPower,
                                 avResult.time_.totalTime_,
                                 avResult.inst,
                                 avResult.cycl,
                                 avResult.energy - reference.energy,
                                 timeDelta,
                                 100 * (avResult.energy - reference.energy) / reference.energy,
                                 100 * (timeDelta) / reference.time_.totalTime_,
                                 mPlus);
        stream << resultsVec.back() << "\t" << mPlusDynamic << "\t\n";
        if (resultsVec.back().relativeDeltaT > (double)cfg_.perfDropStopCondition_) {
            break;
        }
    }
    stream << "# PowerCap for: min(E): "
            << std::min_element(resultsVec.begin(),
                                resultsVec.end(),
                                CompareFinalResultsForMinE())->powercap
            << " W, "
            << "min(Et): "
            << std::min_element(resultsVec.begin(),
                                resultsVec.end(),
                                CompareFinalResultsForMinEt())->powercap
            << " W, "
            << "min(M+): "
            << std::min_element(resultsVec.begin(),
                                resultsVec.end(),
                                CompareFinalResultsForMplus())->powercap
            << " W.\n";
    logger_.logToResultFile(stream);
}