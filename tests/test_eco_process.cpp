// Runs the whole DEPO loop (Eco) around a small app on a simulated device and checks
// an app that cannot start, Ctrl-C, and long re-tuning periods.
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "check.hpp"
#include "child_status.hpp"
#include "eco.hpp"
#include "fake_device.hpp"

namespace fs = std::filesystem;

// Appends "<pid> set|restore" to caps.log on every limit change.
class LoggingDevice : public FakeDevice
{
public:
    LoggingDevice() : FakeDevice(100, 300, [](double) { return 1000.0; }, [](double cap) { return cap; }) {}
    void setPowerLimitInMicroWatts(unsigned long v) override { FakeDevice::setPowerLimitInMicroWatts(v); note("set"); }
    void restoreDefaultLimits() override { FakeDevice::restoreDefaultLimits(); note("restore"); }

private:
    static void note(const char* what) { std::ofstream("caps.log", std::ios::app) << getpid() << " " << what << "\n"; }
};

struct CapLog
{
    int sets {0};
    std::map<pid_t, int> linesPerPid;
};

static CapLog readCapLog()
{
    CapLog log;
    std::ifstream in("caps.log");
    pid_t pid;
    std::string what;
    while (in >> pid >> what)
    {
        log.sets += what == "set";
        ++log.linesPerPid[pid];
    }
    return log;
}

static void writeConfig(int repeatTuningPeriodInSec)
{
    std::ifstream in(std::string(SPLIT_SOURCE_DIR) + "/config.yaml");
    std::ofstream out("config.yaml");
    std::string line;
    while (std::getline(in, line))
    {
        if (line.rfind("msPause:", 0) == 0) line = "msPause: 20";
        if (line.rfind("msTestPhasePeriod:", 0) == 0) line = "msTestPhasePeriod: 100";
        if (line.rfind("doWaitPhase:", 0) == 0) line = "doWaitPhase: 0";
        if (line.rfind("repeatTuningPeriodInSec:", 0) == 0)
            line = "repeatTuningPeriodInSec: " + std::to_string(repeatTuningPeriodInSec);
        out << line << "\n";
    }
}

// Starts DEPO the way main() does, in its own process and directory (result folders are named by the second).
static pid_t startDepo(std::vector<std::string> app, bool search)
{
    const pid_t pid = fork();
    if (pid < 0) // kill(-1) in the tests would signal every process
    {
        std::perror("fork");
        std::exit(1);
    }
    if (pid > 0) return pid;

    if (!std::freopen("depo.log", "w", stdout)) _exit(99);
    Eco::blockTerminationSignals();
    std::vector<char*> argv {const_cast<char*>("DEPO")};
    for (auto& a : app) argv.push_back(a.data());
    argv.push_back(nullptr);
    {
        Eco eco(std::make_shared<LoggingDevice>());
        eco.installSignalHandling();
        if (search) eco.runAppWithSearch(argv.data(), TargetMetric::MIN_E, SearchType::GOLDEN_SECTION_SEARCH);
        else eco.runAppWithSampling(argv.data());
        std::ofstream("returned"); // main() writes the result row after this
    }
    if (appStartFailed()) std::ofstream("start_failed");
    const int appExit = lastChildExitCode();
    std::exit(appExit > 0 ? appExit : 0);
}

// Exit code of DEPO, 1000 + signal if it was killed, -1 if it did not end within 20 s.
static int waitForDepo(pid_t pid)
{
    for (int i = 0; i < 400; ++i)
    {
        int raw = 0;
        if (waitpid(pid, &raw, WNOHANG) == pid) return WIFEXITED(raw) ? WEXITSTATUS(raw) : 1000 + WTERMSIG(raw);
        usleep(50 * 1000);
    }
    kill(pid, SIGKILL);
    waitpid(pid, nullptr, 0);
    return -1;
}

int main()
{
    const fs::path dir = fs::temp_directory_path() / ("depo_process_test_" + std::to_string(getpid()));
    const auto enterFreshDir = [&](const char* name, int repeatTuningPeriodInSec) {
        fs::create_directories(dir / name);
        fs::current_path(dir / name);
        writeConfig(repeatTuningPeriodInSec);
    };

    // An app that cannot be started: DEPO reports 127, and the forked child never acts as a second DEPO.
    {
        enterFreshDir("missing_app_search", 0);
        const pid_t depo = startDepo({"/no/such/command"}, true);
        CHECK(waitForDepo(depo) == 127);
        const auto log = readCapLog();
        CHECK(log.linesPerPid.size() == 1 && log.linesPerPid.count(depo) == 1);
        CHECK(fs::exists("start_failed"));

        // An app that did run and returned 127 itself keeps its result.
        enterFreshDir("app_returns_127", 0);
        CHECK(waitForDepo(startDepo({"sh", "-c", "exit 127"}, true)) == 127);
        CHECK(!fs::exists("start_failed"));

        enterFreshDir("missing_app_sampling", 0);
        CHECK(waitForDepo(startDepo({"/no/such/command"}, false)) == 127);
    }

    // Ctrl-C without tuning: DEPO ends with the app, not 10 s later.
    {
        enterFreshDir("ctrl_c", 0);
        const auto start = std::chrono::steady_clock::now();
        const pid_t depo = startDepo({"sleep", "30"}, false);
        sleep(1);
        kill(depo, SIGTERM); // same path as SIGINT, which a background shell may have set to ignored
        CHECK(waitForDepo(depo) == 128 + SIGTERM);
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(6));
        CHECK(fs::exists("returned")); // the run up to Ctrl-C is still reported
    }

    // A worker that outlives the app's main process still gets time to finish cleanly, in both modes.
    for (const bool search : {false, true})
    {
        enterFreshDir(search ? "worker_search" : "worker_sampling", 0);
        const pid_t depo = startDepo({"sh", "-c",
            "(trap 'sleep 1; touch saved; exit' TERM; while :; do sleep 0.1; done) & wait"}, search);
        sleep(1);
        kill(depo, SIGTERM);
        CHECK(waitForDepo(depo) == 128 + SIGTERM);
        CHECK(fs::exists("saved"));
    }

    // Workers that ended but are never reaped (PID 1 of some containers) are not waited for.
    {
        enterFreshDir("zombie_worker", 0);
        prctl(PR_SET_CHILD_SUBREAPER, 1); // orphans come to this process, which does not reap them
        const pid_t depo = startDepo({"sh", "-c", "sleep 30 & wait"}, false);
        sleep(1);
        const auto start = std::chrono::steady_clock::now();
        kill(depo, SIGTERM);
        CHECK(waitForDepo(depo) == 128 + SIGTERM);
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(6));
        prctl(PR_SET_CHILD_SUBREAPER, 0);
    }

    // A worker also gets its time when the app's main process answers the signal with an error code.
    {
        enterFreshDir("worker_app_error", 0);
        const pid_t depo = startDepo({"bash", "-c",
            "trap 'exit 1' TERM; (trap 'sleep 1; touch saved; exit' TERM; while :; do sleep 0.1; done) & wait"}, false);
        sleep(1);
        kill(depo, SIGTERM);
        CHECK(waitForDepo(depo) == 128 + SIGTERM);
        CHECK(fs::exists("saved"));
    }

    // A re-tuning period above 2147 s: one search, then the cap is held.
    // GSS on this range takes 8 tests, plus 1 cap for the execution phase.
    {
        enterFreshDir("long_period", 3600);
        CHECK(waitForDepo(startDepo({"sleep", "4"}, true)) == 0);
        CHECK(readCapLog().sets == 9);
    }

    fs::current_path(fs::temp_directory_path());
    fs::remove_all(dir);
    return TEST_RESULT();
}
