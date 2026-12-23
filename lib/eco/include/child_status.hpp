/*
   Copyright 2026, Deniz Karabacak.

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

#include <atomic>
#include <cerrno>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <system_error>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>

// Exit code of the last reaped application process: WEXITSTATUS, or
// 128+signal if it was killed. -1 until one has been reaped.
inline std::atomic<int> g_lastChildExitCode {-1};

// Set by the signal watcher as soon as SIGINT/SIGTERM arrives so the main
// thread stops issuing new caps or entering new tuning phases.
inline std::atomic<bool> g_terminationRequested {false};

inline void requestTermination() { g_terminationRequested.store(true); }
inline bool isTerminationRequested() { return g_terminationRequested.load(); }
inline void resetTerminationRequested() { g_terminationRequested.store(false); }

inline void recordChildExit(int rawStatus)
{
    if (WIFEXITED(rawStatus)) g_lastChildExitCode.store(WEXITSTATUS(rawStatus));
    else if (WIFSIGNALED(rawStatus)) g_lastChildExitCode.store(128 + WTERMSIG(rawStatus));
}

/// True if a process of group \p pgid still runs. Unlike kill(-pgid, 0), this does not count zombies, which
/// stay in the group for good where PID 1 does not reap orphans (some containers).
inline bool hasLiveProcessInGroup(pid_t pgid)
{
    if (kill(-pgid, 0) != 0) return false;
    bool readAny = false;
    std::error_code ec;
    for (std::filesystem::directory_iterator it("/proc", ec), end; !ec && it != end; it.increment(ec))
    {
        std::ifstream in(it->path() / "stat");
        std::string stat;
        std::getline(in, stat, '\0'); // the whole file: the name may contain a newline
        const auto nameEnd = stat.rfind(')');
        if (nameEnd == std::string::npos) continue;
        // "<pid> (<name>) <state> <ppid> <pgrp> ... <num_threads> ..."; the name may contain brackets
        std::istringstream rest(stat.substr(nameEnd + 1));
        char state = 0;
        pid_t ppid = 0, group = 0;
        if (!(rest >> state >> ppid >> group)) continue;
        readAny = true;
        if (group != pgid) continue;
        std::string skipped;
        for (int i = 0; i < 14; ++i) rest >> skipped; // fields 6 to 19
        long threads = 0;
        rest >> threads;
        // 'Z' with more than one thread: only the main thread has ended, the process still works.
        if ((state != 'Z' && state != 'X') || threads > 1) return true;
    }
    return !readAny; // /proc not readable: assume it still runs
}

/// Set by the forked child when the app could not be started, so it is not mistaken for an app that ran
/// and returned 127 itself. In shared memory: call it once before fork().
inline std::atomic<bool>& appStartFailed()
{
    static std::atomic<bool>* const flag = [] {
        void* p = mmap(nullptr, sizeof(std::atomic<bool>), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return new (p) std::atomic<bool>(false);
    }();
    return *flag;
}

inline int lastChildExitCode() { return g_lastChildExitCode.load(); }

// The tuning loops use `status != 0` to mean "the app is still running".
// Plain waitpid() writes the exit status into that variable, so an app that
// exits with a non-zero code (or is killed by a signal) left it non-zero and
// the loops kept going forever. This helper sets status to 0 once the child
// has finished for any reason, and leaves it untouched while it runs.
inline void updateChildStatus(pid_t childPid, int& status)
{
    if (isTerminationRequested())
    {
        status = 0;
        return;
    }
    int raw = 0;
    const pid_t r = waitpid(childPid, &raw, WNOHANG);
    if (r == childPid)
    {
        recordChildExit(raw);
        status = 0;
    }
    else if (r < 0 && errno == ECHILD)
    {
        status = 0;
    }
}
