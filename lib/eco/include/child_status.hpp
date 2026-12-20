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
