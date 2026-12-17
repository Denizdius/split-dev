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

#include <cerrno>
#include <sys/types.h>
#include <sys/wait.h>

// The tuning loops use `status != 0` to mean "the app is still running".
// Plain waitpid() writes the exit status into that variable, so an app that
// exits with a non-zero code (or is killed by a signal) left it non-zero and
// the loops kept going forever. This helper sets status to 0 once the child
// has finished for any reason, and leaves it untouched while it runs.
inline void updateChildStatus(pid_t childPid, int& status)
{
    int raw = 0;
    const pid_t r = waitpid(childPid, &raw, WNOHANG);
    if (r == childPid || (r < 0 && errno == ECHILD))
    {
        status = 0;
    }
}
