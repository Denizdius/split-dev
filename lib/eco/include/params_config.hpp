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

#include <string>

class ParamsConfig {
public:
    ParamsConfig();
    const std::string configFileName_ {"params.conf"};
	int msPause_ {5}; // sampling time
    int percentStep_ {5};
    int idleCheckTime_ {5};
    int numIterations_ {5};
    int perfDropStopCondition_ {100};
    int powerSampleOn_ {1};
    int targetMetric_ {0}; // 0 - Energy by default, 1 - EDP, 2 - EDS
    int msTestPhasePeriod_ {1000};
    int usTestPhasePeriod_ {msTestPhasePeriod_ * 1000};
    int reducedPowerCapRange_ {0};
    int optimizationDelay_ {0}; // seconds
    int isPowerLogOn_ {1};
    int referenceRunMultiplier_{1};
    int repeatTuningPeriodInSec_ {10}; // seconds
    int tuningStartDelaySec_ {0}; // seconds to wait before the first tuning window
    int testPhaseRepeats_ {1}; // test phases accumulated at each search candidate
    int keepCapBandW_ {40}; // watts either side of a kept cap for the next search
    int tuningStartOnTrigger_ {0}; // 1 = first tuning starts when /tmp/trigger_file is touched (e.g. by the app when generation starts)
    int tuningStartTriggerMaxWaitSec_ {600};
    int tuningStartAfterTriggerSec_ {0}; // with tuningStartOnTrigger: wait this long after the trigger before the first search
    int searchMinPowerW_ {0}; // lowest cap any search may pick; 0 = hardware minimum
    int searchMaxPowerW_ {0}; // highest cap any search may pick; 0 = hardware maximum // with tuningStartOnTrigger: start anyway after this long; 0 = wait forever
    int clockCap_ {0}; // 1 = search SM clock caps instead of power caps (same as DEPO --clock-cap)
    int clockSearchMinPercent_ {60}; // clock-cap mode: lowest clock any search may pick, % of the max SM clock
    int clockSearchMaxMHz_ {0}; // clock-cap mode: highest clock any search may pick; 0 = the sustained clock measured in the reference window
    int clockSearchStopMHz_ {0}; // clock-cap mode: GSS stops once its range is this many MHz wide; 0 = 1/25 of the range
    double clockSearchStopPercent_ {10.0}; // clock-cap mode: % of the search range where GSS stops (10 = 6 tests on every GPU); 0 = use clockSearchStopMHz or 1/25
    int decodeOnlyWindows_ {0}; // 1 = test windows skip 0-token slices and time prefill separately (same as DEPO --decode-only)
    double decodeOnlyPrefillWaitSec_ {0.0}; // decode-only with --en-perf-limit and power caps: extend a test window by up to this long to time one complete prefill; 0 = never
    int loadCorrectedSpeed_ {-1}; // score decode-only windows on step time corrected for running requests: 1 = on, 0 = off, -1 = on with clock caps, off with power caps
    int keepCapBandMHz_ {150}; // clock-cap mode with --keep-cap: MHz either side of the kept clock cap
    int persistentKernelMaxWaitSec_ {300}; // --persistent-kernel: give up waiting for kernels after this long; 0 = wait forever
    double tuningStartPowerRiseW_ {5.0}; // immediate-mode fallback: trigger-GPU power rise (W) that starts tuning
    bool persistentKernelTrigger_ {false};
    double k_ {1.0};
    bool doWaitPhase_ {true};
    bool loadCorrectionOn(bool decodeOnly, bool clockCap) const
    {
        return decodeOnly && (loadCorrectedSpeed_ < 0 ? clockCap : loadCorrectedSpeed_ != 0);
    }
    void printConfigExplained();
private:
    void loadConfig();
};