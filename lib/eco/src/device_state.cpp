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

#include "device_state.hpp"

#include <set>

DeviceStateAccumulator::DeviceStateAccumulator(std::shared_ptr<Device> d) :
    absoluteStartTime_(std::chrono::high_resolution_clock::now()),
    timeOfLastReset_(std::chrono::high_resolution_clock::now()),
    device_(d),
    prev_(0.0, 0, timeOfLastReset_),
    curr_(prev_),
    next_(prev_)
{
}

void DeviceStateAccumulator::resetState()
{
    device_->reset();
    timeOfLastReset_ = std::chrono::high_resolution_clock::now();
    totalEnergySinceReset_ = 0.0;
    sample();
    sample();
}

DeviceStateAccumulator& DeviceStateAccumulator::sample()
{
    prev_ = curr_;
    curr_ = next_;
    // ------------------------------------------------------------------
    // this is specific to Intel RAPL power/energy measurements:
    // in order to have any valid readings, RAPL must be sampled
    // preety frequently so that the energy counter reading is updated
    // before the couter overflow.
    device_->triggerPowerApiSample();
    // for other devices like NVIDIA it is handled by the API (e.g., NVML)
    // ------------------------------------------------------------------
    // The counter can legitimately drop (worker restart, reset() deleting the
    // count files). A drop starts a new baseline: that one sample counts 0
    // kernels and later samples are deltas from the new reading. Counting the
    // whole new reading instead would spike, because on multi-GPU/vLLM the
    // counter is a sum over several workers' files and only one may have
    // restarted. Unsigned subtraction is only done when it cannot wrap.
    const unsigned long long perfCounter = device_->getPerfCounter();
    const unsigned long long prevCount = curr_.kernelsCount_;
    kernelsDelta_ = (perfCounter >= prevCount) ? (perfCounter - prevCount) : 0ULL;

    next_ = PowerAndPerfState(
        device_->getCurrentPowerInWatts(std::nullopt),
        perfCounter,
        std::chrono::high_resolution_clock::now());

    auto timeDeltaMs = std::chrono::duration_cast<std::chrono::milliseconds>(next_.time_ - curr_.time_).count();
    totalEnergySinceReset_ += next_.power_ * timeDeltaMs / 1000;
    return *this;
}

// Helper: per-subdevice power snapshot lines generation moved to Logger side; no change here

double DeviceStateAccumulator::getCurrentPower(Domain d)
{
    return device_->getCurrentPowerInWatts(d);
}

double DeviceStateAccumulator::getPerfCounterSinceReset()
{
    return device_->getPerfCounter();
}

double DeviceStateAccumulator::getEnergySinceReset() const
{
    return totalEnergySinceReset_;
}

PowAndPerfResult DeviceStateAccumulator::getCurrentPowerAndPerf(std::optional<std::reference_wrapper<Trigger>> trigger) const
{
    double perfCounterDelta = (double)kernelsDelta_;
    if (trigger.has_value())
    {
        // For multi-GPU devices, Wait Phase should be driven by a single-GPU power signal (device-defined),
        // not necessarily by the sum across all GPUs used for energy accounting/logging.
        trigger->get().appendPowerSampleToSmaFilter(device_->getTriggerPowerInWatts());
        trigger->get().updateComputeActivityFlag(perfCounterDelta > 0.0);
    }
    double timeDeltaMilliSeconds = std::chrono::duration_cast<std::chrono::milliseconds>(next_.time_ - curr_.time_).count();
    return PowAndPerfResult(
        perfCounterDelta,
        timeDeltaMilliSeconds / 1000,
        device_->getPowerLimitInWatts(),
        next_.power_ * timeDeltaMilliSeconds / 1000, // Watts x seconds
        next_.power_,
        0.0, // memory power - not available for GPU
        (trigger.has_value() ? trigger->get().getCurrentFilteredPowerInWatts() : -1.0) // TODO: this should be filtered power
        );
}

// Temporary disabled
// ----------------------------------------------------------------------------------------
// std::vector<double> DeviceStateAccumulator::getTotalEnergyVec(Domain d)
// {
//     std::vector<double> result;
//     for (auto&& rapl : raplVec_) {
//         result.push_back(rapl.getTotalEnergy()[d]);
//     }
//     return result;
// }
// ----------------------------------------------------------------------------------------
