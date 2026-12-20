/*
   Copyright 2025, Deniz Karabacak.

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

#include "devices/multi_cuda_device.hpp"
#include "devices/kernel_counter.hpp"

#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <fstream>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>

MultiCudaDevice::MultiCudaDevice(const std::vector<int>& deviceIds, bool asyncIndependentPerGpuCaps)
  : deviceIDs_(deviceIds), asyncIndependentPerGpuCaps_(asyncIndependentPerGpuCaps)
{
  // CUDA driver init to be consistent with single GPU path
  CUresult cuRes = cuInit(0);
  if (cuRes != CUDA_SUCCESS) {
    std::cerr << "cuInit failed with code " << cuRes << "\n";
  }

  nvResult_ = nvmlInit();
  if (NVML_SUCCESS != nvResult_)
  {
    throw std::runtime_error(std::string("Failed to initialize NVML: ") + nvmlErrorString(nvResult_));
  }
  nvResult_ = nvmlDeviceGetCount(&deviceCount_);
  if (NVML_SUCCESS != nvResult_)
  {
    throw std::runtime_error(std::string("Failed to query device count: ") + nvmlErrorString(nvResult_));
  }
  validateDeviceIds();
  initDeviceHandles();
  validateHomogeneousModel();
  defaultPowerLimitInWatts_.resize(deviceIDs_.size());
  for (size_t i = 0; i < deviceIDs_.size(); ++i)
  {
    // Use the driver default, not the enforced limit: a previous crashed run
    // may have left a low cap enforced, which must not become the restore target.
    unsigned defMw = 0;
    nvmlReturn_t r = nvmlDeviceGetPowerManagementDefaultLimit(deviceHandles_[deviceIDs_[i]], &defMw);
    if (NVML_SUCCESS != r)
    {
      std::cerr << "Warning: failed to query default power limit of GPU " << deviceIDs_[i] << ": "
                << nvmlErrorString(r) << "; falling back to the enforced limit\n";
      r = nvmlDeviceGetEnforcedPowerLimit(deviceHandles_[deviceIDs_[i]], &defMw);
    }
    defaultPowerLimitInWatts_[i] = (NVML_SUCCESS == r) ? static_cast<double>(defMw) / 1000.0 : 0.0;
  }
  currentCapsMicroW_.resize(deviceIDs_.size());
  for (size_t i = 0; i < deviceIDs_.size(); ++i)
  {
    unsigned currMw = 0;
    if (NVML_SUCCESS == nvmlDeviceGetEnforcedPowerLimit(deviceHandles_[deviceIDs_[i]], &currMw))
      currentCapsMicroW_[i] = static_cast<unsigned long>(currMw) * 1000UL;
    else
      currentCapsMicroW_[i] = 0UL;
  }
}

void MultiCudaDevice::validateDeviceIds() const
{
  std::set<int> seen;
  for (int id : deviceIDs_)
  {
    if (id < 0 || static_cast<unsigned>(id) >= deviceCount_)
      throw std::invalid_argument("Invalid GPU ID " + std::to_string(id) + ": NVML reports "
                                  + std::to_string(deviceCount_) + " device(s)");
    if (!seen.insert(id).second)
      throw std::invalid_argument("Duplicate GPU ID " + std::to_string(id));
  }
}

void MultiCudaDevice::initDeviceHandles()
{
  deviceHandles_.resize(deviceCount_);
  for (unsigned i = 0; i < deviceCount_; ++i)
  {
    nvmlDevice_t h;
    nvmlReturn_t r = nvmlDeviceGetHandleByIndex(i, &h);
    if (r != NVML_SUCCESS)
    {
      throw std::runtime_error("Failed to get NVML handle for device " + std::to_string(i) + ": " + nvmlErrorString(r));
    }
    deviceHandles_[i] = h;
  }

  // PCI bus ID per selected GPU, same key format as the injection library's kernels_gpu_<key>.<pid> files.
  busKeys_.clear();
  for (int id : deviceIDs_)
  {
    std::string key;
    nvmlPciInfo_t pci;
    if (id >= 0 && static_cast<size_t>(id) < deviceHandles_.size()
        && nvmlDeviceGetPciInfo(deviceHandles_[id], &pci) == NVML_SUCCESS)
    {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%04x-%02x-%02x", pci.domain, pci.bus, pci.device);
      key = buf;
    }
    busKeys_.push_back(key);
  }
}

void MultiCudaDevice::validateHomogeneousModel() const
{
  // Ensure all selected devices share the same name
  if (deviceIDs_.empty()) return;
  char name0[96] = {0};
  if (nvmlDeviceGetName(deviceHandles_[deviceIDs_[0]], name0, sizeof(name0)) != NVML_SUCCESS) return;
  for (size_t i = 1; i < deviceIDs_.size(); ++i)
  {
    char name[96] = {0};
    if (nvmlDeviceGetName(deviceHandles_[deviceIDs_[i]], name, sizeof(name)) != NVML_SUCCESS) continue;
    if (std::string(name) != std::string(name0))
    {
      std::cerr << "Warning: Selected GPUs have different models; proceeding but behavior may vary.\n";
      break;
    }
  }
}

std::string MultiCudaDevice::getName() const
{
  if (deviceIDs_.empty()) return std::string("No GPU");
  char name[96] = {0};
  if (nvmlDeviceGetName(deviceHandles_[deviceIDs_[0]], name, sizeof(name)) != NVML_SUCCESS)
    return std::string("Unknown GPU");
  std::stringstream ss;
  ss << name << " x" << deviceIDs_.size();
  return ss.str();
}

std::pair<unsigned, unsigned> MultiCudaDevice::getMinMaxLimitInWatts() const
{
  // Intersect min/max across all selected GPUs
  unsigned globalMinW = 0;
  unsigned globalMaxW = UINT_MAX;
  for (int id : deviceIDs_)
  {
    unsigned minMw = 0, maxMw = 0;
    if (nvmlDeviceGetPowerManagementLimitConstraints(deviceHandles_[id], &minMw, &maxMw) == NVML_SUCCESS)
    {
      globalMinW = std::max(globalMinW, minMw / 1000);
      globalMaxW = std::min(globalMaxW, maxMw / 1000);
    }
  }
  if (globalMaxW < globalMinW) globalMaxW = globalMinW;
  return applySearchBounds({globalMinW, globalMaxW});
}

double MultiCudaDevice::getPowerLimitInWatts() const
{
  if (deviceIDs_.empty()) return -1.0;
  if (inPerGpuSearchSession_ && asyncIndependentPerGpuCaps_
      && searchFocusIndex_ < deviceIDs_.size())
  {
    unsigned currMw = 0;
    if (nvmlDeviceGetEnforcedPowerLimit(deviceHandles_[deviceIDs_[searchFocusIndex_]], &currMw) != NVML_SUCCESS)
      return -1.0;
    return static_cast<double>(currMw) / 1000.0;
  }
  if (asyncIndependentPerGpuCaps_ && deviceIDs_.size() > 1)
  {
    double sumMw = 0.0;
    int n = 0;
    for (int id : deviceIDs_)
    {
      unsigned currMw = 0;
      if (nvmlDeviceGetEnforcedPowerLimit(deviceHandles_[id], &currMw) == NVML_SUCCESS)
      {
        sumMw += static_cast<double>(currMw);
        ++n;
      }
    }
    if (n == 0) return -1.0;
    return (sumMw / static_cast<double>(n)) / 1000.0;
  }
  unsigned currMw = 0;
  if (nvmlDeviceGetEnforcedPowerLimit(deviceHandles_[deviceIDs_[0]], &currMw) != NVML_SUCCESS) return -1.0;
  return static_cast<double>(currMw) / 1000.0;
}

void MultiCudaDevice::applyPerGpuVectorMicroWatts_(const std::vector<unsigned long>& microWattsPerSubdevice)
{
  currentCapsMicroW_ = microWattsPerSubdevice;
  for (size_t i = 0; i < deviceIDs_.size(); ++i)
  {
    unsigned long limitInMilliWatts = microWattsPerSubdevice[i] / 1000UL;
    nvmlReturn_t r =
        nvmlDeviceSetPowerManagementLimit(deviceHandles_[deviceIDs_[i]], limitInMilliWatts);
    if (r != NVML_SUCCESS)
    {
      std::cerr << "Failed to set power limit " << limitInMilliWatts << " mW for GPU " << deviceIDs_[i]
                << ": " << nvmlErrorString(r) << "\n";
    }
  }
}

void MultiCudaDevice::beginPerGpuSearchSession(size_t focusIndex, const std::vector<unsigned long>& baselineCapsMicroW)
{
  if (!asyncIndependentPerGpuCaps_ || baselineCapsMicroW.size() != deviceIDs_.size())
  {
    return;
  }
  searchFocusIndex_ = focusIndex;
  searchBaselineCapsMicroW_ = baselineCapsMicroW;
  inPerGpuSearchSession_ = true;
  applyPerGpuVectorMicroWatts_(baselineCapsMicroW);
}

void MultiCudaDevice::endPerGpuSearchSession()
{
  inPerGpuSearchSession_ = false;
}

void MultiCudaDevice::setPowerLimitInMicroWatts(unsigned long limitInMicroW)
{
  if (inPerGpuSearchSession_ && asyncIndependentPerGpuCaps_
      && searchFocusIndex_ < deviceIDs_.size())
  {
    std::vector<unsigned long> caps = searchBaselineCapsMicroW_;
    caps[searchFocusIndex_] = limitInMicroW;
    applyPerGpuVectorMicroWatts_(caps);
    return;
  }
  unsigned long limitInMilliWatts = limitInMicroW / 1000UL;
  currentCapsMicroW_.assign(deviceIDs_.size(), limitInMicroW);
  for (int id : deviceIDs_)
  {
    nvmlReturn_t r = nvmlDeviceSetPowerManagementLimit(deviceHandles_[id], limitInMilliWatts);
    if (r != NVML_SUCCESS)
    {
      std::cerr << "Failed to set power limit " << limitInMilliWatts << " mW for GPU " << id
                << ": " << nvmlErrorString(r) << "\n";
    }
  }
}

void MultiCudaDevice::setPowerLimitsPerGpuMicroWatts(const std::vector<unsigned long>& microWattsPerSubdevice)
{
  if (!asyncIndependentPerGpuCaps_)
  {
    if (!microWattsPerSubdevice.empty())
    {
      setPowerLimitInMicroWatts(microWattsPerSubdevice.front());
    }
    return;
  }
  if (microWattsPerSubdevice.size() != deviceIDs_.size())
  {
    std::cerr << "MultiCudaDevice: expected " << deviceIDs_.size() << " per-GPU caps, got "
              << microWattsPerSubdevice.size() << "\n";
    return;
  }
  applyPerGpuVectorMicroWatts_(microWattsPerSubdevice);
}

void MultiCudaDevice::reset()
{
  clearDepoKernelCounterFiles();
}

double MultiCudaDevice::getCurrentPowerInWatts(std::optional<Domain>) const
{
  // Sum instantaneous power across all selected GPUs for logging
  double sumW = 0.0;
  for (int id : deviceIDs_)
  {
    unsigned powerMw = 0;
    if (nvmlDeviceGetPowerUsage(deviceHandles_[id], &powerMw) == NVML_SUCCESS)
      sumW += static_cast<double>(powerMw) / 1000.0;
  }
  return sumW;
}

double MultiCudaDevice::getCurrentPowerInWattsForSubdevice(size_t index) const
{
  if (index >= deviceIDs_.size()) return 0.0;
  unsigned powerMw = 0;
  if (nvmlDeviceGetPowerUsage(deviceHandles_[deviceIDs_[index]], &powerMw) != NVML_SUCCESS)
    return 0.0;
  return static_cast<double>(powerMw) / 1000.0;
}

double MultiCudaDevice::getPowerLimitInWattsForSubdevice(size_t index) const
{
  if (index >= deviceIDs_.size()) return -1.0;
  unsigned currMw = 0;
  if (nvmlDeviceGetEnforcedPowerLimit(deviceHandles_[deviceIDs_[index]], &currMw) != NVML_SUCCESS)
    return -1.0;
  return static_cast<double>(currMw) / 1000.0;
}

unsigned long long int MultiCudaDevice::getPerfCounter() const
{
  // During a per-GPU search session only the focused GPU's launches count. Switching between this and the
  // total changes the counter value; DeviceStateAccumulator treats a counter drop as a new baseline (delta 0
  // for that sample), so changing the source between sessions is safe.
  // Tokens have no per-GPU split, so per-GPU sessions score on the total token rate.
  if (depoPerfCounterSource() != DepoPerfCounterSource::TOKENS
      && inPerGpuSearchSession_ && searchFocusIndex_ < busKeys_.size() && !busKeys_[searchFocusIndex_].empty())
  {
    return sumDepoPerGpuKernelCountFiles(busKeys_[searchFocusIndex_]);
  }
  return sumDepoPerfCounterFiles();
}

void MultiCudaDevice::restoreDefaultLimits()
{
  for (size_t i = 0; i < deviceIDs_.size(); ++i)
  {
    if (defaultPowerLimitInWatts_[i] <= 0.0)
    {
      std::cerr << "No known default power limit for GPU " << deviceIDs_[i] << "; leaving its cap as is.\n";
      continue;
    }
    unsigned long mw = static_cast<unsigned long>(defaultPowerLimitInWatts_[i] * 1000.0);
    nvmlReturn_t r = nvmlDeviceSetPowerManagementLimit(deviceHandles_[deviceIDs_[i]], mw);
    if (r != NVML_SUCCESS)
    {
      std::cerr << "Failed to restore default power limit for GPU " << deviceIDs_[i]
                << ": " << nvmlErrorString(r) << "\n";
    }
  }
}


