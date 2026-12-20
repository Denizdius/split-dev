// Copyright 2021-2022 NVIDIA Corporation. All rights reserved
//
// This sample demostrates using the profiler API in injection mode.
// Build this file as a shared object, and set environment variable
// CUDA_INJECTION64_PATH to the full path to the .so.
//
// CUDA will load the object during initialization and will run
// the function called 'InitializeInjection'.
//
// After the initialization routine  returns, the application resumes running,
// with the registered callbacks triggering as expected.  These callbacks
// are used to start a Profiler API session using Kernel Replay and
// Auto Range modes.
//
// A configurable number of kernel launches (default 10) are run
// under one session.  Before the 11th kernel launch, the callback
// ends the session, prints metrics, and starts a new session.
//
// An atexit callback is also used to ensure that any partial sessions
// are handled when the target application exits.
//
// This code supports multiple contexts and multithreading through
// locking shared data structures.

// System headers
#include <iostream>
using ::std::cerr;
using ::std::cout;
using ::std::endl;

#include <atomic>
#include <chrono>
#include <mutex>
using ::std::mutex;

#include <string>
using ::std::string;

#include <unordered_map>
using ::std::unordered_map;

#include <unordered_set>
using ::std::unordered_set;

#include <vector>
using ::std::vector;

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>

// CUDA headers
#include <cuda.h>
#include <cuda_runtime_api.h>

// CUPTI headers
#include <cupti_callbacks.h>
#include <cupti_profiler_target.h>
#include <cupti_driver_cbid.h>
#include <cupti_target.h>
#include <cupti_activity.h>
#include "helper_cupti.h"

// NVPW headers
#include <nvperf_host.h>

#include <Eval.h>
using ::NV::Metric::Eval::PrintMetricValues;

#include <Metric.h>
using ::NV::Metric::Config::GetConfigImage;
using ::NV::Metric::Config::GetCounterDataPrefixImage;

#include <Utils.h>
using ::NV::Metric::Utils::GetNVPWResultString;

// Macros
// Export InitializeInjection symbol.
#ifdef _WIN32
#define DLLEXPORT __declspec(dllexport)
#define HIDDEN
#else
#define DLLEXPORT __attribute__((visibility("default")))
#define HIDDEN __attribute__((visibility("hidden")))
#endif

// Profiler API configuration data, per-context.
struct CtxProfilerData
{
    CUcontext       ctx;
    int             deviceId;
    cudaDeviceProp  deviceProp;
    vector<uint8_t> counterAvailabilityImage;
    CUpti_Profiler_CounterDataImageOptions counterDataImageOptions;
    vector<uint8_t> counterDataImage;
    vector<uint8_t> counterDataPrefixImage;
    vector<uint8_t> counterDataScratchBufferImage;
    vector<uint8_t> configImage;
    int             maxNumRanges;
    int             curRanges;
    int             maxRangeNameLength;
    // Count of sessions.
    int             iterations;

    // Initialize fields, with env var overrides.
    CtxProfilerData() : curRanges(), maxRangeNameLength(64), iterations()
    {
        char *pEnvVar = getenv("INJECTION_KERNEL_COUNT");
        if (pEnvVar != NULL)
        {
            int value = atoi(pEnvVar);
            if (value < 1)
            {
                cerr << "Read " << value << " kernels from INJECTION_KERNEL_COUNT, but must be >= 1; defaulting to 10." << endl;
                value = 10;
            }
            maxNumRanges = value;
        }
        else
        {
            maxNumRanges = 10;
        }
    };
};

// Track per-context profiler API data in a shared map.
mutex ctxDataMutex;
unordered_map<CUcontext, CtxProfilerData> contextData;

// List of metrics to collect.
vector<string> metricNames;

// Initialize state.
void
InitializeState()
{
    static int profilerInitialized = 0;

    if (profilerInitialized == 0)
    {
        // CUPTI Profiler API initialization
        CUpti_Profiler_Initialize_Params profilerInitializeParams = { CUpti_Profiler_Initialize_Params_STRUCT_SIZE };
        CUPTI_API_CALL(cuptiProfilerInitialize(&profilerInitializeParams));

        // NVPW required initialization
        NVPW_InitializeHost_Params initializeHostParams = { NVPW_InitializeHost_Params_STRUCT_SIZE };
        NVPW_API_CALL(NVPW_InitializeHost(&initializeHostParams));

        profilerInitialized = 1;
    }
}

// Initialize profiler for a context.
void
InitializeContextData(
    CtxProfilerData &contextData)
{
    InitializeState();

    // Get size of counterAvailabilityImage - in first pass, GetCounterAvailability return size needed for data.
    CUpti_Profiler_GetCounterAvailability_Params getCounterAvailabilityParams = { CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE };
    getCounterAvailabilityParams.ctx = contextData.ctx;
    CUPTI_API_CALL(cuptiProfilerGetCounterAvailability(&getCounterAvailabilityParams));

    // Allocate sized counterAvailabilityImage.
    contextData.counterAvailabilityImage.resize(getCounterAvailabilityParams.counterAvailabilityImageSize);

    // Initialize counterAvailabilityImage.
    getCounterAvailabilityParams.pCounterAvailabilityImage = contextData.counterAvailabilityImage.data();
    CUPTI_API_CALL(cuptiProfilerGetCounterAvailability(&getCounterAvailabilityParams));

    // Fill in configImage - can be run on host or target.
    if (!GetConfigImage(contextData.deviceProp.name, metricNames, contextData.configImage, contextData.counterAvailabilityImage.data()))
    {
        cerr << "Failed to create configImage for context " << contextData.ctx << endl;
        exit(EXIT_FAILURE);
    }

    // Fill in counterDataPrefixImage - can be run on host or target.
    if (!GetCounterDataPrefixImage(contextData.deviceProp.name, metricNames, contextData.counterDataPrefixImage, contextData.counterAvailabilityImage.data()))
    {
        cerr << "Failed to create counterDataPrefixImage for context " << contextData.ctx << endl;
        exit(EXIT_FAILURE);
    }

    // Record counterDataPrefixImage info and other options for sizing the counterDataImage.
    contextData.counterDataImageOptions.pCounterDataPrefix = contextData.counterDataPrefixImage.data();
    contextData.counterDataImageOptions.counterDataPrefixSize = contextData.counterDataPrefixImage.size();
    contextData.counterDataImageOptions.maxNumRanges = contextData.maxNumRanges;
    contextData.counterDataImageOptions.maxNumRangeTreeNodes = contextData.maxNumRanges;
    contextData.counterDataImageOptions.maxRangeNameLength = contextData.maxRangeNameLength;

    // Calculate size of counterDataImage based on counterDataPrefixImage and options.
    CUpti_Profiler_CounterDataImage_CalculateSize_Params calculateSizeParams = { CUpti_Profiler_CounterDataImage_CalculateSize_Params_STRUCT_SIZE };
    calculateSizeParams.pOptions = &(contextData.counterDataImageOptions);
    calculateSizeParams.sizeofCounterDataImageOptions = CUpti_Profiler_CounterDataImageOptions_STRUCT_SIZE;
    CUPTI_API_CALL(cuptiProfilerCounterDataImageCalculateSize(&calculateSizeParams));
    // Create counterDataImage.
    contextData.counterDataImage.resize(calculateSizeParams.counterDataImageSize);

    // Initialize counterDataImage inside StartSession.
    CUpti_Profiler_CounterDataImage_Initialize_Params initializeParams = { CUpti_Profiler_CounterDataImage_Initialize_Params_STRUCT_SIZE };
    initializeParams.pOptions = &(contextData.counterDataImageOptions);
    initializeParams.sizeofCounterDataImageOptions = CUpti_Profiler_CounterDataImageOptions_STRUCT_SIZE;
    initializeParams.counterDataImageSize = contextData.counterDataImage.size();
    initializeParams.pCounterDataImage = contextData.counterDataImage.data();
    CUPTI_API_CALL(cuptiProfilerCounterDataImageInitialize(&initializeParams));

    // Calculate scratchBuffer size based on counterDataImage size and counterDataImage.
    CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params scratchBufferSizeParams = { CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params_STRUCT_SIZE };
    scratchBufferSizeParams.counterDataImageSize = contextData.counterDataImage.size();
    scratchBufferSizeParams.pCounterDataImage = contextData.counterDataImage.data();
    CUPTI_API_CALL(cuptiProfilerCounterDataImageCalculateScratchBufferSize(&scratchBufferSizeParams));
    // Create counterDataScratchBuffer
    contextData.counterDataScratchBufferImage.resize(scratchBufferSizeParams.counterDataScratchBufferSize);

    // Initialize counterDataScratchBuffer.
    CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params initScratchBufferParams = { CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params_STRUCT_SIZE };
    initScratchBufferParams.counterDataImageSize = contextData.counterDataImage.size();
    initScratchBufferParams.pCounterDataImage = contextData.counterDataImage.data();
    initScratchBufferParams.counterDataScratchBufferSize = contextData.counterDataScratchBufferImage.size();;
    initScratchBufferParams.pCounterDataScratchBuffer = contextData.counterDataScratchBufferImage.data();
    CUPTI_API_CALL(cuptiProfilerCounterDataImageInitializeScratchBuffer(&initScratchBufferParams));

}

// Start a session.
void
StartSession(
    CtxProfilerData &contextData)
{
    CUpti_Profiler_BeginSession_Params beginSessionParams = { CUpti_Profiler_BeginSession_Params_STRUCT_SIZE };
    beginSessionParams.counterDataImageSize = contextData.counterDataImage.size();
    beginSessionParams.pCounterDataImage = contextData.counterDataImage.data();
    beginSessionParams.counterDataScratchBufferSize = contextData.counterDataScratchBufferImage.size();
    beginSessionParams.pCounterDataScratchBuffer = contextData.counterDataScratchBufferImage.data();
    beginSessionParams.ctx = contextData.ctx;
    beginSessionParams.maxLaunchesPerPass = contextData.maxNumRanges;
    beginSessionParams.maxRangesPerPass = contextData.maxNumRanges;
    beginSessionParams.pPriv = NULL;
    beginSessionParams.range = CUPTI_AutoRange;
    beginSessionParams.replayMode = CUPTI_KernelReplay;
    CUPTI_API_CALL(cuptiProfilerBeginSession(&beginSessionParams));

    CUpti_Profiler_SetConfig_Params setConfigParams = { CUpti_Profiler_SetConfig_Params_STRUCT_SIZE };
    setConfigParams.pConfig = contextData.configImage.data();
    setConfigParams.configSize = contextData.configImage.size();
    // Only set for Application Replay mode
    setConfigParams.passIndex = 0;
    setConfigParams.minNestingLevel = 1;
    setConfigParams.numNestingLevels = 1;
    setConfigParams.targetNestingLevel = 1;
    CUPTI_API_CALL(cuptiProfilerSetConfig(&setConfigParams));

    CUpti_Profiler_EnableProfiling_Params enableProfilingParams = { CUpti_Profiler_EnableProfiling_Params_STRUCT_SIZE };
    enableProfilingParams.ctx = contextData.ctx;
    CUPTI_API_CALL(cuptiProfilerEnableProfiling(&enableProfilingParams));

    contextData.iterations++;
}

// Print session data
static void
PrintData(
    CtxProfilerData &contextData)
{
    cout << endl << "Context " << contextData.ctx << ", device " << contextData.deviceId << " (" << contextData.deviceProp.name << ") session " << contextData.iterations << ":" << endl;
    PrintMetricValues(contextData.deviceProp.name, contextData.counterDataImage, metricNames, contextData.counterAvailabilityImage.data());
}

// End a session during execution
void
EndSession(
    CtxProfilerData &contextData)
{
    CUpti_Profiler_DisableProfiling_Params disableProfilingParams = { CUpti_Profiler_DisableProfiling_Params_STRUCT_SIZE };
    disableProfilingParams.ctx = contextData.ctx;
    CUPTI_API_CALL(cuptiProfilerDisableProfiling(&disableProfilingParams));

    CUpti_Profiler_UnsetConfig_Params unsetConfigParams = { CUpti_Profiler_UnsetConfig_Params_STRUCT_SIZE };
    unsetConfigParams.ctx = contextData.ctx;
    CUPTI_API_CALL(cuptiProfilerUnsetConfig(&unsetConfigParams));

    CUpti_Profiler_EndSession_Params endSessionParams = { CUpti_Profiler_EndSession_Params_STRUCT_SIZE };
    endSessionParams.ctx = contextData.ctx;
    CUPTI_API_CALL(cuptiProfilerEndSession(&endSessionParams));

    PrintData(contextData);

    // Clear counterDataImage (otherwise it maintains previous records when it is reused)
    CUpti_Profiler_CounterDataImage_Initialize_Params initializeParams = { CUpti_Profiler_CounterDataImage_Initialize_Params_STRUCT_SIZE };
    initializeParams.pOptions = &(contextData.counterDataImageOptions);
    initializeParams.sizeofCounterDataImageOptions = CUpti_Profiler_CounterDataImageOptions_STRUCT_SIZE;
    initializeParams.counterDataImageSize = contextData.counterDataImage.size();
    initializeParams.pCounterDataImage = contextData.counterDataImage.data();
    CUPTI_API_CALL(cuptiProfilerCounterDataImageInitialize(&initializeParams));
}

// ---------------------------------------------------------------------------
// DEPO kernel counting. The launch callback is on the hot path of every CUDA
// launch, so it only touches atomics (no mutex, no file I/O unless a flush is due).
//   kernels_count.<pid>                total launches of this process
//   kernels_gpu_<domain-bus-dev>.<pid> launches per GPU, keyed by PCI bus ID
//                                      (lowercase hex, ':' replaced by '-')
// Files are written to <name>.tmp and rename()d over the final name, so a reader
// never sees a truncated file.
// ---------------------------------------------------------------------------
static const int kMaxDevices = 64;
static std::atomic<unsigned long long> globalCounter(0);
static std::atomic<unsigned long long> perDeviceCounts[kMaxDevices];
// Per CUDA ordinal PCI key; written under ctxDataMutex at context creation.
static string deviceBusKey[kMaxDevices];
static std::atomic<bool> deviceKeyKnown[kMaxDevices];
// CUcontext -> CUDA ordinal (guarded by ctxDataMutex); also needed for contexts the profiler cannot handle.
static unordered_map<CUcontext, int> ctxDevice;

// Flush control.
static std::atomic<long long> lastFlushNs(0);
static long long flushIntervalNs = 50LL * 1000 * 1000;
static unsigned long long flushEveryKernels = 0; // 0 = disabled (INJECTION_KERNEL_COUNT)
static mutex flushMutex;

static long long
NowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void
ReadFlushConfig()
{
    const char *ms = getenv("INJECTION_FLUSH_MS");
    if (ms != NULL)
    {
        long v = atol(ms);
        if (v >= 0)
        {
            flushIntervalNs = static_cast<long long>(v) * 1000LL * 1000LL;
        }
    }
    const char *n = getenv("INJECTION_KERNEL_COUNT");
    if (n != NULL)
    {
        long v = atol(n);
        if (v >= 1)
        {
            flushEveryKernels = static_cast<unsigned long long>(v);
        }
    }
}

static pid_t
DepoCounterPid()
{
    static const pid_t pid = getpid();
    return pid;
}

// One file per process (several vLLM workers otherwise overwrite each other), written atomically.
static void
WriteCounterFileAtomic(const std::string &name, unsigned long long value)
{
    const std::string tmp = name + ".tmp";
    FILE *f = fopen(tmp.c_str(), "w");
    if (f == NULL)
    {
        return;
    }
    const int ok = fprintf(f, "%llu", value);
    const int cl = fclose(f);
    if (ok < 0 || cl != 0)
    {
        remove(tmp.c_str());
        return;
    }
    if (rename(tmp.c_str(), name.c_str()) != 0)
    {
        remove(tmp.c_str());
    }
}

// Write all counter files. Caller must hold flushMutex.
static void
FlushCounterFiles()
{
    const std::string pid = std::to_string(DepoCounterPid());
    WriteCounterFileAtomic(std::string("kernels_count.") + pid, globalCounter.load(std::memory_order_relaxed));
    for (int i = 0; i < kMaxDevices; ++i)
    {
        if (!deviceKeyKnown[i].load(std::memory_order_acquire))
        {
            continue;
        }
        const unsigned long long c = perDeviceCounts[i].load(std::memory_order_relaxed);
        if (c == 0ULL)
        {
            continue;
        }
        std::string key = deviceBusKey[i];
        std::replace(key.begin(), key.end(), ':', '-');
        WriteCounterFileAtomic(std::string("kernels_gpu_") + key + "." + pid, c);
    }
}

// Never blocks the launching thread: if another thread is flushing, skip.
static void
MaybeFlush(unsigned long long total)
{
    const long long now = NowNs();
    bool due = (now - lastFlushNs.load(std::memory_order_relaxed)) >= flushIntervalNs;
    if (!due && flushEveryKernels > 0 && (total % flushEveryKernels) == 0ULL)
    {
        due = true;
    }
    if (!due)
    {
        return;
    }
    if (!flushMutex.try_lock())
    {
        return;
    }
    std::lock_guard<mutex> guard(flushMutex, std::adopt_lock);
    lastFlushNs.store(now, std::memory_order_relaxed);
    FlushCounterFiles();
}

// Resolve the CUDA ordinal of a context; -1 if unknown. Thread-local cache avoids the mutex.
static int
DeviceOrdinalForContext(CUcontext ctx)
{
    static thread_local CUcontext cachedCtx = NULL;
    static thread_local int cachedDev = -1;
    if (ctx != NULL && ctx == cachedCtx)
    {
        return cachedDev;
    }
    int dev = -1;
    {
        std::lock_guard<mutex> lock(ctxDataMutex);
        auto it = ctxDevice.find(ctx);
        if (it != ctxDevice.end())
        {
            dev = it->second;
        }
    }
    if (dev >= 0)
    {
        cachedCtx = ctx;
        cachedDev = dev;
    }
    return dev;
}

// ---------------------------------------------------------------------------
// CUDA Graph counting (only when INJECTION_COUNT_GRAPHS=1; otherwise no graph
// callback is even enabled, so the default kernel count costs nothing extra).
// A graph replay is one cuGraphLaunch call, and the kernels inside it never go
// through cuLaunchKernel. So at instantiation we count the graph's kernel nodes
// (child graphs included) once, and each cuGraphLaunch adds that number.
// Kernels launched during stream capture are still counted by the launch hook
// above; that happens once at start-up (vLLM captures before generation).
// ---------------------------------------------------------------------------
static bool countGraphs = false;
static mutex graphMutex;
static unordered_map<CUgraphExec, unsigned long long> graphKernelNodes; // guarded by graphMutex
static std::atomic<unsigned long long> graphLaunches(0);
static std::atomic<unsigned long long> graphKernelsCounted(0);

// Layouts follow CUPTI's generated_cuda_meta.h (not included: it needs internal CUDA defines).
// The instantiate variants (v1, _v2, WithFlags, WithParams[_ptsz]) all start with these two
// members; the exec-update variants with (hGraphExec, hGraph); the launch variants with (hGraphExec, hStream).
struct GraphInstantiateParamsPrefix
{
    CUgraphExec *phGraphExec;
    CUgraph      hGraph;
};
struct GraphExecParamsPrefix
{
    CUgraphExec hGraphExec;
    CUgraph     hGraph;
};
struct GraphLaunchParamsPrefix
{
    CUgraphExec hGraphExec;
    CUstream    hStream;
};

static unsigned long long
CountKernelNodes(CUgraph graph, int depth)
{
    if (graph == NULL || depth > 8)
    {
        return 0ULL;
    }
    size_t numNodes = 0;
    if (cuGraphGetNodes(graph, NULL, &numNodes) != CUDA_SUCCESS || numNodes == 0)
    {
        return 0ULL;
    }
    vector<CUgraphNode> nodes(numNodes);
    if (cuGraphGetNodes(graph, nodes.data(), &numNodes) != CUDA_SUCCESS)
    {
        return 0ULL;
    }
    unsigned long long kernels = 0ULL;
    for (size_t i = 0; i < numNodes; ++i)
    {
        CUgraphNodeType type;
        if (cuGraphNodeGetType(nodes[i], &type) != CUDA_SUCCESS)
        {
            continue;
        }
        if (type == CU_GRAPH_NODE_TYPE_KERNEL)
        {
            ++kernels;
        }
        else if (type == CU_GRAPH_NODE_TYPE_GRAPH)
        {
            CUgraph child = NULL;
            if (cuGraphChildGraphNodeGetGraph(nodes[i], &child) == CUDA_SUCCESS)
            {
                kernels += CountKernelNodes(child, depth + 1);
            }
        }
    }
    return kernels;
}

static bool
DriverCallSucceeded(CUpti_CallbackData const *pData)
{
    return pData->functionReturnValue == NULL
        || *static_cast<CUresult const *>(pData->functionReturnValue) == CUDA_SUCCESS;
}

static void
HandleGraphCallback(CUpti_CallbackId callbackId, CUpti_CallbackData const *pData)
{
    switch (callbackId)
    {
        case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate:
        case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2:
        case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags:
        case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams:
        case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz:
        {
            if (pData->callbackSite != CUPTI_API_EXIT || !DriverCallSucceeded(pData))
            {
                return;
            }
            const GraphInstantiateParamsPrefix *p = static_cast<const GraphInstantiateParamsPrefix *>(pData->functionParams);
            if (p == NULL || p->phGraphExec == NULL)
            {
                return;
            }
            const unsigned long long n = CountKernelNodes(p->hGraph, 0);
            std::lock_guard<mutex> lock(graphMutex);
            graphKernelNodes[*p->phGraphExec] = n;
            return;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate:
        case CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2:
        {
            if (pData->callbackSite != CUPTI_API_EXIT || !DriverCallSucceeded(pData))
            {
                return;
            }
            const GraphExecParamsPrefix *p = static_cast<const GraphExecParamsPrefix *>(pData->functionParams);
            if (p == NULL)
            {
                return;
            }
            const unsigned long long n = CountKernelNodes(p->hGraph, 0);
            std::lock_guard<mutex> lock(graphMutex);
            graphKernelNodes[p->hGraphExec] = n;
            return;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy:
        {
            if (pData->callbackSite != CUPTI_API_ENTER)
            {
                return;
            }
            const GraphExecParamsPrefix *p = static_cast<const GraphExecParamsPrefix *>(pData->functionParams);
            if (p == NULL)
            {
                return;
            }
            std::lock_guard<mutex> lock(graphMutex);
            graphKernelNodes.erase(p->hGraphExec);
            return;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:
        case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz:
        {
            if (pData->callbackSite != CUPTI_API_ENTER)
            {
                return;
            }
            const GraphLaunchParamsPrefix *p = static_cast<const GraphLaunchParamsPrefix *>(pData->functionParams);
            // An unknown exec (e.g. instantiated before the injection loaded) counts as one launch.
            unsigned long long n = 1ULL;
            if (p != NULL)
            {
                std::lock_guard<mutex> lock(graphMutex);
                auto it = graphKernelNodes.find(p->hGraphExec);
                if (it != graphKernelNodes.end() && it->second > 0ULL)
                {
                    n = it->second;
                }
            }
            graphLaunches.fetch_add(1, std::memory_order_relaxed);
            graphKernelsCounted.fetch_add(n, std::memory_order_relaxed);
            const unsigned long long total = globalCounter.fetch_add(n, std::memory_order_relaxed) + n;
            const int dev = DeviceOrdinalForContext(pData->context);
            if (dev >= 0 && dev < kMaxDevices)
            {
                perDeviceCounts[dev].fetch_add(n, std::memory_order_relaxed);
            }
            MaybeFlush(total);
            return;
        }
        default:
            return;
    }
}

// Clean up at end of execution
static void
EndExecution()
{
    CUPTI_API_CALL(cuptiGetLastError());
    {
        std::lock_guard<mutex> lock(ctxDataMutex);
        for (auto itr = contextData.begin(); itr != contextData.end(); ++itr)
        {
            CtxProfilerData &data = itr->second;

            if (data.curRanges > 0)
            {
                PrintData(data);
                data.curRanges = 0;
            }
        }
    }
    {
        std::lock_guard<mutex> lock(flushMutex);
        FlushCounterFiles();
    }
    cout << "[DEBUG] total kernels counted: " << globalCounter.load() << "." << std::endl;
    if (countGraphs)
    {
        cout << "[DEBUG] CUDA Graph launches: " << graphLaunches.load() << ", kernels counted from graphs: "
             << graphKernelsCounted.load() << "." << std::endl;
    }
}

// Callback handler
void
ProfilerCallbackHandler(
    void *pUserData,
    CUpti_CallbackDomain domain,
    CUpti_CallbackId callbackId,
    void const *pCallbackData)
{
    static int initialized = 0;

    CUptiResult res;
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API)
    {
        if (countGraphs
            && callbackId != CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel
            && callbackId != CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz)
        {
            HandleGraphCallback(callbackId, static_cast<CUpti_CallbackData const *>(pCallbackData));
        }
        // For a driver call to launch a kernel (count on entry only):
        if (callbackId == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel
            || callbackId == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz
            || callbackId == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx
            || callbackId == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz
            || callbackId == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel
            || callbackId == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz)
        {
            CUpti_CallbackData const *pData = static_cast<CUpti_CallbackData const *>(pCallbackData);
            CUcontext ctx = pData->context;

            if (pData->callbackSite == CUPTI_API_ENTER)
            {
                const unsigned long long total = globalCounter.fetch_add(1, std::memory_order_relaxed) + 1;
                const int dev = DeviceOrdinalForContext(ctx);
                if (dev >= 0 && dev < kMaxDevices)
                {
                    perDeviceCounts[dev].fetch_add(1, std::memory_order_relaxed);
                }
                MaybeFlush(total);
                // // Check for this context in the configured contexts
                // // If not configured, it isn't compatible with profiling
                // ctxDataMutex.lock();
                // if (contextData.count(ctx) > 0)
                // {
                //     // If at maximum number of ranges, end session and reset
                //     if (contextData[ctx].curRanges == contextData[ctx].maxNumRanges)
                //     {
                //         EndSession(contextData[ctx]);
                //         contextData[ctx].curRanges = 0;
                //     }

                //     // If no currently enabled session on this context, start one
                //     if (contextData[ctx].curRanges == 0)
                // {
                //         InitializeContextData(contextData[ctx]);
                //         StartSession(contextData[ctx]);
                // }

                //                     // Increment curRanges
                //     contextData[ctx].curRanges++;
                // }
                // ctxDataMutex.unlock();
            }
        }
    }
    else if (domain == CUPTI_CB_DOMAIN_RESOURCE)
    {
        // When a context is created, check to see whether the device is compatible with the Profiler API
        if (callbackId == CUPTI_CBID_RESOURCE_CONTEXT_CREATED)
        {
            CUpti_ResourceData const *pResourceData = static_cast<CUpti_ResourceData const *>(pCallbackData);
            CUcontext ctx = pResourceData->context;

            // Configure handler for new context under lock
            CtxProfilerData data = { };

            data.ctx = ctx;

            RUNTIME_API_CALL(cudaGetDevice(&(data.deviceId)));

            RUNTIME_API_CALL(cudaGetDeviceProperties(&(data.deviceProp), data.deviceId));

            // Initialize profiler API and test device compatibility
            InitializeState();
            CUpti_Profiler_DeviceSupported_Params params = { CUpti_Profiler_DeviceSupported_Params_STRUCT_SIZE };
            params.cuDevice = data.deviceId;
            params.api = CUPTI_PROFILER_RANGE_PROFILING;
            CUPTI_API_CALL(cuptiProfilerDeviceSupported(&params));

            // If valid for profiling, set up profiler and save to shared structure
            std::unique_lock<mutex> ctxLock(ctxDataMutex);

            // Record CUDA ordinal and PCI bus ID key for DEPO per-GPU kernel counts (independent of profiler support).
            ctxDevice[ctx] = data.deviceId;
            if (data.deviceId >= 0 && data.deviceId < kMaxDevices)
            {
                char keyBuf[32];
                snprintf(keyBuf, sizeof(keyBuf), "%04x:%02x:%02x",
                         static_cast<unsigned>(data.deviceProp.pciDomainID),
                         static_cast<unsigned>(data.deviceProp.pciBusID),
                         static_cast<unsigned>(data.deviceProp.pciDeviceID));
                deviceBusKey[data.deviceId] = keyBuf;
                deviceKeyKnown[data.deviceId].store(true, std::memory_order_release);
            }

            if (params.isSupported == CUPTI_PROFILER_CONFIGURATION_SUPPORTED)
            {
                // Update shared structures
                contextData[ctx] = data;
                InitializeContextData(contextData[ctx]);
            }
            else
            {
                if (contextData.count(ctx))
                {
                    // Update shared structures
                    contextData.erase(ctx);
                }

                cerr << "libinjection: Unable to profile context on device " << data.deviceId << endl;

                if (params.architecture == CUPTI_PROFILER_CONFIGURATION_UNSUPPORTED)
                {
                    cerr << "\tdevice architecture is not supported" << endl;
                }

                if (params.sli == CUPTI_PROFILER_CONFIGURATION_UNSUPPORTED)
                {
                    cerr << "\tdevice sli configuration is not supported" << endl;
                }

                if (params.vGpu == CUPTI_PROFILER_CONFIGURATION_UNSUPPORTED)
                {
                    cerr << "\tdevice vgpu configuration is not supported" << endl;
                }
                else if (params.vGpu == CUPTI_PROFILER_CONFIGURATION_DISABLED)
                {
                    cerr << "\tdevice vgpu configuration disabled profiling support" << endl;
                }

                if (params.confidentialCompute == CUPTI_PROFILER_CONFIGURATION_UNSUPPORTED)
                {
                    cerr << "\tdevice confidential compute configuration is not supported" << endl;
                }

                if (params.cmp == CUPTI_PROFILER_CONFIGURATION_UNSUPPORTED)
                {
                    ::std::cerr << "\tNVIDIA Crypto Mining Processors (CMP) are not supported" << ::std::endl;
                }

                if (params.wsl == CUPTI_PROFILER_CONFIGURATION_UNSUPPORTED)
                {
                    ::std::cerr << "\tWSL is not supported" << ::std::endl;
            }
            }
            ctxLock.unlock();
        }
    }

    return;
}

// Register callbacks for several points in target application execution
void
RegisterCallbacks()
{
    // One subscriber is used to register multiple callback domains
    CUpti_SubscriberHandle subscriber;
    CUPTI_API_CALL(cuptiSubscribe(&subscriber, (CUpti_CallbackFunc)ProfilerCallbackHandler, NULL));
    // Runtime callback domain is needed for kernel launch callbacks
    CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel));
    CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz));
    CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx));
    CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz));
    CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel));
    CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz));
    if (countGraphs)
    {
        const CUpti_CallbackId graphCbids[] = {
            CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate,
            CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2,
            CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags,
            CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams,
            CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz,
            CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate,
            CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2,
            CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy,
            CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
            CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
        };
        for (CUpti_CallbackId cbid : graphCbids)
        {
            CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, cbid));
        }
        cout << "libinjection: counting kernel nodes of CUDA Graph launches (INJECTION_COUNT_GRAPHS=1)" << endl;
    }
    // Resource callback domain is needed for context creation callbacks
    CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED));

    // Register callback for application exit
    atexit(EndExecution);
}

static bool injectionInitialized = false;

// InitializeInjection will be called by the driver when the tool is loaded
// by CUDA_INJECTION64_PATH
extern "C" DLLEXPORT int
InitializeInjection()
{
    if (injectionInitialized == false)
    {
        injectionInitialized = true;

        ReadFlushConfig();
        {
            const char *g = getenv("INJECTION_COUNT_GRAPHS");
            countGraphs = (g != NULL && atoi(g) != 0);
        }
        lastFlushNs.store(NowNs(), std::memory_order_relaxed);

        // Read in optional list of metrics to gather
        char *pMetricEnv = getenv("INJECTION_METRICS");
        if (pMetricEnv != NULL)
        {
            char * tok = strtok(pMetricEnv, " ;,");
            do
            {
                cout << "Requesting metric '" << tok << "'" << endl;
                metricNames.push_back(string(tok));
                tok = strtok(NULL, " ;,");
            } while (tok != NULL);
        }
        else
        {
            metricNames.push_back("sm__cycles_elapsed.avg");
            metricNames.push_back("smsp__sass_thread_inst_executed_op_dadd_pred_on.avg");
            metricNames.push_back("smsp__sass_thread_inst_executed_op_dfma_pred_on.avg");
        }

        // Subscribe to some callbacks
        RegisterCallbacks();
    }
    return 1;
}
