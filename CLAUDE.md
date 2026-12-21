# SPLiT: rules for coding agents

C++17 tools that measure and cap power while an application runs (Intel CPU, NVIDIA GPU, Intel XPU).
StEP (`apps/StEP`) runs the application once per cap and reports the best one (static profiling).
DEPO (`apps/DEPO`) searches for the cap online, while the application runs, then holds it.

This repository is **public**: no server names, usernames, IPs or unpublished results, anywhere.

## Map

- `apps/DEPO/dynamic_energy_performance_optimizer.cpp`: CLI flags, device and work-counter setup
- `lib/eco/src/eco.cpp`: `Eco` loop (start trigger, reference window, search, exec phase, signals)
- `lib/eco/include/algorithms/`: linear, golden-section, polynomial search (headers only)
- `lib/eco/include/optimization_criterion.hpp`: target metrics and the performance-loss limit
- `lib/eco/{include,src}/devices/`: `Device` interface; Intel, CUDA, multi-CUDA, XPU backends
- `lib/eco/include/devices/kernel_counter.hpp`: reads the work-counter files
- `profiling_injection/injection_2.cpp`: CUPTI injection that counts kernel and graph launches
- `profiling_injection/token_counter/`: vLLM generated-token counter (Python, no CUPTI)
- `config.yaml`, `configs/llm_vllm.yaml`, `lib/eco/src/params_config.cpp`: configuration
- `lib/eco/include/logging/log.hpp`: `<prefix>_experiment_<epoch>/` result folders and CSVs

## Build and test

CPU-only, no GPU or root needed. Run from the repo root. Needs cmake >= 3.17, g++, git, make, Python 3,
`libboost-all-dev libyaml-cpp-dev libspdlog-dev`, and network access (CMake clones pcm and gnuplot-iostream).

```bash
cmake -S . -B build -DWITH_CUDA=OFF -DWITH_XPU=OFF
cmake --build build -j"$(nproc)" --target DEPO StEP test_optimization_criterion \
      test_search_algorithms test_counter_drop test_kernel_counter_files
ctest --test-dir build --output-on-failure     # 5 tests, including the Python token counter
```

A build without `--target` also runs `make` inside `minibenchmarks/openmp/`, in the source tree.

CUDA (the default; needs the CUDA Toolkit and NVML, add `-DCUDAToolkit_ROOT=/path` if non-standard):

```bash
cmake -S . -B build-cuda -DWITH_CUDA=ON && cmake --build build-cuda -j"$(nproc)" --target DEPO StEP
```

Injection library (needs nvcc and CUPTI; set `CUDA_INSTALL_PATH` if not `/usr/local/cuda`):

```bash
cd profiling_injection && ./build.sh     # also writes this directory to /tmp/depo_gpu_path
```

DEPO `--gpu` refuses to start without `/tmp/depo_gpu_path`, in every `--perf-counter` mode.

## Conventions

- New behaviour is opt-in and off by default. Add it to `config.yaml`, `configs/llm_vllm.yaml`,
  `ParamsConfig`, `README.md`, and `CHANGELOG.md` under `[Unreleased]`.
- New YAML keys are optional: read them under `if (config["key"])` and give the member a default.
- A new DEPO flag that takes a value must also be listed in `findAppStart()`, or parsing breaks.
- Caps are micro-watts (micro-MHz in clock-cap mode) in 64-bit types. Do not narrow to `int`.
- Tests use `tests/fake_device.hpp` and must not need a GPU, RAPL or root. Register them in `CMakeLists.txt`.
- Keep diffs small and surgical. Format touched code per `.clang-format`; do not reformat whole files.
- Ported commits keep their original authors.

### Adding a config key

```yaml
# config.yaml and configs/llm_vllm.yaml
clockSearchMaxMHz: 0       # clock-cap mode: highest clock any search may pick (MHz); 0 = sustained clock, ...
```

```cpp
// lib/eco/include/params_config.hpp
int clockSearchMaxMHz_ {0}; // clock-cap mode: highest clock any search may pick; 0 = the sustained clock ...

// lib/eco/src/params_config.cpp, loadConfig()
if (config["clockSearchMaxMHz"])
{
    clockSearchMaxMHz_ = config["clockSearchMaxMHz"].as<int>();
}
```

If users should see it at startup, print it in `printConfigExplained()`.

## Traps

- `power_log.csv` mixes periodic samples (every `msPause`, 100 ms) with one summary row per reference
  or search window. Separate them before averaging or summing.
- In clock-cap mode the `P_cap[W]` column holds MHz, and `...InWatts()` device methods mean MHz.
- `--perf-counter kernels` (default) does not see CUDA Graph launches. Use `tokens` for vLLM.
- In `tokens` mode the reference window skips 0-token (prefill) slices; candidate, exec and pair-check
  windows do not.
- The application's stdout goes to `redirected.txt` (search) or `EP_stdout.txt` (`--no-tuning`), in the
  working directory. stderr is not redirected.
- DEPO reads `config.yaml` only from its working directory. To use the vLLM profile, copy it over.
- Power and clock caps need root. Caps are restored at normal exit and on SIGINT/SIGTERM; `SIGKILL` or a
  crash can leave them set.

## Boundaries

- Ask before changing any default or existing behaviour.
- Never commit binaries, build directories, logs or experiment results.
- Never put server details or unpublished results in code, docs, commit messages or PRs.
