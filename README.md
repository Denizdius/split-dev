# Anotation

This is an open source work-in-progress repository collecting a set of software tools for power monitoring and controlling in HPC systems.
Some features might change in the future, some features might be removed when part of the technology used here become deprecated.

# SPLiT

Welcome to Software Power Limiting Tools repository - an open source collection of tools designed
for supporting energy-aware high-performance computing.
So far the repository includes backends for Intel CPUs, NVIDIA GPUs, and Intel XPUs. See the
[hardware support matrix](docs/hardware-support.md) for build modes and validation notes.

The project version is defined by CMake. Releases use Semantic Versioning and are tagged as
`vMAJOR.MINOR.PATCH` (for example, `v0.1.0`). Until the first stable release, the `0.x.y` series
may include breaking changes.

## The tools available at the moment:
1. Static Energy Profiler (StEP) `./build/StEP`
2. Dynamic Energy-Performance Optimizer `./build/DEPO`

### Static Energy Profiler (StEP)
This tool is designed for static exploration of the energy characteristic of the given Device.
The device types supported at the moment are:
- Intel CPU
- Intel XPU (Ponte Vecchio)
- NVIDIA GPU

The tool is designed for automatic examination of power limits impact on energy consumption and performance
of application executed on examined device.
Basically, the tool automates the subsequent execution of the application with different power caps (limits)
and as a result produces the report of the best power cap with respect to 3 predefined target optimization metrics.
Since Intel CPUs don't have clear minimal power limit value the tool it is exploring the power limits range between
the idle consumption power limit level (measured prior to application execution) and default power cap value
(usually the same as maximal available power limit value). The power limits are examined with Linear Search method,
starting from the highest value, with decrement defined percentage-wise by the user in the `config.yaml` file.

The details of the tool for CPU might be found in the paper:

>Krzywaniak, A., Czarnul, P., & Proficz, J. (2019).
>
>*Extended investigation of performance-energy trade-offs under power capping in HPC environments.*
>
>https://doi.org/10.1109/hpcs48598.2019.9188149

For GPU the power limits are explored between max and min value (which are defined by NVIDIA and available to obtain
via NVML API). The power decrement is fixed for 5W.

The details of the tool for GPU might be found in the paper:
>Krzywaniak, A., Czarnul, P., & Proficz, J. (2022).
>
>*GPU Power Capping for Energy-Performance Trade-Offs in Training of Deep Convolutional Neural Networks for Image Recognition.*
>
>https://doi.org/10.1007/978-3-031-08751-6_48


### Dynamic Energy-Performance Optimizer (DEPO)
This tool is designed for dynamic exploration and selection of the power cap according to selected target optimization metric. The tool shall be launched with the application for which the energy and performance
shall be optimized by adjusting the power cap value with respect to the selected target metric.
The tool is able to perform the search with Linear Search Algorithm or with Golden Section Search Algorithm.
The details of the tool for CPU may be found in the paper:

>Krzywaniak, A., Czarnul, P., & Proficz, J. (2022).
>
>*DEPO: A dynamic energy‐performance optimizer tool for automatic power capping for energy efficient high‐performance computing. SOFTWARE-PRACTICE & EXPERIENCE, 52, 2598-2634.*
>
>https://doi.org/10.1002/spe.3139


The details of the tool for GPU may be found in the paper:

>Adam Krzywaniak, Paweł Czarnul, Jerzy Proficz (2023)
>
> *Dynamic GPU power capping with online performance tracing for energy efficient GPU computing using DEPO tool, Future Generation Computer Systems, Volume 145, 2023, Pages 396-414, ISSN 0167-739X.*
>
>https://doi.org/10.1016/j.future.2023.03.041.


# Build and usage
It is recommended to create a build directory.
```
mkdir build
cd build
cmake ..
make
```

### Building without a GPU backend
To build the CPU tools without requiring CUDA, configure with both GPU backends disabled:

```bash
cmake -DWITH_CUDA=OFF -DWITH_XPU=OFF ..
```

This keeps the Intel CPU tools, including StEP and DEPO, and omits GPU support.

### Building for NVIDIA CUDA
CUDA support is enabled by default. CMake locates the CUDA Toolkit and NVML development files;
if CUDA is installed in a non-standard location, pass its root directory:

```bash
cmake -DWITH_CUDA=ON -DCUDAToolkit_ROOT=/path/to/cuda ..
```

### Building for Intel XPU
#### Make build directory
```
mkdir build
cd build
```
#### Configure
```
cmake -DWITH_CUDA=OFF -DWITH_XPU=ON ..
```
###### If you have Level Zero installed in custom location, you can specify it with LIBZE_LOADER_PATH:

```
cmake ../ -DWITH_CUDA=OFF -DWITH_XPU=ON -DLIBZE_LOADER_PATH=<custom directory with libze_loader.so>
```

#### Testing
To test your configuration you can run unit tests (with super user priviliges):
```bash
sudo ctest -V
```
or with logging all messages to console (where log_level is: info/warn/debug/trace/err/critical)
```bash
sudo SPDLOG_LEVEL=trace ctest -V
```

# Known dependencies
```
sudo apt update && sudo apt install build-essential cmake gnuplot
sudo apt install libboost-all-dev graphviz
sudo apt install libyaml-cpp-dev
```

# Exemplary usage
Note: the power limiting feature requires root privileges in Ubuntu OS, hence below commands are executed as `sudo` user.

## StEP
`sudo ./build/apps/StEP/StEP ./minibenchmarks/openmp/fft 16384 25`


Above command shall run exemplary FFT application with StEP for CPU and produce
as a result `cpu_experiment_*` folder with `.csv` logs and visualised `.png`
power log similar to below one:

![exemplary power log step](docs/power_log_step.png)

and StEP tool results visualised as below:

![exemplary step result](docs/result_step.png)
![exemplary step result et](docs/result_step_et.png)

### Using power capping  instead of current capping for Intel XPU
By default Current capping is used for XPU. In case you want to test power capping, you need to set the `USE_AMPERES` environment variable to `0` before running the application. For example:
`sudo USE_AMPERES=0 ./build/apps/StEP/StEP <cmdline of your Intel XPU workload>`

## DEPO
`sudo ./build/apps/DEPO/DEPO --ls --en ./minibenchmarks/openmp/fft 1024 300`

Above command shall run exemplary FFT application with DEPO and produce
as a result `cpu_experiment_*` folder with `.csv` logs and visualised `.png`
power log. See details in the next section.

### DEPO configuration

One may modify the execution parameters in `config.yaml` file or with command line parameters which may be listed
with `DEPO --help`.

The parameters in the `config.yaml` file are documented in comments.

DEPO always reads `config.yaml` from its working directory (there is no option to select another file). For vLLM/LLM generation runs, copy `configs/llm_vllm.yaml` over `config.yaml` in the working directory; it differs only in `tuningStartDelaySec: 60`, which waits for the model to load before tuning.

### DEPO multi-GPU usage and implications (NVIDIA)

When using the GPU backend, DEPO accepts a single device id or a comma-separated list, for example `--gpu 0` or `--gpu 0,1`. The following behaviors apply in addition to the single-GPU case described above.

- **Single GPU (`--gpu` with one id):** One NVIDIA device is controlled; power limits and kernel-activity tracing follow the same model as in the original DEPO GPU workflow.

- **Multi-GPU without `--async`:** All listed GPUs receive the **same** enforced power limit at each tuning step (one scalar cap applied to every selected device via NVML). The CUPTI injection library writes one `kernels_count.<pid>` file per process and DEPO sums them for online performance tracing, so several worker processes do not overwrite each other.
- **Kernel counter files:** The injection library counts launches of `cuLaunchKernel`, `cuLaunchKernelEx` and `cuLaunchCooperativeKernel` (including `_ptsz` variants) with atomics and flushes atomically (write `.tmp`, then rename) every `INJECTION_FLUSH_MS` milliseconds (default 50, set by DEPO unless you set it yourself; setting `INJECTION_KERNEL_COUNT=N` adds an extra flush every N launches). It writes `kernels_count.<pid>` (process total) and `kernels_gpu_<domain>-<bus>-<dev>.<pid>` (per GPU, keyed by PCI bus ID, e.g. `kernels_gpu_0000-65-00.1234`) into the working directory. During a per-GPU search (`--async`), DEPO reads only the focused GPU's files. CUDA Graph launches (`cuGraphLaunch`) are counted only with `--perf-counter graphs`.

- **Work counter (`--perf-counter`, NVIDIA):** what DEPO divides energy by, and what `--en-perf-limit` protects.
  - `kernels` (default): kernel launches through `cuLaunchKernel*` / `cuLaunchCooperativeKernel*`. vLLM replays most of decode as CUDA Graphs (one `cuGraphLaunch` per step), and those kernels are not seen, so during generation this barely tracks real throughput.
  - `graphs`: as `kernels`, plus, for every `cuGraphLaunch`, the number of kernel nodes in that graph (counted once at `cuGraphInstantiate*`, child graphs included). DEPO sets `INJECTION_COUNT_GRAPHS=1`; without it no graph callback is enabled.
  - `tokens`: generated tokens from vLLM, with no CUPTI injection. DEPO puts `profiling_injection/token_counter` on `PYTHONPATH` and sets `DEPO_TOKEN_COUNTER=1`. Its `sitecustomize.py` wraps vLLM's `OutputProcessor.process_outputs` (the V1 front end, offline `LLM` and `vllm serve` alike) when vLLM imports it, adds up `len(new_token_ids)` of every step, and writes `tokens_count.<pid>` into DEPO's working directory every 50 ms (`DEPO_TOKEN_FLUSH_MS`). Nothing changes in the workload. A launcher can also call `depo_token_counter.install()` itself. With `--async`, every GPU is scored on the total token rate. In `tokens` mode, the reference window also skips 0-token (prefill) slices (up to a 15 s cap) so `--en-perf-limit` compares against decode throughput rather than prefill pauses.

- **Decode-only windows (`--decode-only`, or `decodeOnlyWindows: 1`; needs `--perf-counter tokens`):** off by default. Without it, only the reference window skips 0-token slices, so test windows that contain a prefill look slower than the reference.
  - Every test window then collects `msTestPhasePeriod` of slices with new tokens, like the reference. It gives up after 4 windows (at least 15 s) of 0-token time. Energy per token, EDP and EDS are scored on decode alone.
  - Prefill is timed separately. The token counter also writes `prompt_state.<pid>` (prompt tokens of requests that produced their first token, requests in flight, engine time of those prefills, and prompt and generated tokens of finished requests). Prefill time comes from the timestamps of vLLM's engine steps, not from `msPause` slices, and starts when the first request arrives if the engine was idle.
  - `--en-perf-limit` is judged on both: time per token = 1 / decode speed + prompt tokens per generated token / prefill speed. The reference's prefill speed is pooled over all prefills that ran uncapped: everything before the first search, plus the reference window of every later one and, with `--clock-cap`, the test windows (scaled by the clock). Only if there was none is the reference window extended, by up to 10 s. Prompt tokens per generated token are re-estimated after every window, because a search inside the first batch has seen all of its prompts but only part of its answers; the final pick rescores earlier windows with the latest estimate.
  - With `--clock-cap`, the prefill speed of a test window is the reference's times the clock ratio. With power caps it is the window's own measurement, and a window without a complete prefill assumes prefill slowed as much as decode, which is too optimistic. Set `decodeOnlyPrefillWaitSec` (default 0, power caps only) to e.g. 10 to extend passing test windows by up to that long to time a prefill; the search then takes longer.
  - Limits: with continuous batching or chunked prefill, a step can mix prefill and decode. Its tokens and energy then count as decode and its time also as prefill, so prefill looks slower than it is. Requests that wait in vLLM's queue while nothing is generated count as prefill, not idle.

- **Phase-aware (`--phase-aware`, or `phaseAware: 1`; needs `--perf-counter tokens`, one GPU):** off by default. Prefill and decode react differently to the clock, and a short test window can hold much more of one phase than the whole job does. This switch measures the two phases separately and scores every cap on the job's own mix. It still picks one cap.
  1. vLLM's scheduler tells which phase each engine step is in: more than 10% prompt tokens is prefill, the rest is decode. The token counter writes the time and the work of both phases to `phase_steps.<pid>`.
  2. Every test window is plain `msTestPhasePeriod` of whatever happens. The uncapped reference is at least 3 times as long, because everything is compared with it, so it has to see both phases. From all windows together DEPO fits how the speed of each phase depends on the clock. A clock cap sets the clock itself; with a power cap the GPU chooses it, so DEPO takes the mean clock measured in the window:
     - Prefill time per prompt token = `a + b / clock`, because prefill follows the clock.
     - Decode time per step = `a + b / clock + c / clock^3 + d x running requests`. Near full speed decode often waits for memory, so the clock hardly matters there; `1 / clock^3` has that shape. Steps also take longer with more running requests, so every cap is scored at the job's average number.
     - A window without one of the phases needs no special handling: that phase comes from the other windows. All uncapped steps before the first search count towards the speed of the reference. A phase that was only seen uncapped is assumed to follow the clock.
  3. In the same way DEPO fits the GPU's power as `a + b x clock^3 + c x clock^9` through the average power of all windows. Both phases share this one curve; on the tested GPUs it picks as well as one curve per phase. The last part is for GPUs whose power climbs steeply near full speed. One noisy window therefore cannot decide the pick.
  4. For every cap: `time = prompt tokens x time per prompt token + decode steps x time per decode step`, and `energy = power x time`. Prompt tokens and decode steps are those of this search; the first search also counts everything before it.
  5. With periodic tuning (`repeatTuningPeriodInSec`) every search starts from zero, with its own uncapped reference, so it follows a workload that changed. With power caps the range ends at the highest power of the reference (unless `searchMaxPowerW` is set), because caps above it hardly change anything. If the clock cannot be read, windows are scored as measured.
  - All metrics and search algorithms use this time and energy, relative to the reference. `# Final scores` in the output shows them for every tested cap; the columns in `power_log.csv` stay as measured. Earlier windows are rescored when a new window improves the fits.
  - Limits: early in a job, the mix so far holds too much prefill, because answers are still to come. If one batch takes much longer than a search, the search may see only a part of the mix. With continuous batching, a small prompt that joins many running requests makes the whole step count as prefill. The shapes of the curves were chosen on an RTX 5070 Ti and 4070 Ti; the numbers in them are learned in every search. If prefill and decode draw very different power at the same clock, the energy is less exact. A test window in which the GPU was idle for a part of the time pulls the power curve down. Steps longer than about half a test window do not work, because a step is only seen once it ends; use a longer `msTestPhasePeriod` then. Speculative decoding is not supported (its steps look like prefill). With power caps, prefill and decode can run at different clocks in one window; DEPO uses the mean of the window. Power caps and periodic tuning were only tested in simulation so far. It cannot be combined with `--decode-only` or `--load-corrected`.

- **Load-corrected speed (`--load-corrected`, or `loadCorrectedSpeed: 1`; needs `--decode-only`):** off by default. Tokens per second depends on how many requests are running during a window, so a window early in a batch looks faster than one at its end at the same cap.
  - The token counter also writes `decode_steps.<pid>`: number and total time of engine steps per number of running requests. Steps in which a request got its first token, and the steps next to them, are left out.
  - DEPO models step time as `k x load(running)`, with one `k` per window and one load curve for the whole search, refitted after every window. Speed is the sum of `load(running)` over the steps, per second. Earlier windows are rescored with the latest curve when results are compared.
  - With `--clock-cap`, the curve is fitted across all windows: `log load` is a quadratic in the number of running requests, and the effect of the clock is taken out as `(sustained clock / clock)^beta`, with one fitted `beta` between 0 and 1. With power caps it is `1 + rho x running`, fitted only from changes inside the windows; that misjudges caps when the windows have very different numbers of running requests.
  - All metrics use it. Energy is power divided by corrected speed, i.e. energy per unit of load-corrected work instead of per token. `--en-perf-limit` combines it with prefill time as `--decode-only` does.
  - Every test window prints its load, speed and energy relative to the reference, corrected and per token. `# Final scores` lists speed and corrected energy of every cap as the final pick used them.
  - Limits: the load is learned only from changes in the number of running requests; without any, speed is plain steps per second. With clock caps, load and clock are hard to tell apart when the number of running requests is constant inside every window but falls along with the clock, and in the first test window of a search. The model ignores sequence length. A window with fewer than 10 usable steps is scored on tokens per second. With power caps and `decodeOnlyPrefillWaitSec`, every test window waits for a prefill.

- **Multi-GPU with `--async`:** Only meaningful when **at least two** GPU ids are given (if you pass `--async` with a single GPU, DEPO warns and behaves as without `--async`). Here DEPO enables **independent** NVML power limits per listed GPU. The chosen search algorithm (**Linear Search** or **Golden Section Search**) is run **once per GPU in order**: while one GPU is being swept, the others keep the current baseline caps, so the final limits **may differ** between devices. The reported scalar cap in summaries corresponds to the **average** of the per-GPU micro-watt limits; the execution phase applies the **full** per-GPU cap vector. This `--async` flag is **not** the same mechanism as the experimental external trigger file described in the “Experimental asynchronous Tuning” subsection below.

- **Clock caps (`--clock-cap`, one NVIDIA GPU):** the search caps the SM clock (MHz) instead of the power limit, with `nvmlDeviceSetGpuLockedClocks(0, f)`. The range runs from `clockSearchMinPercent` (default 60) % of the max SM clock up to the sustained clock, which is the median SM clock in the uncapped reference window (`clockSearchMaxMHz` fixes the top of the range instead). Linear search and GSS run unchanged on that range; `clockSearchStopPercent` (default 10) ends GSS once its range shrinks to that percentage of the starting range (giving 6 tests on every GPU), or set it to `0` to fall back to `clockSearchStopMHz` or `1/25` (8 tests); with `--keep-cap` later searches stay within `keepCapBandMHz`. The clock cap is removed at exit and on Ctrl-C. In `power_log.csv` the `P_cap[W]` column then holds the clock cap in MHz. Needs root, like power capping.
  - After a clock change, NVML's power reading takes more than a second to reach the new level (measured on an RTX 4070 Ti and a 5070 Ti); after a power-cap change it follows within about half a second, and no wait is used. With clock caps, every search window therefore takes its power only from the readings after its first 1.5 s; work and time count from the start. Windows shorter than 2 s (`msTestPhasePeriod`) are extended to 2 s.
- **Other flags:** `--pair-check` (with `--async`) compares the split caps with both GPUs at the lower cap before the execution phase; `--keep-cap` keeps the caps after the execution phase and searches the next period within `keepCapBandW` watts of them (the reference window of each search still runs uncapped, so a performance limit counts from full speed; with `--async` the other GPUs keep their caps during it, so losses can still add up); `--persistent-kernel` starts tuning only after kernel activity persists for about 2 seconds; `--log` prints one line per GPU search and per execution phase. The `config.yaml` keys `testPhaseRepeats`, `tuningStartDelaySec`, `persistentKernelMaxWaitSec` (timeout for `--persistent-kernel`, 0 = wait forever) and `tuningStartPowerRiseW` (power-rise start trigger in immediate mode) are documented in its comments.

- **Outputs (multi-GPU):** per-GPU `power_log_gpuN.csv` files with per-GPU plots, plus `average_result.csv` and `summed_results.csv`.

- **Build/runtime:** GPU injection requires building the profiling injection library (e.g. under `profiling_injection`) and making its path available to DEPO (see `CUDA_INJECTION64_PATH` / `/tmp/depo_gpu_path` as used in your environment). Power capping still requires appropriate privileges (e.g. `sudo` on typical Linux setups), consistent with other DEPO GPU usage notes in this document.

- **Console monitoring (multi-GPU):** When more than one subdevice is active, the live table uses time in ms, then for each GPU **instantaneous power** and **enforced cap** columns in pairs: `P_gpu<id>[W]`, `Cap_gpu<id>[W]` (NVML per-GPU limit), instead of a single combined `P_cap` column.

### Available search modes in DEPO
In DEPO there are several optimization modes available:
1. **Just power sampling**, which launches the application and monitors and reports power and energy consumption when finished, available when `--no-tuning` parameter is passed.
![exemplary depo result sampling](docs/result_depo_sampling.png)
2. **Single immediate tuning**, which launches the Tuing Phase as soon as the optimized device activity is detected, available with `config.yaml` parameters set to: `repeatTuningPeriodInSec: 0` and `doWaitPhase: 0`.
![exemplary depo result single immediate](docs/result_depo_single_immediate.png)
3. **Single tuning with wait**, which launches Tuing Phase after SMA based Power filter detects stable average power consumption, available with `config.yaml` parameters set to: `repeatTuningPeriodInSec: 0` and `doWaitPhase: 1`.
![exemplary depo result single wait](docs/result_depo_single_wait.png)
4. **Periodic immediate tuning**, which launches the Tuning Phase as soon as the optimized device activity is detected and repeats the tuning phase after a period defined in seconds with `repeatTuningPeriodInSec: 30` (for 30s execution with selected power cap before next Tuning Phase). Assuming `doWaitPhase: 0`.
![exemplary depo result periodic immediate](docs/result_depo_periodic_immediate.png)
5. **Periodic tuning with wait**, which adds Wait Phase before first Tuning Phase, available with `config.yaml` parameters set to: `repeatTuningPeriodInSec: 30` (for 30s period before next Tuing Phase) and `doWaitPhase: 1`.
![exemplary depo result periodic wait](docs/result_depo_periodic_wait.png)

#### Linear Search algorithm
For any mode one may run DEPO with Linear Search algorithm as well:
![exemplary depo result periodic immediate ls](docs/result_depo_ls_periodic.png)

### Experimental asynchronous Tuning in DEPO

There is also a way of triggering a tuning phase on demand with external signal.
For now it works with application executed in any of available DEPO modes besides "just sampling". It will be fixed soon.
The feature allows triggering the next Tuning Phase with external trigger using specific file modification.
All one has to do to trigger asynchronously the next Tuing Phase is to execute `touch /tmp/trigger_file` during execution of DEPO with selected application.
![exemplary depo result with external trigger](docs/result_depo_external_trigger.png)

# Adding support for other devices
If one wish to add support for other CPU vendors, other GPU vendors or other compute devices they have to make sure that the target device provides:
1. an API for monitoring the power or energy consumption
2. an API for monitoring the performance of the compute device (e.g., executed instructions per second counters)
3. an API for controlling the power limits

The new HW support may be added by preparing a `NewDevice` class inherited from the `Device` class, which would implement the interface required for using the `Device` by `Eco` class.
Next step would be adding the `NewDevice` option in the DEPO application source file, i.e., `src/apps/DynamicECO.cpp` or writing own DEPO program with just the `NewDevice` class.

### Current classes and dependencies diagram
![DEPO class diagram](docs/depo_class_diagram.png)

# Related works
If you find this code usefull please cite any of our papers which contributed to this codebase:

1. Static Energy Profiler (StEP) for CPU:

        @INPROCEEDINGS{9188149,
        author={Krzywaniak, Adam and Czarnul, Pawel and Proficz, Jerzy},
        booktitle={2019 International Conference on High Performance Computing & Simulation (HPCS)},
        title={Extended investigation of performance-energy trade-offs under power capping in HPC environments},
        year={2019},
        pages={440-447},
        doi={10.1109/HPCS48598.2019.9188149}
        }

2. Static Energy Profiler (StEP) for GPU:

        @inproceedings{10.1007/978-3-031-08751-6_48,
        author = {Krzywaniak, Adam and Czarnul, Pawel and Proficz, Jerzy},
        booktitle = {Computational Science -- ICCS 2022},
        isbn = {978-3-031-08751-6},
        pages = {667--681},
        publisher = {Springer International Publishing},
        title = {GPU Power Capping for Energy-Performance Trade-Offs in Training of Deep Convolutional Neural Networks for Image Recognition},
        year = {2022}
        }

3. Dynamic Energy-Performance Optimizer (DEPO) for CPU:

        @article{https://doi.org/10.1002/spe.3139,
        author = {Krzywaniak, Adam and Czarnul, Paweł and Proficz, Jerzy},
        title = {{DEPO}: A dynamic energy-performance optimizer tool for automatic power capping for energy efficient high-performance computing},
        journal = {Software: Practice and Experience},
        volume = {52},
        number = {12},
        pages = {2598-2634},
        keywords = {automatic power capping, green computing, HPC, performance-energy trade-off, software tools},
        doi = {https://doi.org/10.1002/spe.3139},
        year = {2022}
        }

4. Dynamic Energy-Performance Optimizer (DEPO) for GPU:

        @article{KRZYWANIAK2023396,
        author = {Adam Krzywaniak and Pawe{\l} Czarnul and Jerzy Proficz},
        doi = {https://doi.org/10.1016/j.future.2023.03.041},
        issn = {0167-739X},
        journal = {Future Generation Computer Systems},
        keywords = {Energy-aware computing, High-performance computing, Green computing, Machine learning, GPU energy optimization},
        pages = {396-414},
        title = {Dynamic GPU power capping with online performance tracing for energy efficient GPU computing using DEPO tool},
        volume = {145},
        year = {2023},
        }


# Some notes to be expanded in future

https://developer.nvidia.com/cuda-downloads


DEPO GPU [requires CUDA compute capabilities 7.0 or higher](https://docs.nvidia.com/cupti/main/main.html#cupti-profiling-api), what means that architectures older than Volta (e.g., Pascal) are not supported.
