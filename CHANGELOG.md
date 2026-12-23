# Changelog

Notable changes to SPLiT are documented here. This project follows Semantic Versioning;
see the versioning policy in the README.

## [Unreleased]

### Added

- DEPO `--clock-cap` (config `clockCap`): searches SM clock caps instead of power caps on one NVIDIA GPU, from the measured sustained clock down to `clockSearchMinPercent` (default 60%) of the max clock; `clockSearchMaxMHz` and `keepCapBandMHz` config keys.
- Initial hardware support matrix, including implementation and test coverage notes.
- Added a CPU-only build mode that does not require CUDA or XPU libraries.
- DEPO multi-GPU NVIDIA support: `--gpu 0,1,...` builds a `MultiCudaDevice` that applies one shared power cap to all listed GPUs and sums their power.
- DEPO `--async` (with several GPUs): per-GPU power caps, searching one GPU at a time while the others are held fixed, and `--pair-check` to compare the split caps with both GPUs at the lower cap.
- DEPO `--keep-cap` (searches around the kept cap, within `keepCapBandW` watts), `--persistent-kernel` (tuning starts after sustained kernel activity) and `--log` (one line per GPU search and per execution phase).
- `testPhaseRepeats` config parameter: repeated test phases accumulated per search candidate.
- `tuningStartDelaySec` config parameter: delay before the first reference window and search.
- Per-GPU power logs `power_log_gpuN.csv` with per-GPU plots, and `average_result.csv` and `summed_results.csv` for multi-GPU runs.
- `persistentKernelMaxWaitSec` config parameter (default 300, 0 = forever): `--persistent-kernel` warns on stderr and starts tuning anyway after this wait.
- `tuningStartPowerRiseW` config parameter (default 5): power-rise fallback for starting tuning, now measured on the trigger GPU (GPU0 on multi-GPU) rather than the summed power.
- `--async` re-measures the reference run before each GPU's search, so later GPUs are not compared against a reference taken while earlier GPUs were already capped.
- DEPO restores the default power limits and stops the monitored app on SIGINT/SIGTERM (exit status 128+signal), also with `--keep-cap`.
- DEPO `--poly`: polynomial fit search, ported from GitLab `akrz/plynomial_search_algorithm`. It measures 5 caps across the search range, fits quadratics of energy per instruction and instructions per second, and validates the predicted cap with one more window. It honours `testPhaseRepeats` and every metric, including the performance-loss limit.
- The performance-loss limit now works with `--gss` and `--poly` (it no longer falls back to Linear Search).
- `configs/llm_vllm.yaml` profile for vLLM/LLM runs (`tuningStartDelaySec: 60`).

### Changed

- `--max-perf-loss P` selects the energy metric with a performance-loss limit of P percent. `--en-perf-limit` and `--en-perf-3` are removed; DEPO stops and names the new option. Combining the limit with `--edp`, `--eds` or `targetMetric: 1`/`2` in `config.yaml` is an error.
- With `--gpu`, a second DEPO started in the same directory stops with a message, because the two would mix their counter files.
- A wrong DEPO option stops DEPO with a message that says what is wrong, before the application starts.
- Added CMake project version metadata (`0.1.0`) and documented the `vMAJOR.MINOR.PATCH`
  release tag convention.
- Made CUDA an explicit, default-on CMake option, added an XPU/CUDA mutual-exclusion check,
  and replaced the hard-coded CUDA include path with CMake Toolkit discovery.
- Raised the minimum CMake version to 3.17 for `FindCUDAToolkit`.

### Fixed

- `kernels` and `graphs` counts are no longer lost when the application changes its working directory.
- The CUPTI injection no longer prepares an unused profiler, which could end the application on a GPU it does not know.
- Ctrl-C with `--no-tuning` no longer waits 10 s after the application has ended. Workers that outlive its main process get up to 10 s to finish, now also while tuning and when the main process ends with an error code. Workers that ended but were not cleaned up by the system are no longer waited for.
- DEPO no longer deletes other programs' `*.tmp` files from its working directory at start.
- An application that cannot be started now makes DEPO exit with 127, instead of running a second copy of DEPO and exiting with 0. No energy/time row is written for it.
- `repeatTuningPeriodInSec` above 2147 no longer overflows, which made DEPO search without ever holding a cap.
- Linear search and GSS keep their micro-unit values in 64-bit integers, so ranges above about 2147 units (MHz in clock-cap mode) no longer overflow.
- Fixed several worker processes overwriting one `kernels_count` file: the CUPTI injection now writes `kernels_count.<pid>` per process and DEPO sums them.
- Updated the README to refer to the actual `config.yaml` configuration file.
- Made the `WITH_XPU` CMake option select the XPU backend only when enabled.
