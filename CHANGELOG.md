# Changelog

Notable changes to SPLiT are documented here. This project follows Semantic Versioning;
see the versioning policy in the README.

## [Unreleased]

### Added

- DEPO `--clock-cap` (config `clockCap`): searches SM clock caps instead of power caps on one NVIDIA GPU, from the measured sustained clock down to `clockSearchMinPercent` (default 60%) of the max clock; `clockSearchMaxMHz` and `keepCapBandMHz` config keys.
- DEPO `--decode-only` (config `decodeOnlyWindows`, needs `--perf-counter tokens`): test windows skip 0-token slices as the reference window does, prefill is timed separately from vLLM's engine steps, and `--en-perf-limit` is judged on decode and prefill together; `decodeOnlyPrefillWaitSec` config key.
- DEPO `--load-corrected` (config `loadCorrectedSpeed`, needs `--decode-only`): scores speed and energy on decode step time corrected for the number of running requests, learned during each search. With clock caps the correction is fitted across all windows of a search, together with the effect of the clock.
- DEPO `--phase-aware` (config `phaseAware`, needs `--perf-counter tokens`): measures prefill and decode separately from vLLM's engine steps and scores every cap on the time and energy of the job's mix of both, for all metrics and search algorithms. Works with clock caps and power caps, and learns anew in every search of a periodic tuning.
- DEPO `--clock-cap`: search windows leave out the power readings of their first 1.5 s, which still show the previous clock. Windows shorter than 2 s are extended to 2 s.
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
- DEPO `--poly`: polynomial fit search, ported from GitLab `akrz/plynomial_search_algorithm`. It measures 5 caps across the search range, fits quadratics of energy per instruction and instructions per second, and validates the predicted cap with one more window. It honours `testPhaseRepeats` and every metric, including `--en-perf-limit`.
- `--en-perf-limit` now works with `--gss` and `--poly` (it no longer falls back to Linear Search).
- `configs/llm_vllm.yaml` profile for vLLM/LLM runs (`tuningStartDelaySec: 60`).

### Changed

- Added CMake project version metadata (`0.1.0`) and documented the `vMAJOR.MINOR.PATCH`
  release tag convention.
- Made CUDA an explicit, default-on CMake option, added an XPU/CUDA mutual-exclusion check,
  and replaced the hard-coded CUDA include path with CMake Toolkit discovery.
- Raised the minimum CMake version to 3.17 for `FindCUDAToolkit`.

### Fixed

- `--keep-cap`: the reference window of every later search runs uncapped again. It ran at the kept cap, so `--en-perf-limit` allowed the performance loss once more in every search, and `--eds` drifted down too. With `--async`, the other GPUs still keep their caps during each GPU's reference window.
- `--decode-only` with `--en-perf-limit`: prompt tokens per generated token are no longer overestimated when the search starts inside the first batch, and prefill speed is scaled from the measured sustained clock also when `clockSearchMaxMHz` is set.
- Linear search and GSS keep their micro-unit values in 64-bit integers, so ranges above about 2147 units (MHz in clock-cap mode) no longer overflow.
- Fixed several worker processes overwriting one `kernels_count` file: the CUPTI injection now writes `kernels_count.<pid>` per process and DEPO sums them.
- Updated the README to refer to the actual `config.yaml` configuration file.
- Made the `WITH_XPU` CMake option select the XPU backend only when enabled.
