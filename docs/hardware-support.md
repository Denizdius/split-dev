# Hardware support

This table describes the hardware paths present in the source tree. “Implemented” means
that the repository contains a backend for the device; it does not mean that every model
or system configuration has been validated. The project currently has no automated
hardware test matrix, so check the notes below before treating a device as verified.

| Device | StEP | DEPO | Backend and requirements | Validation evidence in this repository |
| --- | --- | --- | --- | --- |
| Intel CPU | Yes | Yes | Intel RAPL/MSR interfaces. Power capping depends on CPU model, firmware, kernel, and access permissions. | CPU model handling is implemented for the families listed below. No automated CPU hardware test is configured. |
| NVIDIA GPU | Yes | Yes | CUDA and NVML. DEPO GPU requires CUDA compute capability 7.0 or newer (Volta or newer), as noted in the README. | No automated NVIDIA GPU hardware test is configured. |
| Intel GPU (XPU), including Ponte Vecchio | Yes, build with `-DWITH_CUDA=OFF -DWITH_XPU=ON` | No | Level Zero. XPU support is selected at configure time instead of CUDA; DEPO XPU support is not implemented. | `tests/test_xpu.cpp` contains hardware-dependent checks and expected limits for Intel Data Center GPU Max 1100. The test is only configured in an XPU build and is not evidence of continuous validation. |

DEPO also accepts several NVIDIA GPUs through `--gpu 0,1,...`, with one shared power cap or,
with `--async`, per-GPU caps. The multi-GPU paths have no automated hardware test either.

## Intel CPU model handling

The Intel CPU backend contains model handling for Sandy Bridge, Ivy Bridge, Haswell,
Broadwell, Skylake, Kaby Lake, Ice Lake, Knights Landing, Knights Mill, and selected
Atom models. This is an implementation list, not a promise that every SKU or platform
supports every power domain or limit operation. The source itself marks some model and
power-domain mappings as needing confirmation. Confirm RAPL availability and permissions
on the target machine before use.

Newer Intel CPU architectures may also be compatible when their RAPL interface provides the
`PKG` domain; `PP0`, `PP1`, and `DRAM` are optional. The current implementation uses a
model-specific RAPL domain mapping, so an unlisted CPU model is not detected automatically.
Add and verify its mapping before considering that model supported.

## Build selection

The default CMake configuration uses the CUDA backend. Configure with
`-DWITH_CUDA=OFF -DWITH_XPU=ON` to build the Intel XPU backend instead, or set both `WITH_CUDA=OFF` and
`WITH_XPU=OFF` for CPU-only builds. CUDA and Level Zero backends cannot be enabled together.
Set `CUDAToolkit_ROOT` when the CUDA Toolkit is installed in a non-standard location. See the
README for dependencies and example commands.
