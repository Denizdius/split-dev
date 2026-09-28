# Hardware support

This table describes the hardware paths present in the source tree. “Implemented” means
that the repository contains a backend for the device; it does not mean that every model
or system configuration has been validated. The project currently has no automated
hardware test matrix, so check the notes below before treating a device as verified.

| Device | StEP | DEPO | Backend and requirements | Validation evidence in this repository |
| --- | --- | --- | --- | --- |
| Intel CPU | Yes | Yes | Intel RAPL/MSR interfaces. Power capping depends on CPU model, firmware, kernel, and access permissions. | CPU model handling is implemented for the families listed below. No automated CPU hardware test is configured. |
| NVIDIA GPU | Yes | Yes | CUDA and NVML. DEPO GPU requires CUDA compute capability 7.0 or newer (Volta or newer), as noted in the README. | No automated NVIDIA GPU hardware test is configured. |
| Intel GPU (XPU), including Ponte Vecchio | Yes, build with `-DWITH_XPU=ON` | No | Level Zero. XPU support is selected at configure time instead of CUDA; DEPO XPU support is not implemented. | `tests/test_xpu.cpp` contains hardware-dependent checks and expected limits for Intel Data Center GPU Max 1100. The test is only configured in an XPU build and is not evidence of continuous validation. |

## Intel CPU model handling

The Intel CPU backend contains model handling for Sandy Bridge, Ivy Bridge, Haswell,
Broadwell, Skylake, Kaby Lake, Ice Lake, Knights Landing, Knights Mill, and selected
Atom models. This is an implementation list, not a promise that every SKU or platform
supports every power domain or limit operation. The source itself marks some model and
power-domain mappings as needing confirmation. Confirm RAPL availability and permissions
on the target machine before use.

## Build selection

The default CMake configuration uses the CUDA backend. Configure with
`-DWITH_XPU=ON` to build the Intel XPU backend instead. The current build does not combine
CUDA and Level Zero backends in one configuration. See the README for dependencies and
example commands.
