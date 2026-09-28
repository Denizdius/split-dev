# Changelog

Notable changes to SPLiT are documented here. This project follows Semantic Versioning;
see the versioning policy in the README.

## [Unreleased]

### Added

- Initial hardware support matrix, including implementation and test coverage notes.
- Added a CPU-only build mode that does not require CUDA or XPU libraries.

### Changed

- Added CMake project version metadata (`0.1.0`) and documented the `vMAJOR.MINOR.PATCH`
  release tag convention.
- Made CUDA an explicit, default-on CMake option, added an XPU/CUDA mutual-exclusion check,
  and replaced the hard-coded CUDA include path with CMake Toolkit discovery.
- Raised the minimum CMake version to 3.17 for `FindCUDAToolkit`.

### Fixed

- Updated the README to refer to the actual `config.yaml` configuration file.
- Made the `WITH_XPU` CMake option select the XPU backend only when enabled.
