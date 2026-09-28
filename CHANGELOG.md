# Changelog

Notable changes to SPLiT are documented here. This project follows Semantic Versioning;
see the versioning policy in the README.

## [Unreleased]

### Added

- Initial hardware support matrix, including implementation and test coverage notes.

### Changed

- Added CMake project version metadata (`0.1.0`) and documented the `vMAJOR.MINOR.PATCH`
  release tag convention.

### Fixed

- Updated the README to refer to the actual `config.yaml` configuration file.
- Made the `WITH_XPU` CMake option select the XPU backend only when enabled; the default
  `OFF` value selects the CUDA backend.
