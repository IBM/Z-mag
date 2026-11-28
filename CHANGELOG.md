# Changelog

All notable changes to the public Z-mag releases are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/).
Version tags use [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- BEM matrix: orient the boundary facets outward before assembling the double-layer elements, so that the open-boundary demagnetising field of model `demag` is correct and independent of the number of MPI ranks

## [1.0.0] - 2026-09-09

### Added

- First public release: stereographic dynamic demag / nodemag solvers
- Hybrid FEM–BEM magnetostatics helpers and C++ BEM assembler sources
- Sphinx documentation under `Zmag_bins/docs/`
- Example drivers: Standard Problem 3, precession–damping, checkpoint / restart
- Citation metadata for the CMAME paper (`CITATION.cff`, README, Sphinx overview)
- Community guidelines (`CONTRIBUTING.md`)

### Requires

- DOLFINx / FEniCSx **0.11**
