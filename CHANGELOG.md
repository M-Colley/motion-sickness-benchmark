# Changelog

## 0.2.0 (unreleased)

The section below is the draft of the release notes.

### Added
- `msbench design`: design analysis of the CALM-RIDE road studies. Planning values in `planning.toml`, power of the WP4.3 co-primary tests (analytic and simulated with a Williams design), calibration and power of gate G1 of WP2.3, precision of H1, road load, LaTeX macros for the proposal (`numbers.tex`) and the figure `power_vs_margin.pdf`.
- Simulated datasets for WP1.3, WP2.3 and WP4.3 in the plug-in folder format, and one module per study with the pre-registered analysis (`msbench.design.analysis`).
- Draft pre-registrations for WP1.3, WP2.3 and WP4.3 (`src/msbench/design/prereg/`).
- R replication of every design computation and pre-registered analysis (`design-r/`, with an `renv` lockfile) and `msbench design crosscheck`, which compares the two implementations on the same files.
- Optional dependency group `design` (statsmodels, matplotlib).
- CI job that runs the design analysis in quick mode and the R crosscheck.
- `msbench.figstyle`: print style for figures (vector PDF, embedded fonts, Okabe–Ito colours, text of at least 9 pt).

### Known differences from the proposal
- The G1 powers of the proposal (0.70, 0.37, 0.85) do not reproduce under the default decision rules of the build plan. `results/design/reproduction.csv` gives the values and the README gives the cause.

## 0.1.0 (2026-11-28)

First release: prediction track on five open datasets, closed-loop track with virtual passengers, plug-in datasets.
