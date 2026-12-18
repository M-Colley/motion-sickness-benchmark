# Changelog

## 0.2.0 (2026-12-18)

### Added
- `msbench design`: design analysis of the CALM-RIDE road studies. Planning values in `planning.toml`, power of the WP4.3 co-primary tests (analytic and simulated with a Williams design), calibration and power of gate G1 of WP2.3, precision of H1, road load, LaTeX macros for the proposal (`numbers.tex`) and the figure `power_vs_margin.pdf`.
- Simulated datasets for WP1.3, WP2.3 and WP4.3 in the plug-in folder format, and one module per study with the pre-registered analysis (`msbench.design.analysis`).
- Draft pre-registrations for WP1.3, WP2.3 and WP4.3 (`src/msbench/design/prereg/`).
- R replication of every design computation and pre-registered analysis (`design-r/`, with an `renv` lockfile) and `msbench design crosscheck`, which compares the two implementations on the same files.
- Optional dependency group `design` (statsmodels, matplotlib).
- CI job that runs the design analysis in quick mode and the R crosscheck.
- `msbench.figstyle`: print style for figures (vector PDF, embedded fonts, Okabe–Ito colours, text of at least 9 pt).
- Schedule of the proposal revision of 17 December 2026 in `planning.toml` (`[schedule]`: 30 months in 10 quarters, windows of data collection, sites, milestones and gates). The road load is computed per site and quarter from it (`load_sites.csv`, `load_quarters.csv`). WP1.3 and WP2.3 overlap at UCL in Q3 to Q5, so the peak at UCL is the sum of both rates.
- `msbench.closedloop.crossmodel`: test of the mechanistic controller on virtual passengers that follow a different sickness model than the controller assumes (four generators). `msbench.closedloop.crossmodel_arms`: simulated arms of a crossover trial with one cue. Results for 500 passengers per condition in `results/crossmodel` and `results/crossmodel_arms_*`.
- `msbench routes {build,validate,synthetic}` and `msbench.routes`: route library for the six screened candidate routes on OpenStreetMap data, with the horizontal acceleration, the provoking stretches and the predicted sickness of each route (`results/routes/`).
- Optional dependency group `routes` (osmnx, geopandas, shapely, pyproj, matplotlib, pyyaml) and a CI job `routes` with an offline build.
- `msbench figures vision`: figure of one simulated journey with the provocation, the cue intensity and the ratings (`results/figures/vision_journey.*`).
- `RiskBoundedPolicy` (`risk_bounded` in `msbench.closedloop.policies`): switches the cue on when the forecast probability of a rating above the critical level exceeds a bound. It is not part of the default policy set.

### Known differences from the proposal
- The G1 powers of the proposal (0.70, 0.37, 0.85) do not reproduce under the default decision rules of the build plan. `results/design/reproduction.csv` gives the values and the README gives the cause.

## 0.1.0 (2026-11-28)

First release: prediction track on five open datasets, closed-loop track with virtual passengers, plug-in datasets.
