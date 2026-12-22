# Changelog

## Unreleased

### Added
- `msbench design replicate` reports the share of journeys in which an arm reaches MISC 6 (`<arm>_strong`). `results/design/two_studies` is rerun with it, and no other value changes.
- `msbench.design.published`: the SD of a paired difference from published condition means and an F statistic, and the gain that the best of several equal conditions shows by chance. The README checks the planning values of the two-study design against two road studies with them.

### Changed
- The benchmark needs Python 3.12 or newer. NumPy 2.5, SciPy 1.18, pyproj 3.8 and osmnx 2.2 dropped Python 3.11, so a 3.11 environment got older releases than every other one.
- The minimum versions are the newest release lines of all dependencies. pandas stays at 2.3 or newer, because AutoGluon 1.6 requires pandas below 2.4. The R lockfile moves to Matrix 1.7-8 and nlme 3.1-173.

## 0.3.0 (2026-12-21)

### Fixed
- Drive signals are cached on the session, with the source and all its parameters as key. The global cache used names as key, so two unnamed drive stages, or two recordings with the same id, shared one signal. `msbench.design.simulate` was affected: every simulated study took the drive of the first simulated route. The stored checks of WP1.3 and WP2.3 (`results/design/prereg_check`) were wrong and are replaced. No value of the prediction track changes.
- The learner of the cross-model test treats ratings of 0 and 10 as the clipped ends of the scale. It took them for ratings in the middle of a bin before. Results in `results/crossmodel*` are rerun.
- The README gave the cue saving of the controller as 29 to 83 %. That range mixed the controller's own sickness model with two others and left out the fourth. The README now gives all four models.

### Added
- `--route {default,mixed,planned}` for `msbench.closedloop.crossmodel` and `crossmodel_arms`. It replaces the environment variable `CROSSMODEL_ROUTE`, which `run_info.json` did not record. `planned` uses the six routes of `results/routes`.
- Four arms in `crossmodel_arms`: `no_preview`, `on_off`, `matched` (a constant cue with the disruption cost of the controller) and `risk_rule` (the rule of WP3.2). The summary reports the share of the benefit that each arm keeps and paired differences with confidence intervals.
- `msbench design replicate`: runs the pre-registered analyses of H1 and H3 on many simulated studies, with a no-cue arm, five further outcomes and forecast errors at 2, 5 and 10 min (`results/design/replicates_*.csv`). In 200 simulated studies, H1 succeeds in 1 % and H3 in 15 % (alternating route) or 2 % (planned routes).
- `msbench.design.reading.chance_of_early_end`: probability that the pre-registered productive travel time ends although the reader does not get worse.
- `msbench population` writes `day_to_day_variation.csv`: the day-to-day SD of a person's build-up rate, its rank correlation and the bound on the person-by-cue SD in the sled study. The proposal used these values, and no code for them was in the repository.
- `--trial-n`, `--test-n`, `--log-rate-shift`, `--preview-s` and `--studies` for `msbench design replicate`: participants of WP4.3, cue-free test journeys of H1, a shift of the passengers' mean log build-up rate, the preview of the forecast-driven arm, and the studies to run. `--routes none` skips the planned routes.
- `results/design/two_studies`: the tests of the two-study design (proposal revision of 22 December 2026) at three levels of sickness and for three savings of the cue. The README shows them in two tables.

### Changed
- The closed-loop learner updates its state with one exact matrix step per trial (`msbench.closedloop.twopath`). Results are the same up to rounding.
- The WP1.3 analysis prepares each journey once per method. Results are the same, and it runs about 12 times faster.
- The pre-registration drafts state that the assumed comfort cost of 0.07 belongs to another controller than the one they register, and that the planned routes have no calm stretches yet.

## 0.2.0 (2026-12-18)

### Added
- `msbench design`: design analysis of the CALM-RIDE road studies. Planning values in `planning.toml`, power of the WP4.3 co-primary tests (analytic and simulated with a Williams design), calibration and power of gate G1 of WP2.3, precision of H1, road load, LaTeX macros for the proposal (`numbers.tex`) and the figure `power_vs_margin.pdf`.
- Simulated datasets for WP1.3, WP2.3 and WP4.3 in the plug-in folder format, and one module per study with the pre-registered analysis (`msbench.design.analysis`).
- Draft pre-registrations for WP1.3, WP2.3 and WP4.3 (`src/msbench/design/prereg/`).
- R replication of the analytic design values and of the statistics of the pre-registered analyses (`design-r/`, with an `renv` lockfile) and `msbench design crosscheck`, which compares the two implementations on the same files.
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
