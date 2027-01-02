# Changelog

## Unreleased

### Fixed
- A failed download is repeated up to five times. A single server error of Zenodo stopped the whole run before.

## 0.4.0 (2026-12-27)

### Results
Every folder in `results/` is computed again with the fixes below and the code of motion-sickness-models 0.2.1. The tables of the README come from these files. The run records name version 0.3.0 and a commit of 0.4.0, because the runs took place before the version number was raised. For motion-sickness-models they name 0.2.0 and commit 6bf92ec, which has the code of 0.2.1. The statements that changed most:
- Prediction: AutoGluon has the lowest error on `atdoms` (RMSE 1.56), and the data do not separate it from the best model (1.57). It was best on no dataset before.
- Cue effects: the sled data are compatible with an SD of the person-by-cue effect of up to 0.25 (95th percentile, 0.11 before).
- Closed loop: the mechanistic learner is level with the fixed mid-intensity cue where the cue helps most (worse by 0.15 before). It is level with no cue in `gated` (better by 0.04 before).
- Cross-model test: personal parameters change the cost by at most 0.01 rating points per trial (worse by up to 0.06 before). At a person-by-cue SD of 0.2, the learned choice of the cue beats a fixed cue for the leaky dose (0.20) and for Oman (0.13).
- Risk rule of WP3.2: it costs 0.17 to 1.21 rating points against the always-on cue (0.23 to 1.61 before). On alternating routes it misses the margin of 0.4 in two of four sickness models (three before).
- G1: the power of "no worthwhile benefit" is 0.28 (0.82 before).
- Two-study design: the power of H2 is 0.70 at the fitted rate (0.78 before). It is 0.79 with a preview of 100 s.
- Routes: 55 to 91 % of the journey time is provoking (70 to 99 % before), and L3 takes 62 min (72 before).

### Fixed

Prediction and population:
- `atdoms`: each motion phase stopped 30 s after its last rating, and the second phase started 30 s late. The motion now runs from 0 or from the last rating of the rest to the last rating of the phase. All `atdoms` scores and the individual Oman fits change.
- The forecast protocol dropped the pairs whose target is the rating at the moment the motion stops. In `reuten_cues` and `hold_me_tight`, no last rating of a session was a forecast target. A pair now counts if the motion does not switch on or off between its two ratings. Forecast scores change on `atdoms`, `reuten_cues` and `hold_me_tight`.
- The forecast protocol took the point where two motion intervals touch as a switch of the motion and dropped the pairs across it. Such intervals occur if `exposure.csv` lists the sections of one drive. Touching and overlapping intervals are now one phase. No committed dataset has them, so no result changes.
- `msbench population`: `sd_person_by_cue` subtracted the variation between days. This variation cancels in the cue effect, because both sessions of a cue modality took place on the same day. The estimate was too low: 0.25 for a true value of 0.5 in a simulation. In `reuten_cues` the estimate stays 0, and its 95th percentile rises from 0.11 to 0.25.
- An entrant got no `personal` scores if one of its participants had a single session with its input. This affected the `aw_rms` and `acc_rms_xy` entrants of `hold_me_tight` and own datasets. The protocol now scores all participants with two or more sessions.
- The leaderboard and the figures ranked entrants that cover different participants by their mean errors. Every table has a new column `n`, and entrants with fewer participants follow the complete ones. The best entrant in the top group and in `key_numbers.csv` covers all participants. The persistence values in `key_numbers.csv` belong to the selected entrant.
- `msbench run`, `msbench report` and `msbench figures` failed on results without the clock baseline, without the `lopo` or `personal` protocol, without `oman_power|exposure`, and on own datasets. They now leave out the columns and figures that need the missing part and say so on stderr. The forecast figure includes own datasets.
- `msbench run` ended with exit code 0 and without scores if the package was not installed. It now reports an error. After a failed entrant, a run with several processes still computed all others. It now stops at once.
- `msbench run` ended with a KeyError after all fits and wrote no result table if the correlation `r` of an entrant was undefined for every participant. This is the case if no participant has three ratings. Such entrants now stay in the tables.
- `docs/datasets.md` gave a stop at 6 on the MISC for `ludicrous_speed`. The study stopped at 7.

Own datasets:
- Folder datasets read ids as numbers. With ids such as `01`, the motion files were not found and the sessions loaded without motion and without a message. Ids are now text. A file in `motion/` that belongs to no session is an error.
- A session that `exposure.csv` does not list counted as motion from 0 to the last rating. It is now left out.
- `msbench run --folder` replaced a dataset without a message if a folder had the same id. This is now an error.

Routes:
- The route build stopped at signals and signs that OSM tags for oncoming traffic. They are now ignored on two-way roads, and `summary.csv` counts them in `n_opposite_control`. Stop counts and durations of all six routes fall.
- `--offline-graph` with OSM XML routed over footpaths and other ways that cars cannot use. Only ways of the osmnx `drive` filter are kept now.
- A simplified GraphML file lost most signals without a warning. It is now rejected.
- A signal or stop sign within 1.5 m of a route end gave a drive of 23 days. Stops within two grid steps of an end are ignored.
- Bends with distant OSM vertices got curvature peaks of up to 3 times 1/R. The planned speed in such bends is now higher, and the provocation is lower.
- The leaky-dose gain missed its stated calibration. It is 0.0120 now, and `misc_leaky` rises.
- `routes build --only` replaced the tables of a full build. It now updates the rows of the built routes.
- `--config` replaced nested tables as a whole. Keys are merged now, and unknown keys raise a KeyError.
- A waypoint with a bearing was never rejected. It now raises an error if it is too far from the network or if no edge runs in this direction.
- `routes validate` with only `--participant` or `--session` could fail with FileNotFoundError. It now picks a matching file. The vehicle was missing in the validation record for ids such as `01`.

Design analysis:
- G1, decision "no worthwhile benefit" (WP2.3): it was wrong in 8 to 28 % of the simulated studies whose true benefit is exactly the smallest worthwhile one (14 to 45 % with fitted rates). The plan allows 5 %. The bootstrap bound is now compared with a calibrated cut-off, the column `benefit_cutoff` of `g1_thresholds.csv`. The power at SD_pc 0 falls from 0.82 to 0.28 at a day-to-day SD of 0.44 and from 0.99 to 0.87 at 0.3. The proposal has 0.37 and 0.85.
- G1, thresholds (WP2.3): they assumed build-up rates without error, and the analysis fits the rates to integer ratings. `t_pass` was 28 % too high for fitted rates (0.0328, now 0.0256). `g1_thresholds.csv` and `g1_power.csv` have a new design `registered_fit` with fitted rates, and the WP2.3 analysis uses it. The analysis asks for a new `msbench design g1` if the file lacks this design. The design `proposed` keeps the assumption of the proposal.
- `t_pass` for error-free rates was the largest of seven estimates of one quantile, which is 1 to 2 % too high. It is now one quantile of all replicates, with its Monte Carlo error in the new column `t_pass_se`.
- All simulated studies of G1 shared one set of bootstrap draws. The power for "no worthwhile benefit" had a Monte Carlo SD of 0.018 for any number of studies. It is now 0.007.
- WP1.3: an alarm in the last 2 min before an onset was neither a warning nor a false alarm. It is now a false alarm, as the draft says. Thresholds, hit rates and false alarm rates change.
- WP2.3 and WP4.3: both analyses ended in an error on a study folder of the CALM-RIDE kit, because they expected files and columns that only the simulation wrote. They now read `task_summary.csv` and take the period from the date and the session number and the sequence from the order of the conditions. An unclear order is an error. Simulated folders have the files and columns of the kit.
- WP4.3: a participant without the reactive journey was dropped from both paired tests, and a journey without an answered question ended the mixed model in an error. Every complete pair now counts. The new output `n_pairs_crs` has the pairs of the reading test.
- WP4.3, journey-mean MISC: one journey that ended 31 s late changed the mean of all stopped journeys, a missing rating shifted the later ones, and a stop at the participant's request did not carry its rating forward. The planned length is now `wp43.journey_min`, each rating belongs to the nearest planned time, and the column `stopped` of `sessions.csv` marks a stop because of symptoms.
- WP4.3: the medians of the productive travel time were 2 to 4 s too short in Python and R, because S(t) = 0.5 was stored as slightly less than 0.5.
- `summarise_task`: a page that came up again after a restart of the tablet counted the time between the two readings, and pauses counted as reading time. Reading speeds were too low. The function now uses the column `read_s` of the event log, or the argument `pauses` for logs without it.
- Simulated studies with consecutive seeds shared stretches of road, and the H1 test route repeated half of a training route. The Monte Carlo errors of the arm means in `replicates_summary.csv` were too small by a factor of up to 1.5. All simulated datasets change.
- A planned route that is shorter than the journey repeated its motion and not its provoking flags.
- `prereg-check` reused simulated data after a change of `--seed` or `--planning`, and it simulated over a recorded study in the `--data` folder. The manifest now records seed, mode, planning hash and package version. A folder with another dataset is an error.
- `h1.p_onset` was also the first hit rate of the H1 precision table. The hit rates have the new key `h1.hit_rates`, which replaces `h1.p_onset_alternative`.
- Changes of `h1.journey_min` and `wp23.sd_person_by_cue_range` had no effect, and a design SD between the grid points ended in an `IndexError` after the complete G1 simulation. The commands now read these keys and the new `wp43.journey_min`, `wp23.sim_sd_person_by_cue` and `wp23.sim_pop_diff_log_rate`. Keys that no command reads have the comment `recorded only`.
- The R script read `t_pass` and the WP4.3 journey table that Python had written, although the README said that every computation exists a second time in R. R now calibrates `t_pass` of the design `proposed` with its own random numbers and builds the journey table from the tables of the study folder. `design-r/README.md` lists what R does not repeat.
- The interim look of G1 took the day-to-day SD of fitted rates for the SD of the true rates. For an estimate of 0.6, `g1.achieved_power` gave a power of 0.94. The function now simulates fitted rates and gives 0.66. `g1_interim.csv` has the new column `sd_day`, the true SD that belongs to the estimate.
- WP2.3: a participant with more journeys of a condition than planned ended the analysis with an unclear error. The error now names the participant.

Closed loop and figures:
- The simulated passengers took the mean and SD of `log k1` over the individual fits. One fit (P_16) gives only an upper limit for `k1`, and it alone raised the SD from 0.59 to 1.52. The centre and the spread now come from the median and the MAD, which gives 0.78. `msbench.population.population_model` computes the values once for the closed loop, the design commands and the vision figure.
- The learner of the cross-model test modelled the day effect as a random walk of `log k1`, with a step 2.5 times too small. It now holds a constant level per person and an independent deviation per day. All learning controllers in `crossmodel` and `crossmodel_arms` use this model, so their tables change. Personal parameters and learned cue choice looked worse than they are.
- The mechanistic learner of the closed-loop track started its disruption estimate at 1.5. The passengers of four scenarios have a mean of 0.85. The estimate now starts at the mean of the scenario. `GreyBoxPolicy` has the new fields `prior_disruption` and `prior_disruption_weight`. The greybox rows of `results/closedloop` change.
- `python -m msbench.closedloop.experiment` without a dbo-torch policy stopped with an AttributeError after the last journey, and four files were missing. It now writes all files.
- The vision figure drew the forecast of the maximum within a trial at the time of the trial end, up to 1.15 above the true level. It now draws the forecast for the trial end. `vision_journey.csv` has the new columns `forecast_end_mean`, `forecast_end_q05` and `forecast_end_q95`. The control rule still uses the maximum.
- The forecast quantiles of `RiskBoundedPolicy` were skewed towards low values. In `vision_journey.csv`, `forecast_q05` and `forecast_q95` rise by at most 0.0024.
- The column `cue_free_misc_ref` of the cross-model test held the scale factor of the sickness model. It now holds the cue-free MISC at the end of the reference journey.
- The cells of the cross-model test shared passengers with `--n` above 1000. No committed run used so many.

### Added
- `scripts/readme_tables.py` writes the tables of the README from the result files. CI runs it with `--check`, which fails if a table differs from its file.
- `scripts/rerun_results.py` reruns the committed results in the order of their dependencies. It writes a log per command and can use one Python environment per track.
- `--workers` for `msbench run` sets the number of processes. It does not change the results.
- `msbench run` and `msbench population` write `run_info.json`. All tracks use the same record: command, parameters, seed, commit and package versions. A package that was installed from a repository also names its commit. The records hold no absolute path and no number of processes. A record of version 0.3.0 or older is replaced, because its fields would mix with those of the new run.
- `summary.csv` of the trial arms has the new column `full_misc_reduction`, the relative reduction of the journey-mean rating by the always-on cue. The README compares the generators with the sled data by this measure.
- `msbench design replicate` reports the share of journeys in which an arm reaches MISC 6 (`<arm>_strong`). The column `<arm>_cue` gives the mean cue intensity until the end of the journey.
- `msbench.design.published`: the SD of a paired difference from published condition means and an F statistic, and the gain that the best of several equal conditions shows by chance. The README checks the planning values of the two-study design against two road studies with them.

### Changed
- The benchmark needs motion-sickness-models 0.2.1 or newer.
- Faster with bit-identical results: `msbench population` fits each participant on their own sessions (64 s to 4 s), forecast targets are found by bisection (0.23 s to 0.08 s per entrant on `atdoms`), fits of `OmanPower` entrants apply the output power law at the rating samples only, and the group fits keep the last model runs (`oman_power|exposure` on `agulhas_winter2022` 12.8 s to 6.5 s).
- Route loading, waypoint snapping and route maps are faster. The routes are the same.
- The closed-loop experiment reads its passengers from `results/population/individual_oman_fits.csv`. It fitted them again for every scenario before, which took about one minute each and needed the raw data. The cross-model test takes 17 % less time per passenger.
- The design commands are faster: `design all --quick` 64 s (88 s before), the G1 bound 1.2 s per 4000 studies (25 s before), a simulated WP4.3 trial 0.4 s (1.0 s before), the `h3` step without most of its 29 min. The new design with fitted rates needs 9 min of the full `g1` step.
- The README names the policies `dbo_context` and `bo_context`, which use the context variables of dbo-torch 0.3.0.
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
