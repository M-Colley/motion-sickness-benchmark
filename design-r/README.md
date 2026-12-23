# R replication of the design analysis

`crosscheck.R` repeats a part of `msbench design` in R from the data that Python exports.
The two implementations exchange data, never seeds.
The script reads `<out>/crosscheck/data/*` and the thresholds of the WP2.3 decision in `<out>/g1_thresholds.csv`.
Some of these data are results of Python: the thresholds, the forecast scores and onsets of WP1.3, the log build-up rates of WP2.3 and the reading outcomes of WP4.3.

## Run

1. Create the exchange data and the Python results with `msbench design all --out <out>` (add `--quick` for a short run).
2. Install the R packages with `Rscript -e 'renv::restore(lockfile = "renv.lock", library = .libPaths()[1])'` in this folder.
3. Run `msbench design crosscheck --out <out>`, or call `Rscript crosscheck.R <absolute path of out>` from this folder.

`msbench design crosscheck` runs the script and compares its tables with the Python tables.
The report is `<out>/crosscheck/crosscheck.md`.
R writes one file per table to `<out>/crosscheck/r/`, with the file names, key columns and value columns of `TABLES` in `src/msbench/design/crosscheck.py`.

## What is checked

| table | quantity | R implementation |
|---|---|---|
| `h3_grid`, `h3_n_required` | power of the paired non-inferiority and superiority tests, required n | `pt(..., ncp)` and the normal approximation |
| `h1_precision`, `h1_false_alarms` | interval half-widths and Poisson limits | normal and Wilson formulas, design effect, `qchisq` |
| `load` | road load of the three studies | arithmetic on `planning.json` |
| `h3_reps_stats`, `h3_reps_power` | paired t statistics and rejection shares on shared replicates | `t.test`-equivalent formulas |
| `g1_reps` | method-of-moments and REML variance components on shared replicates | own implementation of `g1.moments`, `lme4::lmer` |
| `g1_t_pass` | G1 threshold for error-free rates (design `proposed`) | own simulation of 20000 studies per day-to-day SD |
| `wp43_journeys` | period, sequence, journey-mean MISC and stop of every journey | built from the tables of the study folder |
| `wp43` | paired tests, mixed models, Cox model, Kaplan-Meier medians | `t.test`, `lme4`, `survival::coxph` and `survfit` on the journey table of R |
| `wp23` | moments, bootstrap upper bound, G1 decision, REML | own implementation of `g1.benefit_upper_bound`, `lme4` |
| `wp13` | threshold choice, warned onsets, false alarms, McNemar test, forecast error | own implementation of `wp13.evaluate` |

## What is not repeated

The comparison cannot find an error in these steps:

- the simulated studies, with their routes, ratings and reading events;
- the models fitted to ratings, which give the forecast scores of WP1.3 and the log build-up rates of WP2.3;
- the reading outcomes in `task_summary.csv`;
- the G1 thresholds for fitted rates (design `registered_fit`), the cut-off `benefit_cutoff`, and the tables of power, interim look and n-of-1 choice;
- the simulated power of H3 (`h3_simulated.csv`) and `msbench design replicate`;
- quantities that need the simulation truth (`r_log_rate_truth`).

## Tolerances

Analytic values must agree within 5e-4 absolute.
The threshold in `g1_t_pass` comes from a separate simulation in each language. The two values must agree within four standard errors of their difference.
All other values must agree within 1e-4 relative, with an absolute floor of 1e-6.

## Choices that matter

The person-by-cue variance is fitted as `(1 | participant) + (0 + is_cue | pc_group)` with `pc_group = interaction(participant, condition)`.
This equals the statsmodels `vc_formula` `{"pc": "0 + is_a + is_b"}` with one shared variance.
All REML fits use the `bobyqa` optimiser with `maxfun = 1e5`.
The Kaplan-Meier median is the first event time with S(t) below 0.5 - 1e-9.
The tolerance is needed because S(t) is a rounded product. `SurvfuncRight.quantile` of statsmodels 0.15.0 has none and returns the event before if S(t) equals 0.5.
Thresholds are rounded as `round(x * 100) / 100`, which is the numpy rounding.

## Packages

`DESCRIPTION` lists the direct dependencies and `renv.lock` records the versions used.
The project is not activated with renv, so the script runs with any library that holds these packages.
