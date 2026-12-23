# Crosscheck of the Python and R implementations

Outcome: **PASS**

Analytic values: absolute difference at most 0.0005. Other values: relative difference at most 0.0001 (absolute floor 1e-06). `g1_t_pass` comes from separate simulations: difference at most 4 standard errors.

| table | column | values | failed | largest difference | failing keys |
|---|---|---|---|---|---|
| h3_grid | power_ni_t | 275 | 0 | 4.99e-07 |  |
| h3_grid | power_ni_normal | 275 | 0 | 4.99e-07 |  |
| h3_grid | power_sup_t | 275 | 0 | 7.78e-08 |  |
| h3_n_required | n_required | 30 | 0 | 0 |  |
| h1_precision | half_width_normal | 10 | 0 | 4.63e-07 |  |
| h1_precision | half_width_wilson | 10 | 0 | 3.7e-07 |  |
| h1_false_alarms | rate_lo | 4 | 0 | 4.65e-07 |  |
| h1_false_alarms | rate_hi | 4 | 0 | 3.83e-06 |  |
| load | value | 19 | 0 | 4.55e-06 |  |
| h3_reps_stats | t_ni | 500 | 0 | 4.99e-06 |  |
| h3_reps_stats | t_sup | 500 | 0 | 5e-06 |  |
| h3_reps_power | value | 3 | 0 | 0 |  |
| g1_reps | var_pc_mom | 200 | 0 | 4.85e-07 |  |
| g1_reps | var_day_mom | 200 | 0 | 4.92e-07 |  |
| g1_reps | delta_mom | 200 | 0 | 4.8e-07 |  |
| g1_reps | var_pc_reml | 200 | 0 | 4.94e-07 |  |
| g1_reps | var_day_reml | 200 | 0 | 4.98e-07 |  |
| g1_t_pass | t_pass | 2 | 0 | 0.000195 |  |
| wp43_journeys | period | 215 | 0 | 0 |  |
| wp43_journeys | misc | 215 | 0 | 3.33e-12 |  |
| wp43_journeys | stopped | 215 | 0 | 0 |  |
| wp43_journeys | crs | 215 | 0 | 0 |  |
| wp43 | value | 35 | 0 | 0.000458 |  |
| wp23 | value | 15 | 0 | 2.59e-07 |  |
| wp13 | value | 21 | 0 | 4.07e-07 |  |
