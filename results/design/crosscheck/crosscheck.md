# Crosscheck of the Python and R implementations

Outcome: **PASS**

Analytic values: absolute difference at most 0.0005. Other values: relative difference at most 0.0001 (absolute floor 1e-06).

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
| load | value | 15 | 0 | 4.55e-06 |  |
| h3_reps_stats | t_ni | 500 | 0 | 4.99e-06 |  |
| h3_reps_stats | t_sup | 500 | 0 | 5e-06 |  |
| h3_reps_power | value | 3 | 0 | 0 |  |
| g1_reps | var_pc_mom | 200 | 0 | 4.85e-07 |  |
| g1_reps | var_day_mom | 200 | 0 | 4.92e-07 |  |
| g1_reps | delta_mom | 200 | 0 | 4.8e-07 |  |
| g1_reps | var_pc_reml | 200 | 0 | 5.04e-07 |  |
| g1_reps | var_day_reml | 200 | 0 | 5.01e-07 |  |
| wp43 | value | 34 | 0 | 0.000357 |  |
| wp23 | value | 14 | 0 | 4.47e-07 |  |
| wp13 | value | 21 | 0 | 4.78e-07 |  |
