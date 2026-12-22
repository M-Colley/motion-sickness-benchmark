# motion-sickness-benchmark

An open benchmark for motion sickness models. It has two tracks.

1. **Prediction.** Every model of [motion-sickness-models](https://github.com/M-Colley/motion-sickness-models) is scored on open datasets, always on participants the model has not seen.
2. **Closed loop.** Optimisers choose a mitigation cue for virtual passengers whose sickness accumulates during the journey. This tests whether an optimiser copes with an objective that moves because of its own choices.

Datasets are plug-ins. A new dataset needs either a folder of CSV files or a small Python class, and every model, protocol and figure then runs on it without further changes ([docs/adding-a-dataset.md](docs/adding-a-dataset.md)).

## Install and run

```bash
git clone https://github.com/M-Colley/motion-sickness-benchmark
cd motion-sickness-benchmark
pip install "motion-sickness-models[fast] @ git+https://github.com/M-Colley/motion-sickness-models"
pip install -e ".[dev]"

# AutoGluon baseline only (Python 3.12 or 3.13; a separate environment avoids its version pins)
pip install -e ".[automl]"

# closed-loop track only (dbo-torch is installed from GitHub, PyPI does not carry it)
pip install "dbo-torch @ git+https://github.com/M-Colley/dbo-torch"
pip install -e ".[closedloop]"

msbench list                       # datasets and models
msbench run --out results/prediction        # prediction track on all datasets, models and baselines
# the tables below: all five datasets with the AutoGluon baseline, about 80 min
# (half of it is oman_power|exposure on agulhas_winter2022)
msbench run --tiers published structure automl --out results/prediction
msbench population                 # individual parameters and cue effects from open data
python -m msbench.closedloop.experiment --scenarios base marginal strong gated long --n 48   # closed-loop track, all tables
msbench figures                    # figures from the result tables
```

Raw data are downloaded from the original repositories on first use, verified against SHA-256 checksums, and cached (`MSBENCH_DATA` overrides the location). Nothing is redistributed. The closed-loop track needs the `closedloop` extra (PyTorch, BoTorch, [dbo-torch](https://github.com/M-Colley/dbo-torch)).

## Data

A systematic search of eight research-data indexes (27 November 2026) found no open dataset that pairs recorded six-degree-of-freedom vehicle motion with sickness ratings of individual passengers on the road. Five datasets are integrated, 104 participants and 413 sessions in total. [docs/datasets.md](docs/datasets.md) lists them with licences, caveats, the datasets that are not yet integrated, and the data that are not open.

| id | N | setting | motion input | ratings |
|---|---|---|---|---|
| `atdoms` | 17 | simulator, 0.3 Hz fore-aft oscillation at four amplitudes | reconstructed from the protocol | MISC every 30 s |
| `reuten_cues` | 24 | linear sled, anticipatory versus control cues | on and off times only | MISC every 60 s |
| `ludicrous_speed` | 17 | passenger car with VR headset and reading task | longitudinal acceleration from 1 Hz speed | MISC dial |
| `hold_me_tight` | 30 | passenger car, cornering, active seat belt | per-minute statistics | FMS every minute |
| `agulhas_winter2022` | 16 | research vessel, 20-day voyage through open water and ice | weighted vertical acceleration per 5 min | illness rating 0 to 3, self-initiated |

The results below cover all five datasets (104 participants). Forecasts need two ratings a fixed horizon apart with no switch of the motion between them. The sparse, self-initiated ratings of `agulhas_winter2022` give none, so the forecast results cover the first four datasets.

## Prediction track

**Entrants.** A drive source (a model's conflict or weighted acceleration, a recorded motion feature, or the bare exposure indicator), an accumulator, and a link to the rating scale. Two tiers are scored. The *published* tier uses every model preset with its published parameters, once unchanged where the model already predicts the dataset's scale (`@zero_shot`) and once with a two-parameter link fitted on the training participants. The *structure* tier fits all parameters of each accumulator structure on the training participants, so structures compete on equal terms. The *automl* tier runs AutoGluon-Tabular (`autogluon_tabular`, `medium_quality` preset) on the inputs that the fitted entrants receive. Each rating is one row, with the current value, the integral since the start and two leaky integrals (60 s and 600 s) of every drive source as features. Every feature uses the input strictly before the rating, and participant identity, condition labels and questionnaire scores are no features. It is trained once per held-out participant, and its predictions pass through the same protocols ([src/msbench/automl.py](src/msbench/automl.py)).

**Fitting.** Fitted parameters minimise the squared error on the ratings of the training participants (bounded least squares, `scipy.optimize.least_squares`). The bounds are those that msmodels declares. For `oman_hill` and `oman_power` they are the search ranges of Inoue et al. (2025, Table 2), and the fast time constant must not exceed the slow one. The optimiser keeps this order: it moves the slow time constant and the position of the fast one between its lower bound and the slow one. Every fit starts from the declared parameter values and from two random perturbations of them. A fit with time constants also starts from seven points that spread each time constant over its bounds. The solution with the lowest training error is kept. With the first three starts alone and the earlier bounds, 243 of the 1610 fits on the four datasets end more than 0.01 % above the lowest training error of 17 starts. `msbench run --spread 0` applies that rule.

**Protocols.** `lopo` holds out one participant and predicts them with no personal information. `personal` adds one personal gain estimated from the held-out participant's other sessions. It scores the participants with at least two sessions. `forecast` updates a personal gain from the ratings of the running session and predicts the rating 2, 5 and 10 min ahead. A pair of current and target rating counts if the motion does not switch on or off between them. A rating at the moment of a switch is thus a target of the phase before it and a start for the phase after it.

**Baselines.** `baseline_clock` (elapsed time), `baseline_exposure_time` (time in motion), the AutoGluon regressor of the *automl* tier, and for forecasts persistence (the current rating).

Full tables: [results/prediction/LEADERBOARD.md](results/prediction/LEADERBOARD.md). Each table gives the paired difference in RMSE to the clock baseline with a bootstrap interval over participants, and marks the *top group*: the entrants whose paired difference to the best entrant has an interval that includes zero. The best entrant has the lowest error among the entrants that cover all participants of the table. Entrants with fewer participants stand at the end of the table. The order inside the top group is not supported by the data. The numbers below are in [results/prediction/key_numbers.csv](results/prediction/key_numbers.csv). The repository holds summary tables only. `msbench run` regenerates the per-participant scores, fits and predictions.

### Result 1: the person matters more than the model

![RMSE relative to the clock baseline](results/figures/personalisation.png)

| dataset | clock, group level | best entrant, group level | best entrant with personal gain |
|---|---|---|---|
| `atdoms` (MISC) | 1.80 | 1.57 (-13 %) | 1.31 (-17 % further) |
| `reuten_cues` (MISC) | 1.80 | 1.77 (-2 %) | 1.24 (-30 % further) |
| `ludicrous_speed` (MISC) | 1.04 | 0.95 (-8 %) | 0.65 (-32 % further) |
| `hold_me_tight` (FMS) | 3.20 | 3.18 (-0.5 %) | 2.49 (-22 % further) |
| `agulhas_winter2022` (illness 0 to 3) | 0.41 | 0.41 (0 %) | 0.32 (-23 % further) |

RMSE on held-out participants in rating points. The best entrant is selected on the test scores, so the model column is an upper bound on what model choice achieves.

- For an unseen passenger, the best of all published and fitted models lowers the error of a clock by 0 to 13 %. On `agulhas_winter2022` no entrant beats the clock without personal information.
- One personal gain lowers it by a further 17 to 32 %. On the ship, the measured motion matters only once the person is known: with a personal gain, the entrants driven by the weighted vertical acceleration beat the clock (0.32 against 0.35, paired difference -0.03 [-0.05, -0.01]), and the entrants driven by exposure time alone do not.
- On `atdoms`, Oman two-path dynamics with an output power law score best (RMSE 1.57 to 1.62), ahead of leaky dose (1.71), the two-path variant with a Hill-saturated input under its published parameters (1.73), Hill saturation with a second-order lag (1.75) and energy dose without recovery (1.93). In paired comparisons on the same participants, four models and the AutoGluon baseline form the top group of the leaderboard: the data do not separate them from the best entrant. Each of them beats the clock by 0.18 to 0.22 rating points.
- Fitted with its fast time constant at or below its slow one, the Hill-saturated variant scores 1.84 to 1.85 on `atdoms` and no longer beats the clock (1.80). Without this order its fits made the fast path the slower one and scored 1.72 to 1.73.
- The three subjective-vertical-conflict presets give the same score on `atdoms` (1.75). The motion has one axis and one frequency, so perception stages cannot be told apart after calibration. No open dataset can currently discriminate them.
- The dose value of ISO 2631-1 is defined for vertical motion and is zero for the four road, sled and simulator datasets, whose motion is horizontal. On the ship it applies, and the W_f-weighted vertical acceleration of `agulhas_winter2022` is one of its drive sources.

### Result 1b: a generic AutoML regressor does not beat the models

AutoGluon-Tabular gets the inputs of the fitted entrants and is scored under the same protocols. RMSE on held-out participants; in brackets the paired difference to the best entrant of the table with its 95 % interval.

| dataset | best entrant, group level | AutoGluon, group level | best entrant with personal gain | AutoGluon with personal gain |
|---|---|---|---|---|
| `atdoms` | 1.57 | 1.61 (+0.04 [-0.04, +0.13]) | 1.31 | 1.43 (+0.12 [+0.05, +0.21]) |
| `reuten_cues` | 1.77 | 1.77 (+0.01 [-0.02, +0.03]) | 1.24 | 1.33 (+0.09 [+0.01, +0.18]) |
| `ludicrous_speed` | 0.95 | 1.07 (+0.11 [-0.15, +0.41]) | 0.65 | 0.70 (+0.05 [-0.03, +0.14]) |
| `hold_me_tight` | 3.18 | 3.22 (+0.03 [-0.15, +0.22]) | 2.49 | 2.98 (+0.50 [+0.03, +1.21]) |
| `agulhas_winter2022` | 0.41 | 0.42 (+0.00 [-0.03, +0.04]) | 0.32 | 0.33 (+0.01 [-0.01, +0.03]) |

- At group level, AutoGluon is in the top group on all five datasets and beats the clock on `atdoms` only (-0.18 [-0.28, -0.08]). It is the best entrant on none of them.
- With a personal gain, it falls behind the best entrant on three datasets. The personal gain multiplies the prediction. This suits an accumulator, whose prediction starts at zero and scales with susceptibility, better than a regressor whose prediction carries an offset.
- Anchored forecasts 10 min ahead are level with or worse than `oman_power|exposure`: 1.42 against 1.40 on `atdoms`, 1.87 against 1.79 on `reuten_cues`, 0.35 against 0.33 on `ludicrous_speed` and 2.48 against 2.26 on `hold_me_tight` (MAE).
- With the information that these open datasets carry (motion or exposure, no personal covariates, 16 to 30 participants), a flexible regressor finds no structure beyond what the accumulators capture.

### Result 2: forecasts beat persistence, onset detection does not

![Forecast error against horizon](results/figures/forecast.png)

One fixed entrant (`oman_power|exposure`, anchored on the current rating, personal gain updated during the session) against persistence, mean absolute error in rating points:

| dataset | 2 min | 5 min | 10 min |
|---|---|---|---|
| `atdoms` | 0.59 vs 0.69 | 0.93 vs 1.21 | 1.40 vs 1.76 |
| `reuten_cues` | 0.97 vs 1.31 | 1.20 vs 1.95 | 1.79 vs 2.56 |
| `hold_me_tight` | 0.98 vs 1.14 | 1.53 vs 2.01 | 2.26 vs 3.10 |
| `ludicrous_speed` | 0.21 vs 0.15 | 0.39 vs 0.28 | 0.33 vs 0.28 |

The forecast lowers the error of persistence by 14 to 26 % at 2 min and by 20 to 30 % at 10 min on three datasets. It is worse than persistence on `ludicrous_speed`, where ratings stayed near zero. As a detector of a rating of 4 or more five minutes ahead, the forecast reaches an AUC of 0.71 to 0.84, against 0.76 to 0.81 for the current rating alone. The motion in all four datasets is stationary within a session, so none of them can show what a forecast gains from knowing the road ahead.

### Result 3: what open data say about individual parameters and cue effects

`msbench population` writes [results/population](results/population).

- Oman dynamics fitted to each `atdoms` participant give median time constants of 55 s and 648 s. Irmak et al. (2022) report 66 s and 502 s for the same recordings. The median gain differs (27 against 71), and 4 of 17 individual fits end at a parameter bound. Gain and slow time constant are weakly identified from four sessions per person.
- In `reuten_cues`, anticipatory cues lowered the mean rate of symptom build-up by 11 % for both modalities. With the cue, 29 % (audio) and 26 % (vibrotactile) of participants built up symptoms faster than with the control cue.
- The individual cue effects spread with a standard deviation of 0.61 (audio) and 0.48 (vibrotactile) on the log ratio of rates. The two control sessions of the same person, run on different days, spread with 0.62, which is a day-to-day SD of 0.44 per session. This noise explains the whole spread of the difference between the two cues: the estimated SD of the person-by-cue effect is 0, with a 95th percentile of 0.11 over bootstrap samples ([day_to_day_variation.csv](results/population/day_to_day_variation.csv)). The data therefore do not show that people differ in how much a cue helps them. A design that can show it needs repeated identical sessions.
- Susceptibility itself is stable: the rank correlation of a person's rate between the two control sessions is 0.86.

## Closed-loop track

**Task.** A journey is a sequence of 2 min trials. In each trial the road provokes the passenger with a known amplitude, a policy chooses a cue intensity between 0 and 1, and the passenger reports an integer sickness rating and a disruption rating. The cost of a trial is sickness plus disruption. Three properties make the task different from ordinary human-in-the-loop optimisation: the rating reads out an accumulating state, a poor trial raises that state for the rest of the journey, and the drift of the objective is caused by the policy's own choices and by the road.

**Virtual passengers.** Sickness follows Oman two-path dynamics with per-person parameters resampled from the `atdoms` fits. A cue of intensity `x` removes the fraction `efficacy * x^shape` of the drive and costs `disruption * x^2`. Efficacy is normal with mean 0.3 and SD 0.2, clipped to [-0.2, 0.8], so some passengers get worse with the cue. Ratings carry Gaussian noise (SD 0.5) and are rounded. These cue assumptions are ours. They lie between the 11 % reduction in the open sled data and the 40 % reported for vibrotactile cues on the road.

**Scenarios** (48 passengers each): `base`; `marginal`, where disruption is of the same order as the benefit; `strong`, with mean efficacy 0.5; `gated`, where efficacy decays as sickness builds up; `long`, with 40 instead of 20 trials.

**Policies.** Fixed references (no cue, half, full, random), stationary BO and [dbo-torch](https://github.com/M-Colley/dbo-torch) on the cost level and on the cost increment, a GP conditioned on the last rating and the upcoming provocation, and a mechanistic learner that updates a weighted set of model parameters from every rating and chooses the cue by simulating the coming trials.

![Regret per trial by policy and scenario](results/figures/closedloop.png)

Regret per trial against a clairvoyant reference, in rating-equivalent units (lower is better; [results/closedloop/summary.csv](results/closedloop/summary.csv)):

| policy | base | strong | marginal | gated | long | mean |
|---|---|---|---|---|---|---|
| mechanistic learner, plans to journey end | 0.22 | 0.43 | 0.08 | 0.08 | 0.25 | 0.21 |
| fixed half intensity | 0.19 | 0.28 | 0.24 | 0.17 | 0.21 | 0.22 |
| BO on cost increment | 0.23 | 0.33 | 0.21 | 0.17 | 0.29 | 0.25 |
| state-conditioned GP | 0.23 | 0.33 | 0.25 | 0.18 | 0.26 | 0.25 |
| dbo-torch on cost increment | 0.24 | 0.35 | 0.22 | 0.19 | 0.30 | 0.26 |
| BO on cost level | 0.26 | 0.32 | 0.25 | 0.21 | 0.28 | 0.26 |
| random intensity | 0.27 | 0.34 | 0.39 | 0.25 | 0.27 | 0.30 |
| dbo-torch on cost level | 0.31 | 0.40 | 0.29 | 0.26 | 0.35 | 0.32 |
| no cue | 0.36 | 0.72 | 0.14 | 0.12 | 0.44 | 0.35 |
| full cue | 0.50 | 0.30 | 1.18 | 0.66 | 0.43 | 0.62 |

The tables in `results/closedloop` are the output of the command above, with the package versions listed in [run_info.json](results/closedloop/run_info.json). The optimiser policies follow the versions of PyTorch, BoTorch and dbo-torch to the last digit, so other versions give slightly different journeys. BoTorch redraws poor restart points only when it can record one of its own warnings. A launch with `-W ignore` therefore changed about 30 % of the optimiser journeys in an earlier version of these tables. The policy now pins the warning filter, and a test checks that both ways of launching give the same journey. The same code and package versions did not reproduce all journeys of the previous tables (28 November 2026) on 1 December 2026. Of the 240 journeys per policy, 52 to 120 of the four optimiser policies differed, and their mean regret per trial moved by at most 0.02 per scenario. The other policies reproduced every journey except two of `greybox_design`. The cause is not known.

### Can dbo-torch be used on this moving target?

Not as it stands. Paired differences on the same passengers with 95 % bootstrap intervals are in [results/closedloop/paired.csv](results/closedloop/paired.csv).

1. **On the cost level, dbo-torch detects the drift and still does worse than stationary BO.** It fitted a decay of 0.92 to 0.96 per trial, and the decay was below 0.99 in 96 to 100 % of journeys. Its cost per trial was higher than that of stationary BO in all five scenarios, by 0.04 to 0.08 rating points (every interval excludes zero, 69 to 81 % of passengers). Discounting old trials leaves too few of the 20 to 40 observations to locate a good intensity.
2. **On the cost increment the drift disappears.** Feeding the change in rating instead of its level made the target nearly stationary (median decay 0.999 to 1.000), and dbo-torch then behaves like stationary BO. Differencing is the cheapest way to use either optimiser here.
3. **No black-box optimiser beat a fixed mid-intensity cue.** Of the 25 paired comparisons between the five optimisers and the fixed cue, none favours an optimiser and 12 favour the fixed cue. BO on the increment was level with the fixed cue in four scenarios and worse in the long one (+0.08, interval 0.01 to 0.16). With an integer rating per trial, 20 to 40 trials do not carry enough information to tune one continuous parameter per person.
4. **The reasons are structural.** The drift follows the exposure and the optimiser's own choices, which a kernel in time cannot represent (the dbo-torch README names this case as a misspecification). The budget is a quarter to a half of the 80 iterations of the published validation. The dbo-torch policies in the table give `suggest()` no context, so they cannot use the state estimate or the route preview.

What could make it usable: the state estimate and the upcoming provocation as context variables, a mechanistic mean function, and a time index that spans a passenger's journeys. dbo-torch 0.3.0 accepts context variables (`suggest(context=...)`). The policies `dbo_context` and `bo_context` (decay rate fitted, and fixed at 1) pass the last rating and the provocation of the coming trial. They run only when `--policies` names them, and the tables hold no runs of them.

### What the mechanistic learner shows

- It is the only policy that beat no cue in all five scenarios (0.03 to 0.29 rating points per trial), and it has the lowest mean regret. It did not beat the fixed mid-intensity cue where the cue helped most (`strong`: +0.15, interval 0.07 to 0.24).
- Within one journey it identifies a passenger's **susceptibility**: the correlation between estimated and true gain is 0.6 after 10 trials and 0.75 after 20 ([identification.csv](results/closedloop/identification.csv)).
- It does **not** identify a passenger's **cue efficacy** within a journey. With an on-off contrast in every trial, the correlation between estimated and true efficacy is 0.2 to 0.3 after 20 trials and 0.47 after 40, and the estimate is no more accurate than the prior mean.
- Spending six trials on a designed contrast before exploiting did not pay within 20 trials.

The learner assumes population time constants and a linear cue response, while the passengers have their own. Its rating model and its 400 parameter samples are simple. A better estimator will do better, and the numbers above are a baseline for it.

### Cross-model test: which parts of personalisation help

`msbench.closedloop.crossmodel` asks whether a mechanistic controller still helps when the passenger follows a different sickness model than the controller assumes. Virtual passengers follow one of four generators: the Oman model with individual fits (the controller's own structure), Oman's model with a Hill nonlinearity, the Hill and second-order lag accumulation of the subjective vertical conflict models, and a first-order leaky dose. Every generator is scaled to the cue-free severity of an individually fitted Oman passenger. Two cue families differ in efficacy by a person effect and a person-by-cue effect (`sigma_pc`), and a day effect varies sickness between journeys. The controller plans with the population mean of the disruption weight, because a road study collects no per-trial disruption rating. Its planner sets the intensity of the coming trial and one intensity for the rest of a 10-min horizon, so it can switch the cue off on a calm stretch and on before a provoking one.

```bash
python -m msbench.closedloop.crossmodel --n 500 --sigma-day 0.3                    # main grid
# arms of a road trial, per route type (mixed, planned, default) and disruption weight (0.4, 0.85)
python -m msbench.closedloop.crossmodel_arms --n 500 --route mixed --d-prior 0.4 \
    --out results/crossmodel_arms_mixed_d0.4
```

The generators differ in how much the always-on cue lowers the journey-mean rating. Relative to no cue, the reduction is 14 to 16 % for Hill-lag2, 23 to 24 % for Oman, 29 to 31 % for the leaky dose and 47 to 52 % for OmanHill (`full_misc_reduction` in the `crossmodel_arms` tables, three route types). In the open sled data, the cues lowered the rate of symptom build-up by 11 %. The three generators nearest to this value ([results/crossmodel/summary.csv](results/crossmodel/summary.csv), 500 passengers per condition) show:

- Tracking the passenger's state within the journey performs like the best fixed setting of the cue on routes without calm stretches (within 0.03 rating points per trial).
- Personal parameters carried over from four earlier journeys make the controller worse in 8 of 9 conditions, by up to 0.06 rating points per trial. Starting each journey from the population prior is better.
- At `sigma_pc = 0.1`, three learning journeys do not identify which of two cue families helps a passenger (correlation 0.00 to 0.18 between estimated and true efficacy difference). Learning costs up to 0.08 rating points per trial and gives no reliable gain afterwards.

`msbench.closedloop.crossmodel_arms` runs the arms of a crossover trial with one cue. The routes are of three types: `mixed` alternates calm (0.1 to 0.3 m/s²) and provoking (1.2 to 2.0 m/s²) stretches of 4 to 10 min, `planned` uses the six routes of the [route library](#route-library), and `default` varies slowly without calm stretches. The table gives, for a disruption weight of 0.4, how much the always-on cue lowers the journey-mean rating, and which share of this benefit each arm keeps and which share of the cue it saves (500 passengers per condition).

| route | sickness model of the passenger | benefit of the always-on cue | controller | on/off controller | constant cue of equal disruption | reactive | risk rule |
|---|---|---|---|---|---|---|---|
| `mixed` | leaky dose | 0.80 | 94 / 29 % | 92 / 36 % | 79 / 23 % | 40 / 62 % | 15 / 91 % |
| `mixed` | OmanHill | 1.22 | 99 / 20 % | 99 / 20 % | 89 / 16 % | 55 / 58 % | 12 / 96 % |
| `mixed` | Hill-lag2 | 0.24 | 17 / 83 % | 1 / 100 % | 19 / 79 % | 4 / 93 % | 2 / 99 % |
| `mixed` | Oman (the controller's own) | 0.56 | 87 / 38 % | 85 / 47 % | 73 / 29 % | 39 / 67 % | 15 / 92 % |
| `planned` | leaky dose | 1.07 | 95 / 8 % | 99 / 3 % | 93 / 7 % | 53 / 49 % | 26 / 79 % |
| `planned` | OmanHill | 1.89 | 100 / 0 % | 100 / 0 % | 100 / 1 % | 64 / 46 % | 15 / 91 % |
| `planned` | Hill-lag2 | 0.39 | 18 / 75 % | 0 / 99 % | 19 / 74 % | 15 / 74 % | 7 / 94 % |
| `planned` | Oman (the controller's own) | 0.74 | 69 / 36 % | 83 / 26 % | 69 / 34 % | 46 / 58 % | 25 / 82 % |

- **Timing helps only where calm and provoking stretches alternate.** There, the controller lowers the rating by 0.08 to 0.13 points against a constant cue of equal disruption cost, in the three models in which the cue works. On the planned routes this difference is at most 0.02 points, and route preview adds nothing. The lowest provocation over two minutes is 0.74 m/s² on these routes, because the route model stops at every tagged node that faces the direction of travel.
- **Graded intensity adds little.** Switching the cue on and off keeps nearly the same benefit and saves as much cue or more on alternating routes.
- **The controller is no use where the cue hardly works.** For the Hill-lag2 passenger, it saves 83 % of a cue that lowers the rating by 0.24 points, and gives up most of this benefit.
- **The risk rule of WP3.2 is not this controller.** The lowest intensity that keeps the forecast probability of a rating above 6 at or below 0.05 keeps 2 to 26 % of the benefit. Its cost against the always-on cue is 0.23 to 1.61 points, against a non-inferiority margin of 0.4.
- With the population-mean disruption weight of 0.85 (`--d-prior 0.85`), the controller saves more cue and keeps less of the benefit ([mixed](results/crossmodel_arms_mixed_d0.85/summary.csv), [planned](results/crossmodel_arms_planned_d0.85/summary.csv), [default](results/crossmodel_arms_default_d0.85/summary.csv)).

Versions before 0.3.0 gave the saving as 29 to 83 %. That range included the controller's own model and left out OmanHill. Across the three other models, the saving on alternating routes is 20 to 83 % for 0.01 to 0.20 points more sickness.

### Vision figure

![Vision figure](results/figures/vision_journey.png)

We simulated one passenger over 24 trials of 2 min. The controller switches the cue on when the forecast probability of MISC above 6 exceeds 0.05. The markers show the forecast of the level at the end of each trial, as mean and 90 % interval. Against an always-on cue, it saves 58 % of the cue at a mean MISC 0.58 higher. These numbers come from one passenger. The table above gives the results over 500 passengers.

`msbench figures vision` redraws it in under 10 s. The plotted data are in [vision_journey.csv](results/figures/vision_journey.csv), the settings in [run_info.json](results/figures/run_info.json). The controller is `risk_bounded` in `closedloop/policies.py`. It is not part of the default policy set.

## Design analysis

`msbench design` computes the sample sizes, power, gate thresholds and road load of the CALM-RIDE road studies (WP1.3, WP2.3, WP4.3). The commands read the planning values from [`src/msbench/design/planning.toml`](src/msbench/design/planning.toml). Keys with the comment `recorded only` document the plan and enter no calculation. The passenger model of the simulated studies (effect of the cue, reading speed, rating noise) is defined in [`simulate.py`](src/msbench/design/simulate.py). An R script ([`design-r/`](design-r/)) repeats the analytic values, the G1 threshold for error-free rates and the statistics of the pre-registered analyses, and `msbench design crosscheck` compares the two languages. R does not repeat the simulated studies, the model fits, the reading outcomes and the other G1 tables ([list](design-r/README.md#what-is-not-repeated)).

```bash
pip install -e ".[design]"
msbench design all --out results/design                 # full run
msbench design all --quick --out results/design-quick   # CI size, under 5 min
msbench design crosscheck --out results/design          # R replication, needs Rscript
msbench design simulate-data --study wp43 --seed 1 --out data/sim/wp43
msbench design replicate --reps 200                    # simulated studies, about 15 min on two cores
```

Steps: `h3` (WP4.3 power), `g1` (WP2.3 gate), `h1` (WP1.3 precision), `load` (road load), `macros`, `simulate-data`, `prereg-check`, `crosscheck`, `replicate` (the pre-registered tests on many simulated studies, not part of `all`), `all`. Each step writes its tables and a `run_info.json` with versions, seed, git commit and parameters to `results/design/`.

### Values of the proposal

`results/design/reproduction.csv` compares every value of the plan (Section 4.2) with the result. `expected.toml` holds the plan's values and is read only for this comparison.

| Quantity | Plan | Tolerance | Result | Reproduced |
|---|---|---|---|---|
| H3 non-inferiority power, t test | 0.790 | ±0.01 | 0.789 | yes |
| same, normal approximation | 0.800 | ±0.01 | 0.800 | yes |
| same at SD 1.29, t test | 0.570 | ±0.01 | 0.572 | yes |
| same at SD 1.29, normal | 0.580 | ±0.01 | 0.583 | yes |
| reading-speed superiority power | 0.990 | ±0.01 | 0.987 | yes |
| joint H3 power, independent outcomes | 0.780 | ±0.02 | 0.778 | yes |
| n for power 0.80, margin 0.4 | 75 | ±1 | 75 | yes |
| n for power 0.80, margin 0.3 | 151 | ±1 | 151 | yes |
| n for power 0.80, margin 0.2 | 467 | ±1 | 467 | yes |
| non-inferiority power at cost 0.20 | 0.390 | ±0.01 | 0.387 | yes |
| H1 half-width, 52 onsets, p 0.5 | 0.140 | ±0.01 | 0.136 | yes |
| same, p 0.7 | 0.120 | ±0.01 | 0.125 | yes |
| H1 half-width, 20 onsets, p 0.5 | 0.220 | ±0.01 | 0.219 | yes |
| same, p 0.7 | 0.200 | ±0.01 | 0.201 | yes |
| G1 pass power, SD_day 0.44, SD_pc 0.4 | 0.700 | ±0.05 | 0.998 | **no** |
| G1 no-benefit power, SD_day 0.44, SD_pc 0 | 0.370 | ±0.05 | 0.819 | **no** |
| G1 pass power, SD_day 0.3 | 0.850 | ±0.05 | 1 | **no** |
| G1 no-benefit power, SD_day 0.3 | 0.850 | ±0.05 | 0.995 | **no** |
| road journeys | 560 | ±0 | 560 | yes |
| participants | 144 | ±0 | 144 | yes |
| sessions | 672 | ±0 | 672 | yes |
| participants with over-recruitment | 173 | ±0.5 | 172.800 | yes |
| driver days, public roads | 336 | ±0 | 336 | yes |
| technician days, public roads | 336 | ±0 | 336 | yes |
| driver days with track | 361 | ±0 | 361 | yes |
| track days | 25 | ±0 | 25 | yes |
| peak driving days per week at UCL (Q3 to Q5), quarters of 13 weeks | 3.100 | ±0.05 | 3.138 | yes |
| same, 11 working weeks | 3.700 | ±0.05 | 3.709 | yes |
| peak driving days per site and week in WP4.3 (Q8 to Q9), quarters of 13 weeks | 2.500 | ±0.05 | 2.492 | yes |
| same, 11 working weeks | 2.900 | ±0.05 | 2.945 | yes |

The road load follows the windows of data collection in the proposal (revision of 17 December 2026): WP1.3 at UCL and WP2.3 at both sites in Q3 to Q5, WP4.3 at both sites in Q8 to Q9. The peak is 3.1 driving days per week at UCL for quarters of 13 working weeks and 3.7 for quarters of 11. It occurs in Q3 to Q5, where WP1.3 and WP2.3 overlap at UCL. Glasgow carries WP2.3 alone in Q3 to Q5 (2.2 and 2.5 driving days per week), so its peak is in Q8 to Q9, where WP4.3 needs 2.5 and 2.9 at each site. `load_sites.csv` lists the peak per site and `load_quarters.csv` the load per site and quarter. `load_peaks.csv` lists the rate per study.

**The G1 powers do not reproduce.** The plan's default decision rules (B1.3) give a pass power near 1 at SD_pc 0.4, because the method-of-moments estimate of the person-by-cue variance is precise at n = 40 with three replicates. The pass power is 0.60 at SD_pc 0.2 and 0.95 at SD_pc 0.3 (SD_day 0.44), so 0.70 lies near SD_pc 0.21. The "no worthwhile benefit" power at SD_pc 0 is 0.82 to 0.90, against 0.37 in the proposal. No single rescaling of SD_pc explains both values. The proposal's numbers came from a simulation whose code is not in either repository. Its definition of SD_pc or of the benefit bound probably differs from the defaults. `g1_power.csv` gives the full grid.

### The pre-registered tests on simulated studies

`msbench design replicate` draws 200 whole studies from the simulation model of `simulate-data` and runs the pre-registered analysis on each of them. The power values above follow from assumed effect sizes. Here, the effects follow from a model of the passenger: Oman dynamics with the individual fits, a day-to-day SD of 0.44, a cue that removes 30 % (SD 10 %) of the drive, and reading that slows by 8 % under the full cue and by 5 % per rating point. The last three values are assumptions. Shares of the 200 studies in which a test succeeds, with 72 participants in WP4.3 and about 38 test journeys for H1 (Monte Carlo error at most 0.035; [replicates_summary.csv](results/design/replicates_summary.csv)):

| Test | plan | alternating route | planned routes |
|---|---|---|---|
| H3: both co-primary tests | 0.78 | 0.15 | 0.02 |
| H3a: MISC, non-inferiority to the always-on cue | 0.79 | 0.54 | 0.52 |
| H3b: comprehension-weighted reading speed above the always-on cue | 0.99 | 0.17 | 0.02 |
| Words per minute above the always-on cue | | 1.00 | 0.08 |
| Productive travel time (last five answers) above no cue | | 0.12 | 0.42 |
| Time before the first MISC rating of 4 above no cue | | 0.74 | 0.91 |
| Journey-mean MISC below no cue | | 0.77 | 0.93 |
| Words read on the journey above no cue | | 0.01 | 0.13 |
| H1 as registered (share of warned onsets) | | 0.01 | |
| Forecast error 10 min ahead below the current rating | | 1.00 | |
| Forecast error 10 min ahead below elapsed time | | 0.94 | |

- **H3 fails because of its outcomes and its routes.** Comprehension from about 35 questions per journey is noisy, and the product with reading speed hides a difference that words per minute shows. On the planned routes, a provoking stretch almost always lies ahead, so the forecast-driven cue is on nearly all the time.
- **Productive travel time ends by chance.** A reader who answers 92 % of the questions correctly throughout falls below 70 % in some run of five answers in 46 % of the journeys (`msbench.design.reading.chance_of_early_end`). The time before the first MISC rating of 4 does not have this error.
- **The adaptive cue buys comfortable time and few additional words.** Against no cue, it adds 3 (alternating) to 5 (planned) minutes before the first rating of 4 to a 30-min journey. The number of words read changes by -1 % and +3 %, because the assumed reading cost of the cue offsets the gain in comfort.
- **H1 fails because every forecaster warns in time.** The conflict forecast warns of 93 % of the onsets and elapsed time with a personal gain of 90 %, so a clear difference is impossible. The conflict forecast also exceeds the limit of one false alarm per 30 min on the test journeys (1.1 on average). The forecast error separates the methods: it is level with the current rating at 2 min (0.67) and about half of it at 10 min (0.86 against 1.61).

### Two-study design

The proposal revision of 22 December 2026 has two road studies in place of three. Study 1 compares three visual cues with no cue (48 participants, four journeys). Study 2 compares the forecast-driven cue with no cue and with the same cue always on (84 participants, three journeys), and its 84 journeys without a cue test the forecast. The hypotheses are simpler: H1 is the forecast error 10 min ahead, H2 is the time before the first MISC rating of 4 against no cue, and H3 is words per minute against the always-on cue.

```bash
for shift in 0 -0.3 -0.6; do
  msbench design replicate --trial-n 84 --test-n 84 --log-rate-shift $shift --routes none \
    --out results/design/two_studies/rate_$shift     # about 10 min each on two cores
done
for preview in 100 160; do
  msbench design replicate --trial-n 84 --studies trial_alternating --preview-s $preview \
    --out results/design/two_studies/preview_$preview
done
```

`--log-rate-shift` moves the mean log build-up rate of the passengers, so fewer of them become sick. The table gives the share of 200 simulated studies in which each test succeeds (`results/design/two_studies/*/replicates_summary.csv`, alternating route). The Monte Carlo error of a share is at most 0.04.

| Test | as fitted (0) | -0.3 | -0.6 |
|---|---|---|---|
| Journey-mean MISC without a cue | 2.15 | 1.65 | 1.28 |
| Share of journeys without a cue that reach MISC 4 | 0.61 | 0.38 | 0.19 |
| Share of journeys without a cue that reach MISC 6 | 0.22 | 0.09 | 0.03 |
| H1: forecast error 10 min ahead below the current rating | 1.00 | 1.00 | 1.00 |
| H1: forecast error 10 min ahead below elapsed time | 0.99 | 0.88 | 0.79 |
| H2: time before the first MISC rating of 4 above no cue | 0.78 | 0.62 | 0.34 |
| Journey-mean MISC below no cue | 0.82 | 0.80 | 0.83 |
| H3: words per minute above the always-on cue | 0.99 | 1.00 | 1.00 |

- **H2 depends on how many passengers become sick, and journey-mean MISC does not.** Study 1 measures this share. If it is below one half, journey-mean MISC should be the primary outcome of H2.
- H2 and H3 both succeed in a share of 0.77 at the fitted rate. The adaptive cue adds 2.9 min before the first rating of 4.
- The forecast-driven arm is the preview rule of `msbench.design.simulate`: the cue is on shortly before and during provoking stretches. A longer preview saves less of the cue, and H3 loses power (second table). The planner of the closed-loop track saves 20 to 36 % on alternating routes with on/off switching, so its weight of disruption needs a value before the registration.
- The simulated passengers follow the model class of the conflict forecaster, so the values for H1 are the best case. The forecasters are trained on 64 journeys without a cue. Study 1 provides 48 such journeys and 144 with a cue.

**Planning values against two published road studies.** The numbers come from the abstracts and from excerpts of the papers. Check them in the full papers before you cite them.

- Kim et al. (2026, [doi 10.1145/3772363.3798367](https://doi.org/10.1145/3772363.3798367)) drove 20 passengers without a cue and with three visual cues. Their condition means and F statistic give an SD of 1.26 MISC points for the difference between two conditions. `planning.toml` uses 1.0, and the simulated trials give 1.20 at the fitted rate. With 48 participants, a paired test (two-sided, 0.05) detects 0.42 points at an SD of 1.0 and 0.52 points at 1.26 with a power of 0.80.
- The same study reports that each passenger's best cue lowers MISC by 0.70 points. The lowest of three equal ratings lies 0.68 points below the rating without a cue at this SD, so the study is no evidence that people need different cues.
- The mean rating of Kim et al. without a cue is 1.75. The simulation gives this mean at a share of about 0.43 of journeys that reach MISC 4 (interpolated between the first two columns). Journey-mean MISC is then the safer primary outcome of H2.
- Koerber et al. (conference abstract, [doi 10.4081/ejtm.2025.14492](https://doi.org/10.4081/ejtm.2025.14492)) stopped rides on public roads at MISC 6, and about 22 % of the rides ended this way. The rides took 40 min on city roads ([project page](https://www.hi-drive.eu/news/carsickness/)). The simulation gives the same share after 30 min at the fitted rate. The fitted rate is therefore at the upper end of what to expect on the road.

```python
from msbench.design.h3 import power_sup
from msbench.design.published import chance_gain_of_best, paired_sd

sd = paired_sd([1.75, 2.06, 1.61, 1.80], n=20, f=0.886)  # 1.26
chance_gain_of_best(3, sd)  # 0.76 below the mean of the three cues
power_sup(48, 0.52 / sd, 0.025)  # 0.80
```

| Preview of the rule | 40 s | 100 s | 160 s |
|---|---|---|---|
| Cue saved against always on | 40 % | 30 % | 20 % |
| H2: time before the first MISC rating of 4 above no cue | 0.78 | 0.87 | 0.78 |
| Journey-mean MISC below no cue | 0.82 | 0.89 | 0.87 |
| H3: words per minute above the always-on cue | 0.99 | 0.96 | 0.68 |
| H2 and H3 together | 0.77 | 0.83 | 0.58 |

`planning.toml`, the pre-registration drafts, the macros and the other tables of this section still describe the plan with three road studies.

### Macros for the proposal

`results/design/numbers.tex` defines one macro per number. After `\input{numbers}` the macros replace the hard-coded numbers below. The files are those named in the build plan (Section 10). The macros not in this table are extras for sensitivity statements.

| Macro | Quantity | Proposal file |
|---|---|---|
| `\powerNI` | H3 non-inferiority power (paired t test) | `section2.2-approach.tex`, `section16-research_human_participation.tex` |
| `\powerNIhighSD` | same at the high SD of the paired difference | `section2.2-approach.tex` |
| `\powerSup` | reading-speed superiority power | `section2.2-approach.tex` |
| `\powerJoint` | joint H3 power, independent outcomes | `section2.2-approach.tex`, `section16-research_human_participation.tex` |
| `\nPlanned` | WP4.3 sample size | `section2.2-approach.tex`, `section16-research_human_participation.tex` |
| `\marginNI` | non-inferiority margin (MISC points) | `section2.2-approach.tex` |
| `\costSim` | comfort cost of the controller in the cross-model simulation | `section2.2-approach.tex` |
| `\sdPaired`, `\sdPairedHigh` | SD of the paired MISC difference and its upper value | `section2.2-approach.tex` |
| `\gonePowerPass`, `\gonePowerNull`, `\gonePowerLowSD` | G1 pass power, "no worthwhile benefit" power, pass power at day-to-day SD 0.3 | `section2.2-approach.tex` |
| `\hOnePrecision`, `\hOneEvents` | H1 half-width and expected onsets, pooled cue-free journeys | `section2.2-approach.tex` |
| `\loadJourneys`, `\loadParticipants`, `\loadSessions`, `\loadParticipantsOver` | road journeys, participants, sessions, participants with over-recruitment | `section8-resources.tex`, `section16-research_human_participation.tex` |
| `\loadDriverDays`, `\loadTrackDays` | driver days on public roads, track days | `section8-resources.tex` |
| `\projectMonths`, `\projectQuarters` | project duration in months and quarters | `section8-resources.tex` |
| `\loadPeakUcl`, `\loadPeakUclTight` | driving days per week at UCL in Q3 to Q5, quarters of 13 and of 11 working weeks | `section8-resources.tex` |
| `\loadPeakGlasgow`, `\loadPeakGlasgowTight` | peak at Glasgow (Q8 to Q9, WP4.3) | `section8-resources.tex` |
| `\loadPeakTrial`, `\loadPeakTrialTight` | driving days per site and week in WP4.3 (Q8 to Q9) | `section8-resources.tex` |

### Assumptions beyond the proposal

`planning.toml` marks each with a comment.

- WP2.3: 5 % of journeys missing at random.
- WP2.3: the between-person SD of the log build-up rate is the SD of `p log(k1)` over the individual Oman fits of `msbench population`.
- WP2.3: cue effect −0.117 in log rate (the 11 % reduction of the sled data) and a habituation trend of −0.03 per journey. With error-free log rates, neither changes the G1 decision, which uses within-person contrasts. With fitted rates, each changes `T_pass` by about 2 %.
- G1 has two sets of thresholds for the planned design. `proposed` uses error-free log rates, as the proposal does. For `registered_fit`, the log rates pass through the rating model of the simulated studies and the registered fit. The WP2.3 analysis uses `registered_fit`, because it works on fitted rates.
- G1 decision rules: the defaults of the build plan (B1.3), because the code of the proposal's G1 simulation is not available. One rule differs: "no worthwhile benefit" compares the bootstrap bound with a calibrated cut-off in place of 0.105. With 0.105, the decision would be wrong in 8 to 28 % of the studies with a true benefit of 0.105 (14 to 43 % with fitted rates).
- Load: the windows of data collection come from the proposal (`[schedule]` in `planning.toml`, revision of 17 December 2026). Each study spreads its driving days evenly over its sites and over the weeks of its window.
- H1: one-sided level 0.05 for the comparisons with the baselines and an earliest valid alarm 10 min before onset (`TODO(PI)` in `planning.toml`).

### Pre-registration drafts

[`src/msbench/design/prereg/`](src/msbench/design/prereg/) holds drafts for WP1.3, WP2.3 and WP4.3 with the headings of the OSF Preregistration template. `msbench design prereg-check` runs each pre-registered analysis on a simulated dataset in the plug-in folder format and writes `prereg_check/<study>.md`. Open choices are marked `TODO(PI)`.

## Route library

The route library plans real routes on OpenStreetMap data and computes the horizontal acceleration, the provoking stretches and the predicted sickness that a passenger meets on each of them. The closed-loop track and the passenger kit use these profiles as route preview. The code is in `src/msbench/routes/`, and the parameters are in one file, `src/msbench/routes/config.toml`.

```bash
pip install -e ".[routes]"          # osmnx, geopandas, shapely, pyproj, matplotlib, pyyaml
msbench routes build                # routes/candidates/*.yaml -> results/routes/ (needs the network; cached in .cache/osmnx)
msbench routes build --offline-graph path/to/area.osm   # OSM XML (drivable ways only) or GraphML instead of the download
msbench routes synthetic --route L1 --out drives/L1     # synthetic drive in the kit folder format
msbench routes validate --route L1 --drive drives/L1    # compare a recorded drive with the plan
```

The core install does not import these packages, and `msbench routes` stops with an install hint when one is missing. The functions that use a built route need only the core install.

```python
from msbench.routes import load_route, preview, time_to_next_provoking, trial_amplitudes

route = load_route("results/routes/ucl/L1.csv")
preview(route, t_now=300.0, horizon_s=40.0)  # DataFrame[t, ax, ay], t in seconds ahead
time_to_next_provoking(route, t_now=300.0)  # seconds, 0 inside a stretch, inf if none follows
trial_amplitudes(route, trial_s=120.0)  # RMS of the band-passed acceleration per trial, m/s^2
```

**Method.** For each candidate (`routes/candidates/<site>_<id>.yaml`) we download the drivable network with osmnx and route through the waypoints with `osmnx.routing.shortest_path` on edge length. A waypoint with an OSRM `bearing` snaps to the carriageway that runs in that direction. We join the edge geometries in EPSG:27700 and resample them every 1 m with shapely. The curvature is the derivative of the heading, smoothed by a Savitzky-Golay filter over 15 m (`scipy.signal.savgol_filter`). At a vertex inside a bend (a turn below 30°, in the same direction as a neighbouring vertex that turns by more than 1°) the heading change is first spread over the adjacent half segments, so that vertices farther apart than the window do not give separate curvature peaks. The speed is the lowest of the speed limit (the `maxspeed` tag, otherwise a default by road type, 20 mph at UCL), the lateral cap `sqrt(2.0 / |kappa|)` m/s, and zero at nodes tagged `stop` or `traffic_signals`. Nodes tagged `give_way` cap the speed at 4 m/s. Both rules skip a node on a two-way road whose `traffic_signals:direction` or `direction` tag names the opposite direction of travel; `summary.csv` counts these nodes in `n_opposite_control`. A forward and a backward pass keep the acceleration below 1.5 m/s² and the braking below 2.5 m/s². A stop lasts 3 s at a stop sign and 10 s at a signal. We integrate to time, resample to 10 Hz and build the motion with `msmodels.synth.planar_drive`. Traffic is not modelled.

The horizontal acceleration is band-passed at 0.05 to 0.5 Hz (`scipy.signal.butter`, `sosfiltfilt`). The provocation is its centred 60 s moving RMS. A sample is provoking where the RMS is at least θ = 0.7 m/s². We merge calm gaps shorter than 30 s and drop provoking stretches shorter than 60 s. The predicted MISC comes from two msmodels models with fixed population parameters. The first is a leaky dose (time constant 720 s) of the horizontally weighted acceleration. Its gain is set so that it matches the steady state of the Irmak et al. (2022) median Oman model at 1 m/s² and is not fitted to ratings. The second is `svc_kotian2025_am0_misc`, the conflict model with published group parameters. Treat both as relative indicators.

**Outputs** in `results/routes/`: `<site>/<id>.csv` (10 Hz, columns `s_m, t_s, lat, lon, v_mps, kappa_1pm, ax, ay, rms_h, provoking, misc_leaky, misc_conflict`), `<site>/<id>.geojson` (route and provoking stretches), `<site>/<id>.pdf` (map and profile), `summary.csv`, `comparison_osrm_screen.csv`, `summary_no_stops.csv`, `validation/<id>.md` and `.pdf`, `run_info.json` (versions, git commit, parameters, OSM snapshot times) and `LICENSE-ODbL.txt`. A build with `--only` updates the rows of the built routes in the two tables and writes its record to `run_info_<ids>.json`. The per-route CSV files have 1 to 4 MB each at 10 Hz, so we kept the full resolution.

**Result.** The table gives the six candidates with every tagged stop and signal of the travel direction modelled (the default). Shares are the fraction of time provoking at θ = 0.7, 0.5 and 1.0 m/s².

| route | km | min | stops | share 0.7 | share 0.5 | share 1.0 | stretches | alternations | mean RMS (m/s²) | MISC leaky | MISC conflict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | 6.8 | 17 | 26 | 0.99 | 1.00 | 0.14 | 1 | 1 | 0.93 | 6.1 | 2.9 |
| G2 | 14.2 | 31 | 39 | 0.93 | 1.00 | 0.30 | 3 | 5 | 0.98 | 7.4 | 3.5 |
| G3 | 14.7 | 37 | 55 | 0.84 | 0.95 | 0.24 | 6 | 11 | 0.86 | 7.2 | 3.3 |
| L1 | 9.7 | 30 | 45 | 0.73 | 0.95 | 0.10 | 3 | 4 | 0.81 | 5.5 | 3.0 |
| L2 | 15.0 | 48 | 78 | 0.70 | 0.92 | 0.08 | 7 | 12 | 0.78 | 5.8 | 3.1 |
| L3 | 16.2 | 72 | 165 | 0.95 | 1.00 | 0.17 | 5 | 8 | 0.90 | 7.0 | 3.4 |

Stops drive the result. With a stop at every tagged node of the travel direction, most of every route is provoking at θ = 0.7, so the routes do not alternate between calm and provoking stretches as the screen suggested. The next table compares the OSRM screen (a planned drive without stops and signals) with this build without stops (`routes/config_no_stops.toml`) and with stops. The OSRM screen minimises travel time and this build minimises length, which probably explains the shorter G1.

| route | km screen | km here | min model screen | min OSRM | min here, no stops | min here | share 0.7 screen | share 0.7 no stops | share 0.7 here |
|---|---|---|---|---|---|---|---|---|---|
| G1 | 10.1 | 6.8 | 22 | 24 | 10 | 17 | 0.41 | 0.88 | 0.99 |
| G2 | 14.3 | 14.2 | 26 | 27 | 21 | 31 | 0.92 | 0.89 | 0.93 |
| G3 | 15.2 | 14.7 | 28 | 30 | 22 | 37 | 0.70 | 0.71 | 0.84 |
| L1 | 11.2 | 9.7 | 27 | 30 | 19 | 30 | 0.61 | 0.50 | 0.73 |
| L2 | 15.3 | 15.0 | 36 | 39 | 29 | 48 | 0.38 | 0.22 | 0.70 |
| L3 | 16.9 | 16.2 | 37 | 42 | 32 | 72 | 0.55 | 0.48 | 0.95 |

We did not tune any parameter to match the screen. The durations with stops exceed the OSRM durations for L3 (72 against 42 min), because the model stops at all 165 tagged nodes. A signal or sign that OSM tags for the opposite direction of a two-way road is not counted. OSM tags pedestrian crossings and the signal heads of one junction as separate nodes, and a node without a direction tag counts in both directions, so the stop count is an upper bound. The stop rule (`[stops]` in `config.toml`) needs a decision before the routes are chosen, as does θ, because the shares range from 0.92 to 1.00 at 0.5 m/s² and from 0.08 to 0.30 at 1.0 m/s².

**Known issues of the candidates.** All three need the validation drive.

- G1: the screen reported an unnamed stretch of 2.3 km near Anniesland that may be an out-and-back. The shortest route used here has no unnamed stretch and one reversal (heading change of at least 150° within 6 m). The route differs from the screen, so the question stays open for the fastest route.
- G2: the build routes 1.35 km on motorway (M8) and 2.2 km on edges without a name. The M8 is therefore not limited to the span across Kingston Bridge. The 2.2 km without a name are probably the tunnel approaches and slip roads, which we did not check.
- G3: the route has 3 reversals and 1.47 km on residential streets. We did not confirm that the residential streets are the two streets before Queen Margaret Drive.

**Validation.** `msbench routes validate` matches the recorded GPS to the route (nearest route point inside a forward window, monotone, with the GPS heading used to separate the two directions of a road that the route uses twice). It anchors the matched position to the integrated GPS speed, bins the band-passed recorded and planned `ay` by route position (5 m) and reports the Pearson correlation and the RMSE. No real drive exists yet. On synthetic drives (planned profile plus white noise of 0.15 m/s², in-band noise of 0.10 m/s² RMS, GPS noise of 3 m) the correlation is 0.94 to 0.97 and the RMSE 0.11 to 0.15 m/s² for the six routes (`results/routes/validation/`). This tests the pipeline, not the plan. The synthetic drive follows the plan by construction. With GPS errors that are correlated over 20 s instead of white, the correlation falls to 0.87 to 0.93, so real drives may give lower values.

**Licences.** Route geometry and everything computed from it derive from OpenStreetMap and are available under the ODbL 1.0 with the attribution "© OpenStreetMap contributors" (`results/routes/LICENSE-ODbL.txt`). The code is MIT. The test network in `tests/data/mini.osm` is synthetic and carries no ODbL.

## Limits

- Exposure in three datasets ended at a stop rating, so the duration of the motion carries information about the outcome. Scores are comparable between entrants and optimistic in absolute terms. A flexible regressor can exploit this much more than an accumulator. In a first run, AutoGluon saw the input at the time of each rating and predicted the rating at an early stop (always the stop rating) on `reuten_cues` with an RMSE of 0.48, against 3.7 to 3.9 for every other entrant. Its features now end before the rating. After an early stop, the shorter exposure still tells it that the stop rating was reached.
- The forecast protocol uses a single multiplicative gain. It is a baseline, and a filter over more parameters should do better.
- `ludicrous_speed` condition labels differ between its files and were matched by section duration. Vestibular-only entrants do not use them.
- The acceleration statistics of `hold_me_tight` have undocumented units. The benchmark uses its MSDV column to derive a weighted r.m.s. acceleration per minute.
- `agulhas_winter2022` cuts a continuous voyage into one session per calendar day, and three of its inputs rest on assumptions that the files do not settle: the clock of the motion record, the link between location names and motion columns, and the cabin positions ([docs/datasets.md](docs/datasets.md)). The benchmark simulates its sessions on a 60 s step, so its fitted time constants are at least 60 s.
- The virtual passengers of the closed-loop track have dynamics estimated from 17 people on a motion simulator, and their cue response is assumed.
- The cross-model test assumes how cues act (they scale the motion input), a quadratic disruption cost, and its route profiles. Its numbers show which parts of personalisation can help under these assumptions; road data have to confirm them.

## Development

```bash
ruff check --fix . && ruff format .
pytest
```

Tests that need raw data skip themselves when the files are not cached.

## Licence

MIT for the code. Each dataset keeps its own licence, stated in `msbench list` and in [docs/datasets.md](docs/datasets.md). Cite the dataset and model publications you use, and `CITATION.cff` for this software.
