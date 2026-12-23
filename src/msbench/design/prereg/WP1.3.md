# Preregistration draft: WP1.3 and WP1.4 (H1), forecasting the onset of motion sickness

Status: draft for the PI. Headings follow the Open Science Framework (OSF) Preregistration template.
Numbers come from `msbench design all` (`results/design/`) and `planning.toml`.
Open choices are marked `TODO(PI)`.

## 1. Study information

### Title
Forecasting the onset of motion sickness in car passengers from vehicle motion and ratings.

### Hypotheses
H1. A forecast from the sensory-conflict model warns of the first Misery Scale (MISC) rating of 4 or more at least 2 min ahead, with at most one false alarm per 30 min, more often than (a) the current rating and (b) elapsed time with a personal susceptibility.

Decision point Q6. We keep the conflict model only if its 2-min forecast error is lower than that of a leaky dose of the same motion with a personal susceptibility.

## 2. Design plan

### Study type
Observational forecasting study on public roads. WP1.3 provides the training journeys. WP1.4 tests the frozen forecasts on held-out passengers and routes.

### Blinding
The forecasts are fitted and their alarm thresholds fixed on the WP1.3 journeys before the WP1.4 test journeys are analysed. The thresholds and code are frozen with a commit hash. `TODO(PI)`: name who holds the test data until the freeze.

### Study design
- WP1.3 (training): 32 participants at UCL. Two cue-free journeys per participant on two routes that change road type within the journey, in counterbalanced order.
- WP1.4 (test): the 40 control journeys of WP2.3 (no cue), from passengers who did not take part in WP1.3, on the routes of the other site.

No cue is shown in any journey used for H1.

### Randomization
Route order in WP1.3 is counterbalanced across participants.

## 3. Sampling plan

### Existing data
No data from these studies exist at registration.

### Data collection procedures
As for all road studies: recruitment stratified by sex and short Motion Sickness Susceptibility Questionnaire (MSSQ) score, over-sampling of the 75th to 95th MSSQ percentile, at least a quarter non-drivers, exclusion of vestibular disorders, pregnancy and MSSQ above the 95th percentile of published norms.

### Sample size
WP1.3: 32 participants, 64 journeys. Test set: 40 WP2.3 control journeys.

### Sample size rationale
Precision of the share of warned onsets (`results/design/h1_precision.csv`), with an onset probability of 0.5 per journey.

- Pooled cue-free journeys: 32 × 2 + 40 = 104, so about 52 onsets. The 95 % half-width of a hit rate of 0.5 is 0.14 (0.12 at a hit rate of 0.7), normal approximation.
- Held-out test set: 40 journeys, about 20 onsets. Half-width 0.22 (0.20 at a hit rate of 0.7).
- `TODO(PI)`: check the onset probability of 0.5 on the chosen routes before registration. The open sled and seat-belt studies reach a rating of 4 in 73 to 94 % of sessions and stop at a rating. In `ludicrous_speed`, the only open study with reading in a car on a public road, most ratings stayed near zero.
- Two journeys per WP1.3 participant widen the pooled interval through the intraclass correlation. `h1_precision.csv` gives the half-widths for ICC 0.1, 0.3 and 0.5.
- Exact Poisson intervals for the false-alarm rate per 30-min journey are in `h1_false_alarms.csv`.

### Stopping rule
Each exposure stops at MISC 7 or at the participant's request.

## 4. Variables

### Manipulated variables
Route (WP1.3, two routes).

### Measured variables
- MISC (0 to 10), rated by voice every 60 s after a tone.
- Vehicle motion from an inertial measurement unit and route position.

### Indices
- Onset: time of the first MISC rating of 4 or more. Journeys without such a rating have no onset.
- Forecast score at each rating time, for four methods:
  - `conflict`: Oman two-path model on the acceleration envelope, gain and both time constants fitted on the training journeys;
  - `leaky_dose`: leaky dose of the same drive, gain and time constant fitted;
  - `elapsed_time`: baseline (b), exposure time `a T^p` with a personal gain;
  - `current_rating`: baseline (a), the current rating.
- The model forecasts update a personal gain from the ratings of the running journey (least squares with a pseudo-observation of gain 1 of weight 4) and predict the rating 2 min ahead, anchored on the current rating.
- Alarm: the score crosses the method's threshold upwards.
- Warned onset: an alarm between `alarm_window_min` and 2 min before the onset. `TODO(PI)`: set `alarm_window_min` in `planning.toml` (default 10 min).
- False alarm: every other alarm before the onset, or any alarm in a journey without onset. The rate is per 30 min of monitored time (until onset or journey end).

## 5. Analysis plan

### Statistical models
Implemented in `msbench.design.analysis.wp13`. `design-r/` repeats steps 2 to 5 with the forecast scores of step 1.

1. Fit each method on the WP1.3 journeys.
2. Threshold per method: on the training journeys, the threshold with the highest share of warned onsets at no more than one false alarm per 30 min. Candidate thresholds are the observed scores rounded to 0.01. Among equal hit rates the highest threshold wins.
3. Apply each method with its frozen threshold to the test journeys.
4. Compare the conflict forecast with each baseline on the test journeys with an onset: exact one-sided McNemar test of "conflict warns more often" (binomial test on the discordant journeys).
5. Q6: mean absolute error of the 2-min-ahead forecast on the test journeys, conflict against leaky dose.

### Transformations
None.

### Inference criteria
H1 is supported if both McNemar tests reject at one-sided p < `alpha_one_sided` and the conflict forecast keeps at most one false alarm per 30 min on the test journeys. `TODO(PI)`: set `alpha_one_sided` in `planning.toml` (default 0.05) and state whether the two comparisons need a correction.

Q6 keeps the conflict model if its mean absolute error is lower than that of the leaky dose. `TODO(PI)`: state whether "lower" needs a test or a minimum difference.

### Data exclusion
Journeys with a technical failure that prevents rating collection for more than 10 % of planned rating times are excluded. `TODO(PI)`: confirm this rule.

### Missing data
Missing ratings are not imputed. Forecasts use the ratings available up to each time.

### Exploratory analysis
Warning lead time distributions. Performance by road type. Calibration of the forecast against observed ratings.

## 6. Other
The study needs approval by the ethics committees of both sites before recruitment. `TODO(PI)`: insert the approval references.
All participants give written informed consent and may withdraw at any time without giving a reason.
The analysis code, a simulated dataset and its expected outputs are archived with this registration (`msbench design prereg-check`).
