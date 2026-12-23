# Preregistration draft: WP4.3 (H3), forecast-driven cue control on public roads

Status: draft for the PI. Headings follow the Open Science Framework (OSF) Preregistration template.
Numbers come from `msbench design all` (`results/design/`) and `planning.toml`.
Open choices are marked `TODO(PI)`.

## 1. Study information

### Title
Forecast-driven motion cues during reading in a passenger car: a three-arm crossover study.

### Hypotheses
H3. A cue controller driven by a symptom forecast keeps discomfort no worse than an always-on cue and allows faster comprehension-weighted reading.

- H3a (non-inferiority). The journey mean of the Misery Scale (MISC) rating under the forecast-driven arm exceeds that under the always-on arm by less than 0.4.
- H3b (superiority). Comprehension-weighted reading speed is higher under the forecast-driven arm than under the always-on arm.

H3 holds only if both H3a and H3b are supported.

## 2. Design plan

### Study type
Experiment with three within-participant conditions on public roads at two sites (UCL and Glasgow).

### Blinding
Participants are not told which arm a journey uses. The cue is visible in all arms, so blinding is partial. The safety driver and the technician know the arm. `TODO(PI)`: state whether the analyst is blinded to arm labels until the analysis code is frozen.

### Study design
Each participant completes three journeys on separate days, at least 48 h apart, one per arm.
All arms show the visual motion cue on the reading screen.

- `always_on`: cue at full intensity for the whole journey.
- `reactive`: cue switched on at the first MISC rating of 4 or more.
- `forecast_driven`: the WP3.2 controller sets the cue intensity. It starts every journey from the population prior. It chooses the lowest intensity that keeps P(s > s_crit) at or below 0.05, with s_crit at MISC 6 and a route preview of about 40 s.

Routes alternate calm and provoking stretches. Every journey lasts the same planned exposure.
`TODO(PI)`: no planned route does so yet. With a stop at every tagged node, only 2 of the 107 two-minute trials on the six routes of `results/routes` have a provocation below 0.7 m/s², and forecast-driven timing gains at most 0.02 points over a constant cue there (`results/crossmodel_arms_planned_d0.4`). Choose the routes after the validation drive.

### Randomization
Arm order follows a Williams design for three conditions (six sequences, balanced for first-order carry-over).
Participants are allocated to sequences in blocks of six within site, stratified by sex and short Motion Sickness Susceptibility Questionnaire (MSSQ) score.
`TODO(PI)`: who generates and holds the allocation list.

## 3. Sampling plan

### Existing data
No data from this study exist at registration.

### Data collection procedures
Recruitment is stratified by sex and short MSSQ score.
The 75th to 95th MSSQ percentile is over-sampled.
At least a quarter of each site's sample are non-drivers.
Exclusions at screening: vestibular disorders, pregnancy, MSSQ above the 95th percentile of published norms.

### Sample size
72 participants with three journeys each (216 journeys), split evenly between the two sites.
With 20 % over-recruitment we plan to enrol up to 87 participants.

### Sample size rationale
Paired one-sided t tests at α = .025 each (`results/design/h3_grid.csv`, `h3_simulated.csv`).

- H3a: SD of the paired MISC difference 1.0, margin 0.4, expected comfort cost 0.07 (cross-model simulation). Power 0.79 (t test) and 0.80 (normal approximation). At SD 1.29 the power is 0.57.
- `TODO(PI)`: the comfort cost of 0.07 belongs to a controller that minimises predicted sickness plus a weighted disruption cost. The rule under Study design (lowest intensity that keeps P(s > s_crit) at or below 0.05) costs 0.17 to 0.85 points in the same simulation (`risk_rule` in `results/crossmodel_arms_mixed_d0.4`) and misses the margin in two of four sickness models. Register the controller whose comfort cost enters the sample size.
- H3b: effect size dz 0.5. Power 0.99.
- Joint power for independent outcomes: 0.78. Simulation with correlated outcomes (ρ = 0.3) gives 0.78 as well.
- Smallest n for power 0.80 on H3a: 75 at margin 0.4, 151 at margin 0.3, 467 at margin 0.2.
- If the comfort cost is 0.20 instead of 0.07, power on H3a falls to 0.39.

Simulation with 20,000 replicates of the Williams design agrees with the analytic power within 0.02.

### Stopping rule
Recruitment stops at 72 participants with three analysable journeys each, or at the end of the study window.
Each exposure stops at MISC 7 or at the participant's request.
The controller asks the safety driver to end an exposure when the forecast risk stays above ε at full cue intensity with the task paused.
There is no interim efficacy analysis.

## 4. Variables

### Manipulated variables
Cue control arm: `always_on`, `reactive`, `forecast_driven`.

### Measured variables
- MISC (0 to 10), rated by voice every 60 s after a tone.
- Reading task events (page shown, page done, answers to embedded questions).
- Vehicle motion from an inertial measurement unit and route position.
- Secondary: rated distraction (the subjective measure of disruption), gaze-off-task time, NASA-TLX, annoyance, willingness to use.

### Indices
- Journey-mean MISC: mean over the 30 planned rating times (one per minute). A rating belongs to the nearest planned time. A planned time without a rating is left out. After a symptom-related stop, the remaining planned rating times carry the last rating. A stop is symptom-related if the rating reaches 7, if the controller asks for it, or if the participant asks for it (column `stopped` of `sessions.csv`).
- Comprehension-weighted reading speed: words per minute on completed pages times the share of embedded questions answered correctly.
- Productive travel time (for reading; columns `usable_time_s` and `usable_event`): time from exposure start until the accuracy of the last five answers falls below 0.70, or until symptoms stop the exposure. It is censored at the exposure end. `TODO(PI)`: replace this definition. A reader who answers 92 % of the questions correctly throughout falls below 0.70 in some run of five answers with a probability of 0.46 over 35 questions (`msbench.design.reading.chance_of_early_end`), so the time ends by chance in almost half of the journeys without symptoms. The time before the first MISC rating of 4 or more has no such error.

## 5. Analysis plan

### Statistical models
Primary (implemented in `msbench.design.analysis.wp43`, replicated in `design-r/`):

1. H3a. One-sample t test of the paired difference (forecast_driven minus always_on) in journey-mean MISC minus 0.4, one-sided, alternative "less".
2. H3b. Paired t test of comprehension-weighted reading speed (forecast_driven minus always_on), one-sided, alternative "greater".

Sensitivity: a linear mixed model per outcome with arm, period, sequence and site as fixed effects and a random intercept per participant, fitted by restricted maximum likelihood (REML). The arm coefficient is tested against the same null values with a Wald test. The period is the rank of a journey by date within a participant, and by session number for journeys of one day. The sequence is the order of the participant's arms.

Secondary: productive travel time in a Cox model stratified by participant, with indicators for the forecast-driven and the reactive arm. Kaplan–Meier medians per arm.

### Transformations
None for the primary outcomes. `TODO(PI)`: state whether reading speed is log transformed if its paired differences are strongly skewed.

### Inference criteria
Each co-primary test rejects at one-sided p < .025. H3 is supported only if both reject. No further correction applies, because the intersection of both rejections is required.

### Data exclusion
Journeys with a technical failure that prevents rating collection for more than 10 % of planned rating times are excluded. `TODO(PI)`: confirm this rule.
Symptom-related stops are not exclusions. They count as outcomes as described under Indices.

### Missing data
The paired tests use participants with both the forecast-driven and the always-on journey.
The mixed model uses all available journeys and assumes data missing at random.

### Exploratory analysis
Comparisons with the reactive arm. Moderation by MSSQ score and by site. The cue duty cycle of the forecast-driven arm.

## 6. Other
The study needs approval by the ethics committees of both sites before recruitment. `TODO(PI)`: insert the approval references.
All participants give written informed consent and may withdraw at any time without giving a reason.
The analysis code, a simulated dataset and its expected outputs are archived with this registration (`msbench design prereg-check`).
