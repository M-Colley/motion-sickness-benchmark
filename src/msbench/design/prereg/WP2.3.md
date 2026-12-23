# Preregistration draft: WP2.3 (H2, gate G1), person-by-cue variation in symptom build-up

Status: draft for the PI. Headings follow the Open Science Framework (OSF) Preregistration template.
Numbers come from `msbench design all` (`results/design/`) and `planning.toml`.
Open choices are marked `TODO(PI)`.

## 1. Study information

### Title
Do passengers differ in which motion cue helps them? Seven repeated journeys with two cue types.

### Hypotheses
H2. The effect of a motion cue on the build-up of motion sickness differs between passengers beyond day-to-day variation.

Gate G1 operationalises H2.

- G1 passes if the estimated person-by-cue variance of the log build-up rate exceeds the calibrated threshold `T_pass`.
- G1 supports "no worthwhile benefit" if the bootstrap bound of the expected benefit of a personal cue choice lies below the calibrated cut-off. A benefit is worthwhile from a log ratio of 0.105 (10 % lower build-up rate).
- If neither rule applies, the result is inconclusive.

## 2. Design plan

### Study type
Experiment with repeated within-participant conditions on one provoking public-road route at two sites (UCL and Glasgow).

### Blinding
Participants know which cue they receive, because the cues are perceptible. The analyst fits build-up rates before the condition labels are joined. `TODO(PI)`: confirm this blinding step.

### Study design
Each participant completes seven journeys on separate days, at least 48 h apart:

- one journey without a cue (control);
- three journeys with anticipatory vibrotactile cues;
- three journeys with visual motion cues on the reading screen.

All journeys use the same route, the same reading task and identical cue settings.

### Randomization
The order of the seven journeys is random and balanced within each participant. The simulation draws a random permutation per participant. `TODO(PI)`: define the balancing constraint, for example the position of the control journey.

## 3. Sampling plan

### Existing data
No data from this study exist at registration.
The planning values come from sled data of earlier studies (7.5-min sessions).

### Data collection procedures
As for all road studies: recruitment stratified by sex and short Motion Sickness Susceptibility Questionnaire (MSSQ) score, over-sampling of the 75th to 95th MSSQ percentile, at least a quarter non-drivers, exclusion of vestibular disorders, pregnancy and MSSQ above the 95th percentile of published norms.

### Sample size
40 participants with seven journeys each (280 journeys), 20 per site.
With 20 % over-recruitment we plan to enrol up to 48 participants.

### Sample size rationale
Simulation of the data-generating model in `msbench.design.g1` (`results/design/g1_power.csv`, `g1_alternatives.csv`).

- Planning values: day-to-day SD of the log build-up rate 0.44 (alternative 0.3), person-by-cue SD from 0 to 0.4, population difference between the cues from 0 to 0.12, 5 % of journeys missing at random.
- The build-up rates of the study are fitted to about 30 integer ratings. The simulation therefore passes the log rates of the simulated journeys through the rating model and the fit of Section 4 (design `registered_fit`). The design `proposed` has error-free rates, as in the proposal.
- `T_pass` keeps the probability of a wrong pass (person-by-cue SD 0) at or below 0.05 for every population difference between 0 and 0.12.
- The cut-off for "no worthwhile benefit" keeps the probability of this decision at or below 0.05 if the true benefit is 0.105, for the same population differences. With 0.105 itself as cut-off, this probability would be 0.14 to 0.43.
- `TODO(PI)`: the simulation does not reproduce three power values of the proposal: 0.70 for a pass at person-by-cue SD 0.4, 0.37 for "no worthwhile benefit" at SD 0, and 0.85 for a pass at day-to-day SD 0.3. It gives a pass power near 1.0 at person-by-cue SD 0.4. `results/design/reproduction.csv` compares the values. Insert the values once the decision rules are fixed.
- Design alternatives (four replicates per cue; n = 60) are in `g1_alternatives.csv`. `TODO(PI)`: choose the design.

### Stopping rule
Each exposure stops at a Misery Scale (MISC) rating of 7 or at the participant's request.
After 20 participants we estimate the day-to-day SD and report the achieved power (`g1.achieved_power`). The function simulates fitted rates, because their day-to-day SD is smaller than the SD of the true rates (0.38 for 0.44). This interim look does not test H2 and cannot stop the study for efficacy. `TODO(PI)`: state whether a low achieved power can change n, and how.

## 4. Variables

### Manipulated variables
Cue condition: control, vibrotactile, visual. Replicate (1 to 3 per cue). Period (1 to 7).

### Measured variables
- MISC (0 to 10), rated by voice every 60 s after a tone.
- Vehicle motion from an inertial measurement unit and route position.
- Reading task events.

### Indices
Log build-up rate per journey.
The Oman two-path model with the population parameters of the individual fits gives the expected MISC trajectory of the journey's recorded motion.
A personal gain scales it to the journey's ratings by least squares, with a pseudo-observation of gain 1 of weight 4.
The pseudo-observation keeps the gain positive for journeys without symptoms.
The log gain is the journey's log build-up rate relative to the population.
`TODO(PI)`: confirm the prior weight of 4.

## 5. Analysis plan

### Statistical models
Implemented in `msbench.design.analysis.wp23`, replicated in `design-r/`.

1. Method of moments. Period effects are removed from the residuals around the person-by-condition means. The pooled within-cell variance estimates the day-to-day variance. The variance of the per-person difference of the two cue means estimates `2 SD_pc² + SD_day² (1/r_A + 1/r_B)`, which gives the person-by-cue variance.
2. Linear mixed model (restricted maximum likelihood, REML) with condition, period and site as fixed effects, a random intercept per participant, and a person-by-cue variance component shared by the two cues. The period is the rank of a journey by date within a participant, and by session number for journeys of one day. This is the reported estimate of the variance components. The G1 decision uses the method-of-moments estimate, because `T_pass` is calibrated for it.
3. Expected benefit of a personal cue choice: `G = E[max(d, 0)] − max(Δ, 0)` with `d ~ N(Δ, 2 SD_pc²)`. Its upper bound is the 95th percentile of a parametric bootstrap of the per-person differences and the within-cell variance with 2000 draws.

### Transformations
Build-up rates enter on the log scale.

### Inference criteria
- G1 passes if the method-of-moments person-by-cue variance exceeds `T_pass` from `g1_thresholds.csv` (design `registered_fit`, day-to-day SD 0.44).
- "No worthwhile benefit" if the upper bound of `G` lies below `benefit_cutoff` from `g1_thresholds.csv` (same design).
- `TODO(PI)`: fix `T_pass` and the cut-off before data collection, or recalibrate them at the interim with the estimated day-to-day SD. The fit shrinks the rates, so a day-to-day SD of 0.44 appears as about 0.39 in the fitted rates. The thresholds assume the motion of a simulated provoking route. Recalibrate them with a recording of the study route.

### Data exclusion
Journeys with a technical failure that prevents rating collection for more than 10 % of planned rating times are excluded. `TODO(PI)`: confirm this rule.
Symptom-related stops are not exclusions. The build-up rate uses the ratings up to the stop.

### Missing data
Missing journeys are treated as missing at random. The method of moments uses each person's available replicates. The mixed model uses all available journeys.

### Exploratory analysis
- D3.3. The share of the oracle benefit an n-of-1 protocol captures: each person chooses the cue with the better mean after two replicates per cue, and the third replicate tests that choice.
- Moderation by MSSQ score and by site.

## 6. Other
The study needs approval by the ethics committees of both sites before recruitment. `TODO(PI)`: insert the approval references.
All participants give written informed consent and may withdraw at any time without giving a reason.
The analysis code, a simulated dataset and its expected outputs are archived with this registration (`msbench design prereg-check`).
