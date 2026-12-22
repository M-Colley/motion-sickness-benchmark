# Open data for motion sickness modelling

This catalogue records what a systematic search found on 27 November 2026. The search covered the DataCite, Zenodo, 4TU.ResearchData, OSF, Figshare, Dryad, Dataverse and GitHub indexes with the terms motion sickness, carsickness, car sickness, seasickness, kinetosis, motion comfort and cybersickness, and followed the data-availability statements of recent papers. Mendeley Data, Kaggle, Hugging Face and PhysioNet were reached only through DataCite.

## Main finding

No open dataset pairs recorded six-degree-of-freedom vehicle motion with sickness ratings of individual passengers on the road. The datasets that can be used fall into three input levels.

| level | meaning | what can be tested |
|---|---|---|
| motion | full motion record, measured or fully specified | every model |
| features | per-interval motion statistics | accumulators driven by a recorded intensity |
| exposure | only the times at which the motion was on | temporal dynamics of accumulators |

## Integrated as plug-ins

| id | source | N | setting | level | scale | licence |
|---|---|---|---|---|---|---|
| `atdoms` | Kotian et al. (2022), [10.4121/18133973.v1](https://doi.org/10.4121/18133973.v1); paper Irmak et al. (2022), [10.3389/fnsys.2022.866503](https://doi.org/10.3389/fnsys.2022.866503) | 17 x 4 sessions | simulator, 0.3 Hz fore-aft oscillation at 1 to 2.5 m/s^2, no vision, rest and re-exposure | motion (reconstructed from the protocol) | MISC every 30 s | CC BY 4.0 |
| `reuten_cues` | Reuten et al. (2024), [10.3390/vibration7040065](https://doi.org/10.3390/vibration7040065); data [osf.io/tz7ca](https://osf.io/tz7ca/) | 24 x 4 sessions | linear sled, 54 fore-aft displacements, anticipatory versus control cue, audio and vibrotactile | exposure | MISC every 60 s | none stated |
| `ludicrous_speed` | Pöhlmann et al. (2024), [10.1145/3613904.3642298](https://doi.org/10.1145/3613904.3642298); data [10.5281/zenodo.10138112](https://doi.org/10.5281/zenodo.10138112) | 17 x 3 sessions | passenger car on a straight road, VR headset, visual speed gain varied, reading task | motion (longitudinal acceleration from 1 Hz speed only) | MISC dial, subsampled to 30 s | CC BY 4.0 |
| `hold_me_tight` | Emond and Zare (2025), [10.1080/00140139.2025.2580407](https://doi.org/10.1080/00140139.2025.2580407); data [osf.io/d968s](https://osf.io/d968s/) | 30 x 2 sessions | passenger car, 20 min of cornering, active seat belt tension versus control | features (per-minute head and torso statistics, MSDV) | FMS every minute | none stated |
| `agulhas_winter2022` | Taylor, Bekker and Kruger (2023), [10.25413/sun.24331114.v2](https://doi.org/10.25413/sun.24331114.v2); data paper Taylor et al. (2025), [10.1016/j.dib.2025.111598](https://doi.org/10.1016/j.dib.2025.111598) | 16 x 2 to 20 sessions (one per day) | polar research vessel, 20-day voyage in the Southern Ocean through open water and ice | features (W_f-weighted r.m.s. vertical acceleration per 5 min at the reported location, from the published MSDV) | illness rating 0 to 3, self-initiated in a phone app | CC BY 4.0 |

Together: 104 participants, 413 sessions. Two caveats apply to the scores. In the first four datasets exposure ended when a participant reached a stop rating (6 on the MISC in `atdoms` and `reuten_cues`, 7 in `ludicrous_speed`, not documented for `hold_me_tight`), so the length of the motion carries information about the outcome. The scores remain comparable between entrants. `agulhas_winter2022` has no stop rule. The two OSF projects state no licence. The plug-ins download the files from the original location for local analysis and redistribute nothing.

What each dataset can and cannot separate:

- `atdoms` separates accumulation dynamics, recovery, re-exposure and amplitude dependence. It has one frequency and one axis, so frequency weightings and perception stages give identical scores after calibration.
- `reuten_cues` gives the effect of anticipatory cues per person. The two control sessions of a person lie on different days and are the only replicate from which session-to-session variation can be estimated.
- `ludicrous_speed` is the only dataset with a task-performance measure next to sickness ratings. Sickness stayed low (mean final rating 1.3) and lateral motion was not recorded.
- `hold_me_tight` has a mitigation condition and motion features. The units and axes of the acceleration statistics are not documented.
- `agulhas_winter2022` is the only dataset with measured vertical motion, the axis for which ISO 2631-1 defines its dose, and the only one with exposure over days. The median intensity over the ship ranges from 0.003 m/s^2 in port and in the ice to 0.66 m/s^2 in open water. Ratings are sparse and self-initiated (528 ratings in 138 sessions, median 3 per session), 80 % of them are 0, and 7 of the 15 participants with a diary took medication before the voyage. A session is one ship-time calendar day together with the 6 h of motion before it, so a model restarts every evening and habituation over the voyage is not represented. Three points rest on assumptions that the module docstring lists with the evidence: the clock of the motion record (taken as ship time, UTC+2), the link between the location names of the app and the columns of the motion table (inferred from the numbering), and the cabin positions (not published, replaced by the median over all locations). The paper diaries of 63 participants hold one rating per day without a time or a place and supply the covariates only. The benchmark simulates the sessions on a 60 s step (`DatasetInfo.sim_step`), so fitted time constants are at least 60 s. A run of the 20 entrants takes about 11 min on this step and took 8.3 h on a 1 s step. Between the two steps the mean RMSE of an entrant differs by at most 0.001 in both protocols, with one exception: `leaky_dose|aw_z_rms` differs by 0.004 in `lopo`. Its fit has two solutions, a time constant at the lower bound and one near 2 h, and the three optimiser starts reach different ones on the two steps.

## Found, not yet integrated

| dataset | content | why not yet |
|---|---|---|
| SA Agulhas II, SANAE 2021-2022 voyage, [10.25413/sun.24972888.v1](https://doi.org/10.25413/sun.24972888.v1), CC BY 4.0 | same file layout as `agulhas_winter2022`: app ratings, daily diaries, MSDV per location, accelerations at 10 Hz (1.26 GB) | Files not inspected. The loader of `agulhas_winter2022` should apply once the clock of the motion record and the tag names of that voyage are checked. |
| WOWED, [10.4121/21947618.v1](https://doi.org/10.4121/21947618.v1), CC BY-NC-ND 4.0 | 14 on-road runs with GPS and IMU | No ratings. Useful as realistic motion input. |
| KIT reference driving scenarios, RADAR 4mj6xh6jedtnd6e0, CC BY-SA 4.0 | paths and trajectories for sickness studies | No ratings. |
| Irmak, de Winkel and Happee (2025), [10.4121/5f54188f-9e47-4ac7-8cf3-2ebb852bdf15.v1](https://doi.org/10.4121/5f54188f-9e47-4ac7-8cf3-2ebb852bdf15.v1), CC0 | N = 22, on-road drive and VR susceptibility test | Summary scores only. The record announces time histories for a later version. |
| OSF wa6sm, rating-scale comparison | FMS and MISC time series, two sessions | Stimulus not documented in the files. No licence stated. |
| Borealis [10.5683/SP3/CINMPG](https://doi.org/10.5683/SP3/CINMPG), CC0 | N = 40, headband accelerometer and gyroscope, EEG, FMS | Stimulus not verified. |
| Li et al. (2026), Zenodo 24572640, CC BY 4.0 | in-car VR field study with a stimulation-based mitigation | 1.75 GB archive, contents not inspected. |

Cybersickness datasets without inertial motion (for example COVRD, CyTrack, VR.net) are outside the present scope.

## Not open

- Classic laboratory data behind ISO 2631-1 (O'Hanlon and McCauley 1974; McCauley et al. 1976; Lawther and Griffin 1987; Donohew and Griffin 2004): no machine-readable release. The Southampton lateral and roll dataset (10.5258/soton/d2814) is available on request only.
- Recordings behind the individual-level modelling papers of the Delft group other than ATDOMS (slalom drives, car and simulator comparison, on-road drives with tasks): no deposit found. The data statement of Kotian et al. (2025) refers inquiries to the corresponding author.
- On-road anticipatory-cue studies (Reuten et al. 2024, Transportation Research Part F; Kehl et al. 2024, 2025) and the test-track studies of the University of Michigan: no deposit found.

## Gaps that a new dataset should close

1. Recorded vehicle and head motion in six degrees of freedom together with ratings at 30 s resolution.
2. Varied motion content within participants (frequency, axis, road type), so that perception stages become identifiable.
3. Mitigation conditions with a measured cost to the passenger's task.
4. Repeated identical sessions per participant, so that differences between people can be separated from differences between days.
