# Adding a dataset

There are two routes. Both produce the same `Session` objects, and every model, protocol and figure then works without further changes.

## Route 1: a folder of CSV files (no code)

Create a folder with this layout.

```
my_dataset/
    dataset.toml
    ratings.csv       participant, session, t, value
    exposure.csv      participant, session, start, stop          (optional)
    sessions.csv      participant, session, <condition columns>  (optional)
    motion/<participant>__<session>.csv   t, ax, ay, az, wx, wy, wz  (optional)
```

`dataset.toml`:

```toml
id = "my_dataset"
title = "Passenger study on route X"
citation = "Author (year). Title. Repository. DOI."
url = "https://doi.org/..."
licence = "CC BY 4.0"
rating_scale = "misc"     # misc, fms or illness_rating
setting = "passenger car, public road, reading task"
stop_rating = 6           # optional: rating that ended an exposure
sim_step = 60             # optional: simulation step in seconds, see the checklist
```

Rules:

- `msbench run` needs an `id` that no other dataset has. `msbench list` shows the ids of the installed datasets.
- Times are seconds on one clock per session. `t = 0` is the start of the first motion phase. Ratings taken before the motion have negative times.
- `exposure.csv` lists the intervals during which the motion was on. A session that it does not list had no motion and is left out. Without the file the motion is taken as on from 0 to the last rating.
- Participant and session ids are text, so `01` and `1` are two ids. A motion file whose ids are in none of the three tables is an error.
- Motion files hold the inertial acceleration in m/s^2 without gravity (x forward, y left, z up) and the angular velocity in rad/s. Missing columns are zero. The sampling must be uniform, at 10 Hz or more.
- Columns of `sessions.csv` other than `participant` and `session` are stored as the condition of the session, for example the mitigation cue or the visual task.

Run the benchmark on it:

```bash
msbench run --folder path/to/my_dataset --out results/my_dataset
```

## Route 2: a plug-in class

Use this route when the raw files should be downloaded from a repository and converted on the fly, which keeps the original files as the single source.

```python
from collections.abc import Iterator

import msbench
from msbench import DatasetInfo, Ratings, RemoteFile, Session


class MyStudy(msbench.Dataset):
    info = DatasetInfo(
        id="my_study",
        title="...",
        citation="...",
        url="https://doi.org/...",
        doi="...",
        licence="CC BY 4.0",
        level="motion",  # motion, features or exposure
        rating_scale="misc",
        n_participants=24,
        setting="...",
        notes="every assumption that the files do not document",
    )
    files = (RemoteFile("data.csv", "https://.../data.csv", "<sha256>"),)

    def load(self) -> Iterator[Session]:
        paths = self.fetch()  # downloads once, verifies the checksum, caches
        ...
        yield Session(
            dataset=self.info.id,
            participant=...,
            session=...,
            ratings=Ratings(...),
            motion_on=((0.0, 1800.0),),
            duration=1800.0,
            motion=...,
        )
```

Publish it from your own package with an entry point, and it appears in `msbench list` for everyone who installs the package:

```toml
[project.entry-points."msbench.datasets"]
my_study = "my_package.my_study:MyStudy"
```

Inside a script or notebook, `msbench.register_dataset(MyStudy)` has the same effect.

## Checklist for a plug-in

1. State the licence exactly as the repository states it. Write `none stated` if there is none, and do not redistribute files.
2. Pin every file with its SHA-256 checksum.
3. Never guess a protocol fact. Take the rating interval, the stop rule, the motion profile and the units from the paper or the repository. Record what could not be verified in the module docstring and in `DatasetInfo.notes`.
4. Put ratings and motion on one clock. Mark every interval in which the motion was on.
5. Store mitigation and task conditions in `Session.condition` and task performance in `Session.outcomes`.
6. Add a test that skips when the files are not cached and otherwise checks participant and session counts, monotone rating times and the range of the rating scale. `tests/test_datasets_extra.py` is the pattern.
7. Leave `DatasetInfo.sim_step` at 1 s unless the sessions last many hours and the input is coarse. The baselines and the fitted structures simulate every session on this step, so the run time falls in proportion to it. Above 1 s the step is a whole number of seconds, the input is averaged over each step, and a fitted time constant cannot fall below the step. Keep the step well below the interval of the input, and state it in `DatasetInfo.notes`. `agulhas_winter2022` uses 60 s for sessions of up to 30 h with one input value per 5 min.
