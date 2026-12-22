"""Vision figure: runtime, determinism and annotation numbers. Result figures: missing input."""

import json
import time

import numpy as np
import pandas as pd
import pytest

from msbench import plots
from msbench.figures import vision_journey as vj
from msbench.plots import make_figures


def test_vision_journey(tmp_path):
    t0 = time.time()
    vj.run(tmp_path / "a", seed=0)
    assert time.time() - t0 < 60
    vj.run(tmp_path / "b", seed=0)
    for name in ("vision_journey.csv", "vision_journey_latent.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    for suffix in (".pdf", ".png"):
        assert (tmp_path / "a" / f"vision_journey{suffix}").stat().st_size > 0
    table = pd.read_csv(tmp_path / "a" / "vision_journey.csv")
    info = json.loads((tmp_path / "a" / "run_info.json").read_text())["vision_journey"]
    assert info["seed"] == 0
    assert info["parameters"]["passenger"]["efficacy"] == 0.3
    saved = 100 * (1 - table.x_controller.mean() / table.x_always_on.mean())
    diff = (table.misc_end_controller - table.misc_end_always_on).mean()
    assert info["annotations"]["cue_saved_pct"] == pytest.approx(saved)
    assert info["annotations"]["mean_misc_difference"] == pytest.approx(diff)
    assert len(table) == vj.N_TRIALS


def write_results(root, protocols: tuple[str, ...], entrants: tuple[str, ...]) -> None:
    """Result tables of a dataset that the plots have no label for."""
    interval = {"n_participants": 3, "rmse": 1.0, "rmse_lo": 0.9, "rmse_hi": 1.1}
    summary = [
        {"dataset": "own", "protocol": p, "entrant": e, "family": "structure", **interval}
        for p in protocols
        for e in entrants
    ]
    maes = {f"{c}{s}": 1.0 for c in ("mae_anchored", "mae_persistence") for s in ("", "_lo", "_hi")}
    forecast = [{"dataset": "own", "horizon": 120.0, "entrant": e, **maes} for e in entrants]
    (root / "prediction").mkdir(parents=True)
    pd.DataFrame(summary).to_csv(root / "prediction" / "summary.csv", index=False)
    pd.DataFrame(forecast).to_csv(root / "prediction" / "forecast_summary.csv", index=False)


def test_figures_without_their_reference_are_left_out(tmp_path, capsys):
    write_results(tmp_path / "lopo", ("lopo",), ("baseline_clock", "leaky_dose|exposure"))
    made = make_figures(tmp_path / "lopo")
    assert [p.name for p in made] == ["leaderboard_own_lopo.png"]
    assert [line.split()[0] for line in capsys.readouterr().err.splitlines()] == [
        "personalisation.png",
        "forecast.png",
    ]
    write_results(tmp_path / "personal", ("personal",), ("baseline_clock",))
    assert make_figures(tmp_path / "personal") == []


def test_figures_rank_partial_entrants_like_the_leaderboard(tmp_path, monkeypatch):
    entrants = {"baseline_clock": (3, 1.0), "complete": (3, 0.8), "partial": (2, 0.5)}
    summary = pd.DataFrame(
        [
            {"dataset": "own", "protocol": p, "entrant": e, "family": "structure"}
            | {"n_participants": n, "rmse": v, "rmse_lo": v, "rmse_hi": v}
            for p in ("lopo", "personal")
            for e, (n, v) in entrants.items()
        ]
    )
    drawn = {}
    monkeypatch.setattr(plots, "_save", lambda fig, path: drawn.update({path.name: fig.axes[0]}))
    plots.plot_leaderboard(summary, "own", "lopo", tmp_path / "leaderboard")
    from_top = [label.get_text() for label in drawn["leaderboard"].get_yticklabels()][::-1]
    assert from_top == ["complete", "baseline_clock", "partial  (n = 2)"]
    plots.plot_personalisation(summary, tmp_path / "personalisation")
    assert [text.get_text() for text in drawn["personalisation"].texts] == ["0.80", "0.80"]


def test_figures_of_a_dataset_without_a_label(tmp_path):
    write_results(tmp_path, ("lopo", "personal"), ("baseline_clock", "oman_power|exposure"))
    names = {p.name for p in make_figures(tmp_path) if p.stat().st_size > 0}
    assert names == {"personalisation.png", "leaderboard_own_lopo.png", "forecast.png"}


def test_figures_cli_keeps_all_default():
    from msbench import cli

    parser_args = {}
    import argparse

    orig = argparse.ArgumentParser.parse_args

    def capture(self, argv=None, namespace=None):
        parser_args["ns"] = orig(self, argv, namespace)
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = capture
    try:
        with pytest.raises(SystemExit):
            cli.main(["figures"])
    finally:
        argparse.ArgumentParser.parse_args = orig
    assert parser_args["ns"].which == "all"


def test_a_forecast_marker_shows_the_level_at_its_time(tmp_path, monkeypatch):
    """The markers of a controller that knows the passenger lie on the latent line.

    The road is gentle enough to keep the cue off, so the efficacy, which the controller does
    not know, has no effect.
    """
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    passenger, _, n_fits = vj.median_passenger()
    known, road = (float(np.log(passenger.k1)), 1e-6), 0.3 * vj.route()
    monkeypatch.setattr(vj, "median_passenger", lambda fits: (passenger, known, n_fits))
    monkeypatch.setattr(vj, "route", lambda: road)
    drawn, errorbar = {}, Axes.errorbar

    def keep(self, x, y, **kwargs):
        drawn.update(t=np.asarray(x), level=np.asarray(y))
        return errorbar(self, x, y, **kwargs)

    monkeypatch.setattr(Axes, "errorbar", keep)
    monkeypatch.setattr(Figure, "savefig", lambda self, path, **kwargs: None)
    sim = vj.simulate()
    vj.draw(sim, tmp_path / "figure")
    assert not sim["table"].x_controller.any()
    latent = np.interp(drawn["t"], sim["trace"].t_min, sim["trace"].misc_controller)
    assert drawn["level"] == pytest.approx(latent, abs=1e-4)
