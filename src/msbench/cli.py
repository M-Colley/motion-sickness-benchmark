"""Command line interface of msbench.

Subcommands: ``list``, ``run``, ``population``, ``report``, ``figures``, ``design`` and
``routes``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .dataset import available_datasets, cache_dir
from .provenance import run_info, write_run_info


def _list(_: argparse.Namespace) -> None:
    import msmodels as ms

    print(f"Data cache: {cache_dir()}\n")
    print("Datasets")
    for name, cls in available_datasets().items():
        i = cls.info
        step = "" if i.sim_step == 1.0 else f" step={i.sim_step:g} s"
        print(
            f"  {name:18s} level={i.level:9s} scale={i.rating_scale:15s} N={i.n_participants}{step}"
        )
        print(f"  {'':18s} {i.title} [{i.licence}]")
    print("\nModels (msmodels presets)")
    for m in ms.list_models():
        print(f"  {m.name:32s} {m.scale:15s} {m.status}")


def _run(args: argparse.Namespace) -> None:
    from .dataset import register_dataset
    from .datasets.folder import FolderDataset
    from .report import write_leaderboard
    from .run import run_benchmark

    folder_names = []
    for folder in args.folder:
        dataset = FolderDataset(Path(folder))
        # The registry keeps one dataset per id, so a second one would replace the first.
        if dataset.info.id in available_datasets():
            raise ValueError(f"{folder}: another dataset has the id {dataset.info.id!r}")

        def factory(root=None, _path=Path(folder)):
            return FolderDataset(_path)

        factory.info = dataset.info
        register_dataset(factory)
        folder_names.append(dataset.info.id)
    names = (args.datasets or ([] if folder_names else list(available_datasets()))) + folder_names
    if not names:
        raise SystemExit(
            "msbench found no dataset. Install the package, so that Python knows them."
        )
    tables = run_benchmark(
        names,
        Path(args.out),
        tiers=tuple(args.tiers),
        protocols=tuple(args.protocols),
        only=args.only,
        n_starts=args.starts,
        seed=args.seed,
        n_spread=args.spread,
        workers=args.workers,
    )
    params = {
        "datasets": names,
        "tiers": args.tiers,
        "protocols": args.protocols,
        "only": args.only,
        "starts": args.starts,
        "spread": args.spread,
    }
    extra = ("autogluon.tabular",) if "automl" in args.tiers else ()
    write_run_info(Path(args.out), {"run": run_info("msbench run", params, args.seed, extra)})
    if not args.no_report and "summary" in tables:
        from .report import key_numbers

        write_leaderboard(tables, Path(args.out) / "LEADERBOARD.md")
        key_numbers(tables).to_csv(
            Path(args.out) / "key_numbers.csv", index=False, float_format="%.4g"
        )


def _population(args: argparse.Namespace) -> None:
    from . import population as pop

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fits = pop.individual_oman_fits()
    fits.to_csv(out / "individual_oman_fits.csv", index=False, float_format="%.6g")
    effects = pop.cue_effects()
    effects.to_csv(out / "cue_effects.csv", index=False, float_format="%.6g")
    summary = pop.summarise_cue_effects(effects)
    summary.to_csv(out / "cue_effects_summary.csv", index=False, float_format="%.6g")
    days = pop.day_to_day_variation()
    days.to_csv(out / "day_to_day_variation.csv", index=False, float_format="%.6g")
    write_run_info(out, {"population": run_info("msbench population", {})})
    medians = fits[["k1", "tau1", "tau2"]].median().round(1).to_dict()
    print(f"Oman fits, medians over {len(fits)} participants: {medians}")
    print(f"Published medians (Irmak et al. 2022): {pop.IRMAK2022_MEDIANS}")
    print(summary.round(3).to_string(index=False))
    print(days.round(3).to_string(index=False))


def _report(args: argparse.Namespace) -> None:
    import pandas as pd

    from .report import key_numbers, write_leaderboard

    out = Path(args.results)
    tables = {p.stem: pd.read_csv(p) for p in out.glob("*.csv") if p.stem != "key_numbers"}
    write_leaderboard(tables, out / "LEADERBOARD.md")
    if "summary" not in tables:
        print("key_numbers.csv left out: the results hold no summary.csv", file=sys.stderr)
        return
    numbers = key_numbers(tables)
    numbers.to_csv(out / "key_numbers.csv", index=False, float_format="%.4g")
    print(numbers.T.to_string())


def _figures(args: argparse.Namespace) -> None:
    if args.which == "vision":
        from .figures.vision_journey import run

        for path in run(Path(args.out), args.seed):
            print(path)
        return
    from .plots import make_figures

    for path in make_figures(Path(args.results)):
        print(path)


def _routes_config(args: argparse.Namespace):
    from .routes import require_extras
    from .routes.config import RouteConfig

    require_extras()
    return RouteConfig.load(args.config)


def _routes_build(args: argparse.Namespace) -> None:
    from .routes.build import build_all

    cfg = _routes_config(args)
    summary = build_all(
        Path(args.routes),
        Path(args.out),
        cfg,
        offline=args.offline_graph,
        only=args.only,
    )
    print(summary.round(3).to_string(index=False))


def _routes_validate(args: argparse.Namespace) -> None:
    from .routes import PACKAGES
    from .routes.preview import load_route
    from .routes.validate import find_route_csv, validate_drive, write_validation

    cfg = _routes_config(args)
    route = load_route(find_route_csv(args.route, Path(args.routes_dir)))
    val = validate_drive(route, Path(args.drive), args.participant, args.session, cfg)
    out = Path(args.out) if args.out else Path(args.routes_dir) / "validation"
    md, pdf = write_validation(val, out, cfg)
    params = {
        "route": args.route,
        "drive": Path(args.drive).as_posix(),
        "participant": args.participant,
        "session": args.session,
        "config": cfg.as_dict(),
    }
    info = run_info("msbench routes validate", params, packages=PACKAGES)
    write_run_info(
        out / f"{args.route}.run_info.json", {"validate": info | {"r": val.r, "rmse": val.rmse}}
    )
    print(f"{args.route}: r = {val.r:.3f}, RMSE = {val.rmse:.3f} m/s^2, bins = {val.n_bins}")
    print(md)
    print(pdf)


def _routes_synthetic(args: argparse.Namespace) -> None:
    from .routes.preview import load_route
    from .routes.validate import find_route_csv, synthetic_drive

    cfg = _routes_config(args)
    route = load_route(find_route_csv(args.route, Path(args.routes_dir)))
    print(synthetic_drive(route, Path(args.out), cfg, seed=args.seed))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="msbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show datasets and models").set_defaults(func=_list)
    run = sub.add_parser("run", help="run the prediction benchmark")
    run.add_argument("--datasets", nargs="*", help="dataset ids (default: all installed)")
    run.add_argument(
        "--folder", nargs="*", default=[], help="folders in the CSV layout of datasets/folder.py"
    )
    run.add_argument(
        "--tiers",
        nargs="*",
        default=["published", "structure"],
        choices=["published", "structure", "automl"],
        help="automl adds the AutoGluon baseline (needs the automl extra)",
    )
    run.add_argument("--protocols", nargs="*", default=["lopo", "personal", "forecast"])
    run.add_argument("--only", nargs="*", help="keep entrants whose name contains a token")
    run.add_argument("--out", default="results", help="output directory")
    run.add_argument(
        "--starts", type=int, default=3, help="optimiser starts per fit around the declared values"
    )
    run.add_argument(
        "--spread",
        type=int,
        default=7,
        help="further starts per fit with the time constants spread over their bounds",
    )
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--workers",
        type=int,
        default=max((os.cpu_count() or 2) - 2, 1),
        help="processes that share the entrants (default: all processors but two)",
    )
    run.add_argument("--no-report", action="store_true")
    run.set_defaults(func=_run)
    population = sub.add_parser(
        "population", help="individual parameters and cue effects estimated from open data"
    )
    population.add_argument("--out", default="results/population")
    population.set_defaults(func=_population)
    report = sub.add_parser("report", help="rebuild the leaderboard from saved result tables")
    report.add_argument("--results", default="results/prediction")
    report.set_defaults(func=_report)
    figures = sub.add_parser("figures", help="draw figures from the result tables")
    figures.add_argument(
        "which", nargs="?", choices=("all", "vision"), default="all", help="default: all tables"
    )
    figures.add_argument("--results", default="results", help="result tables (all)")
    figures.add_argument("--out", default="results/figures", help="output folder (vision)")
    figures.add_argument("--seed", type=int, default=0, help="seed of the simulation (vision)")
    figures.set_defaults(func=_figures)
    from .design.cli import add_parser as add_design_parser

    add_design_parser(sub)

    routes = sub.add_parser("routes", help="route library: build profiles, validate drives")
    rsub = routes.add_subparsers(dest="routes_command", required=True)

    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", help="TOML file that overrides keys of routes/config.toml")

    build = rsub.add_parser("build", help="plan the candidate routes on OpenStreetMap data")
    build.add_argument("--routes", default="routes/candidates", help="folder of route YAML files")
    build.add_argument("--out", default="results/routes")
    build.add_argument("--offline-graph", help="GraphML or OSM XML file instead of the download")
    build.add_argument("--only", nargs="*", help="route ids to build")
    _common(build)
    build.set_defaults(func=_routes_build)
    validate = rsub.add_parser("validate", help="compare a recorded drive with a planned route")
    validate.add_argument("--route", required=True, help="route id, for example L1")
    validate.add_argument("--drive", required=True, help="kit session folder with gps/ and motion/")
    validate.add_argument("--participant")
    validate.add_argument("--session")
    validate.add_argument("--routes-dir", default="results/routes", help="output of routes build")
    validate.add_argument("--out", help="default: <routes-dir>/validation")
    _common(validate)
    validate.set_defaults(func=_routes_validate)
    synthetic = rsub.add_parser(
        "synthetic", help="write a synthetic drive in the kit folder format"
    )
    synthetic.add_argument("--route", required=True)
    synthetic.add_argument("--out", required=True)
    synthetic.add_argument("--routes-dir", default="results/routes")
    synthetic.add_argument("--seed", type=int, default=0)
    _common(synthetic)
    synthetic.set_defaults(func=_routes_synthetic)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
