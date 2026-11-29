"""The `signs` command: one entry point for every step of the pipeline.

signs download
signs explore
signs gtsdb-download
signs gtsdb-explore
signs train   --config configs/mobilenet_frozen.yaml [--set train.epochs=10]
signs eval    --run runs/mobilenet_frozen
signs predict path/to/sign.jpg --run runs/mobilenet_frozen
"""

import argparse
from pathlib import Path

from signs.config import load_config

DEFAULT_CONFIG = "configs/mobilenet_frozen.yaml"


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"YAML config (default: {DEFAULT_CONFIG} when present, else built-in defaults)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one config value, e.g. --set train.epochs=10 (repeatable)",
    )


def _config(args):
    path = args.config
    if path is None and Path(DEFAULT_CONFIG).is_file():
        path = Path(DEFAULT_CONFIG)
    overrides = list(args.overrides)
    if getattr(args, "run_name", None):
        overrides.append(f"run_name={args.run_name}")
    if getattr(args, "seed", None) is not None:
        overrides.append(f"seed={args.seed}")
    return load_config(path, overrides)


def _default_run(args) -> Path:
    if args.run is not None:
        return args.run
    config = load_config(Path(DEFAULT_CONFIG) if Path(DEFAULT_CONFIG).is_file() else None)
    return config.run_dir


def cmd_download(args) -> None:
    from signs.data.download import download

    download(Path(_config(args).data.data_dir))


def cmd_gtsdb_download(args) -> None:
    from signs.detection.gtsdb import download

    download(args.data_dir, keep_archive=args.keep_archive)


def cmd_gtsdb_explore(args) -> None:
    from signs.detection.explore import explore

    explore(args.data_dir, args.out)


def cmd_proposals(args) -> None:
    import json

    from signs.detection import gtsdb
    from signs.detection import proposal_eval as pe

    boxes = gtsdb.parse_ground_truth(args.data_dir / "gt.txt")
    split = gtsdb.official_split(boxes)
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "config.json"
    if args.tune:
        names = split["train"][:: args.tune_step]
        config, rows = pe.tune(args.data_dir, names, boxes, args.budget, args.workers)
        config_path.write_text(json.dumps(pe.config_to_dict(config), indent=2) + "\n")
        from signs.runs import write_csv, write_json

        write_csv(args.out / "tuning.csv", rows)
        write_json(args.out / "tuning.json", {"tune_step": args.tune_step, "budget": args.budget})
        print(f"saved {config_path} and {args.out / 'tuning.csv'}")
    config = pe.load_config(config_path)
    summaries = []
    for side in args.splits:
        result = pe.evaluate(args.data_dir, split[side], boxes, config, args.workers)
        summary = pe.write_report(args.out, side, result, config)
        summaries.append(summary)
        recall = summary["recall"]
        print(
            f"{side}: recall {recall['all']['recall']:.3f} of {recall['all']['signs']} signs, "
            f"{summary['proposals_per_photo']:.1f} proposals/photo, "
            f"{summary['seconds_per_photo']:.2f} s/photo"
        )
        for key, row in recall.items():
            if key != "all":
                print(f"  {key:>12}: {row['recall']}  ({row['found']}/{row['signs']})")
    print(f"saved {pe.write_markdown(args.out, summaries, pe.provenance(args.out))}")
    example = split["train"][0] if "00073.png" not in split["train"] else "00073.png"
    pe.example_figure(args.data_dir, example, boxes[example], config, args.out / "example.png")
    print(f"saved {args.out / 'example.png'}")


def cmd_verify(args) -> None:
    from signs.detection import pipeline

    pipeline.fit(
        args.data_dir,
        args.proposal_config,
        args.out,
        pipeline.CACHE_DIR / "verifier.pkl",
        jitters=args.jitters,
        workers=args.workers,
    )


def cmd_detect(args) -> None:
    from signs.detection import gtsdb, pipeline, report, verify
    from signs.detection import proposal_eval as pe

    proposal_config = args.proposal_config
    boxes = gtsdb.parse_ground_truth(args.data_dir / "gt.txt")
    split = gtsdb.official_split(boxes)
    config = pe.load_config(proposal_config)
    cut = None
    for side in args.splits:
        csv_path = pipeline.CACHE_DIR / f"detections_{args.tag}_{side}.csv"
        detections = pipeline.detect_split(
            args.data_dir,
            side,
            proposal_config,
            pipeline.CACHE_DIR / "verifier.pkl",
            args.classifier,
            csv_path,
            args.workers,
        )
        if cut is None:
            if side != "val":
                raise ValueError("list val first: the verifier cut is chosen on it")
            from signs.detection import metrics

            cut = metrics.category_scores(detections, boxes, split["val"])["any sign"][
                "best_f1_score_cut"
            ]
        proposals = verify.proposals_for(
            args.data_dir, split[side], config, pipeline.CACHE_DIR / f"proposals_{side}.json"
        )
        scores = report.write(args.out, side, detections, proposals, boxes, split[side], cut)
        print(
            f"{side}: "
            + ", ".join(f"{k} AP {v['average_precision']:.3f}" for k, v in scores.items())
        )
        print(f"saved {args.out / f'detection_{side}.md'}")
        if side == "test":
            busy = sorted(split[side], key=lambda n: -len(boxes[n]))
            shown = [busy[0], busy[len(busy) // 4], busy[len(busy) // 2], busy[-1]]
            report.scenes_figure(
                args.data_dir, detections, boxes, shown, cut, args.out / "scenes_test.png"
            )
            print(f"saved {args.out / 'scenes_test.png'}")


def cmd_detect_degraded(args) -> None:
    import json

    from signs.data.degradations import DEGRADATIONS
    from signs.detection import pipeline, robustness

    cut = json.loads((args.detection_dir / "scores_val.json").read_text())["score_cut"]
    classifiers = dict(item.split("=", 1) for item in args.classifiers)
    names = list(DEGRADATIONS) if args.degradations == ["all"] else args.degradations
    conditions = [("clean", 0)] + [(n, s) for n in names for s in args.severities]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = robustness.run(
        args.data_dir,
        args.proposal_config,
        pipeline.CACHE_DIR / "verifier.pkl",
        classifiers,
        cut,
        conditions,
        args.out / "detection_degraded.csv",
        args.workers,
    )
    tags = list(classifiers)
    robustness.figure(rows, args.out / "detection_degraded.png", tags)
    (args.out / "detection_degraded.md").write_text(robustness.markdown(rows, tags))
    print(f"saved {args.out / 'detection_degraded.md'} and the figure next to it")


def cmd_demo_bundle(args) -> None:
    from signs import demo

    folder = demo.bundle(args.out)
    written = demo.export_examples(folder)
    print(f"saved the demo bundle to {folder} ({len(written)} examples)")


def cmd_explore(args) -> None:
    from signs.explore import explore

    explore(_config(args).data, args.out)


def cmd_tracks(args) -> None:
    from signs.data.tracks import track_structure
    from signs.runs import write_json

    stats = track_structure(_config(args).data)
    for key, value in stats.items():
        print(f"{key}: {value}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, stats)
        print(f"saved {args.out}")


def cmd_hog_figure(args) -> None:
    from signs.data.dataset import preview_dataset
    from signs.models.hog_svm import HogTransform
    from signs.viz.figures import plot_hog_examples

    config = _config(args)
    transform = HogTransform(config.data.image_size, config.model.hog)
    plot_hog_examples(preview_dataset(config.data), transform, args.classes, args.out)
    print(f"saved {args.out}")


def _example_sign(data_dir, class_id: int, min_size: int):
    """The first test image of a class at least min_size pixels across: (image, row)."""
    from signs.data.dataset import SignDataset

    test = SignDataset(data_dir, "test", transform=None)
    for index, label in enumerate(test.labels):
        if label == class_id:
            image, _ = test[index]
            if min(image.size) >= min_size:
                return image, index
    raise ValueError(f"no test image of class {class_id} is at least {min_size} pixels across")


def _labelled(texts, default_label) -> dict:
    """Parse [LABEL=]PATH[,PATH...] arguments into {label: [paths]}."""
    models = {}
    for text in texts:
        label, _, folders = text.rpartition("=")
        paths = [Path(folder) for folder in folders.split(",") if folder]
        if not paths:
            raise ValueError(f"no run given in {text!r}")
        label = label or default_label(paths[0])
        if label in models:
            raise ValueError(f"two models are labelled {label!r}; name them with LABEL=")
        models[label] = paths
    return models


def cmd_degrade(args) -> None:
    from PIL import Image

    from signs.class_names import CLASS_NAMES
    from signs.viz.figures import plot_degradation_grid

    if args.image is not None:
        image, title = Image.open(args.image).convert("RGB"), ""
    else:
        image, index = _example_sign(_config(args).data.data_dir, args.class_id, args.min_size)
        title = (
            f"{CLASS_NAMES[args.class_id]}, test image {index} ({image.size[0]}×{image.size[1]}): "
            "each degradation at severities 1 to 5"
        )
    if args.restore:
        from signs.viz.figures import plot_restoration_examples

        out = args.out or Path("results/figures/restorations.png")
        plot_restoration_examples(image, out, seed=args.seed)
    else:
        out = args.out or Path("results/figures/degradations.png")
        plot_degradation_grid(image, out, seed=args.seed, title=title)
    print(f"saved {out}")


def cmd_restoration_quality(args) -> None:
    from signs.analysis.restoration_quality import restoration_quality
    from signs.runs import write_csv

    rows = restoration_quality(_config(args).data.data_dir, images=args.images, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)
    print(f"saved {args.out}")


def cmd_train(args) -> None:
    from signs.training.trainer import train

    train(_config(args), overwrite=args.overwrite)


def cmd_experiment(args) -> None:
    from signs.experiment import run_experiment

    run_experiment(_config(args), args.seeds, args.results, overwrite=args.overwrite)


def cmd_table(args) -> None:
    from signs.experiment import table_paths, write_table

    print(write_table(args.summaries, args.out, kind=args.kind, runs_dir=args.runs_dir), end="")
    csv_path, md_path = table_paths(args.out)
    print(f"saved {csv_path} and {md_path}")


def cmd_profile(args) -> None:
    from signs.analysis.profile import profile_run
    from signs.runs import write_json

    for run in args.runs:
        stats = profile_run(run, images=args.images, threads=args.threads)
        write_json(Path(run) / "profile.json", stats)
        print(
            f"{run}: {stats['parameters']:,} parameters, {stats['file_megabytes']:.2f} MB, "
            f"{stats['latency_ms']:.1f} ms/image on {stats['latency_threads']} thread(s)"
        )


def cmd_curves(args) -> None:
    from signs.viz.figures import plot_validation_curves

    runs = {}
    for text in args.runs:
        label, _, folder = text.rpartition("=")
        runs[label or Path(folder).name] = Path(folder)
    plot_validation_curves(runs, args.out)
    print(f"saved {args.out}")


def cmd_benchmark(args) -> None:
    from signs.analysis.robustness import RESTORED_FILE, ROBUSTNESS_FILE, benchmark_run

    name = RESTORED_FILE if args.restore else ROBUSTNESS_FILE
    for run in args.runs:
        if (Path(run) / name).is_file() and not args.overwrite:
            print(f"{run}: {name} exists, skipping (--overwrite to score again)")
            continue
        benchmark_run(
            run,
            args.degradations,
            args.severities,
            seed=args.seed,
            workers=args.workers,
            restore=args.restore,
        )
        print(f"saved {Path(run) / name}")


def cmd_robustness(args) -> None:
    from signs.analysis.robustness import degradation_table, summarize
    from signs.runs import write_csv
    from signs.viz.figures import plot_robustness_curves, plot_robustness_heatmap

    def default_label(first: Path) -> str:
        if first.name == "robustness_restored.csv":
            return first.parent.name + " restored"
        return first.parent.name if first.suffix == ".csv" else first.name

    summary = summarize(_labelled(args.models, default_label))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "robustness.csv", summary)
    table = degradation_table(summary)
    (out / "robustness.md").write_text(table)
    plot_robustness_heatmap(summary, out / "robustness_heatmap.png")
    plot_robustness_curves(summary, out / "robustness_accuracy.png", metric="accuracy")
    figures = 2
    # HOG + SVM has no probabilities: without a network there is no ECE to draw.
    if any(row["ece_mean"] != "" for row in summary):
        plot_robustness_curves(summary, out / "robustness_ece.png", metric="ece")
        figures += 1
    print(table, end="")
    print(f"saved robustness.csv, robustness.md and {figures} figures in {out}")


def cmd_frequency(args) -> None:
    from signs.analysis.frequency import FREQUENCY_FILE, frequency_run

    for run in args.runs:
        if (Path(run) / FREQUENCY_FILE).is_file() and not args.overwrite:
            print(f"{run}: {FREQUENCY_FILE} exists, skipping (--overwrite to score again)")
            continue
        frequency_run(run, args.cutoffs, workers=args.workers)
        print(f"saved {Path(run) / FREQUENCY_FILE}")


def cmd_frequency_summary(args) -> None:
    from signs.analysis.frequency import frequency_table, summarize
    from signs.runs import load_run_config, write_csv
    from signs.viz.figures import plot_frequency_curves, plot_frequency_examples

    models = _labelled(args.models, lambda first: first.name)
    summary = summarize(models)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "frequency.csv", summary)
    table = frequency_table(summary)
    (out / "frequency.md").write_text(table)
    plot_frequency_curves(summary, out / "frequency.png")
    first_run = next(iter(models.values()))[0]
    data = load_run_config(first_run).data
    image, _ = _example_sign(data.data_dir, args.class_id, args.min_size)
    cutoffs = sorted({row["cutoff"] for row in summary if row["cutoff"] != ""})
    plot_frequency_examples(image, data.image_size, cutoffs, out / "frequency_examples.png")
    print(table, end="")
    print(f"saved frequency.csv, frequency.md and 2 figures in {out}")


def cmd_gradcam(args) -> None:
    from signs.analysis.gradcam import attention_shift, degraded_examples, gallery_examples
    from signs.runs import write_csv
    from signs.viz.figures import plot_gradcam_degraded, plot_gradcam_gallery

    for run in args.runs:
        out = args.out / Path(run).name
        out.mkdir(parents=True, exist_ok=True)
        rows = attention_shift(
            run, args.degradations, args.severity, images=args.images, seed=args.seed
        )
        write_csv(out / "attention.csv", rows)
        found = gallery_examples(run, per_row=args.per_row, seed=args.seed)
        plot_gradcam_gallery(
            found, out / "gradcam_gallery.png", title=f"{Path(run).name}: speed limits"
        )
        grid = degraded_examples(run, severity=args.severity, seed=args.seed)
        plot_gradcam_degraded(
            grid,
            out / "gradcam_degraded.png",
            title=(
                f"{Path(run).name}: heatmap of the predicted class, clean and at severity "
                f"{args.severity} (red title: wrong)"
            ),
        )
        print(f"saved attention.csv and 2 figures in {out}")


def cmd_calibrate(args) -> None:
    from signs.analysis.calibration import calibrate_run, fit_files

    for run in args.runs:
        fits = args.fit_on
        if not args.overwrite:
            fits = [f for f in fits if not (Path(run) / fit_files(f)["calibration"]).is_file()]
            if not fits:
                print(f"{run}: already calibrated for every fit, skipping (--overwrite to redo)")
                continue
        calibrate_run(
            run,
            args.degradations,
            args.severities,
            seed=args.seed,
            workers=args.workers,
            target_risk=args.target_risk,
            fits=fits,
        )
        print(f"saved calibration files in {run}")


def _calibration_folder(summary: dict, out: Path) -> None:
    from signs.analysis.calibration import calibration_table
    from signs.runs import write_csv
    from signs.viz.figures import plot_ece_by_severity, plot_reliability, plot_risk_coverage

    out.mkdir(parents=True, exist_ok=True)
    for name in ("conditions", "reliability", "curves", "runs"):
        write_csv(out / f"{name}.csv", summary[name])
    table = calibration_table(summary)
    (out / "calibration.md").write_text(table)
    targets = {r["target_risk"] for r in summary["runs"]}
    plot_reliability(summary["reliability"], out / "reliability.png")
    plot_risk_coverage(
        summary["curves"],
        out / "risk_coverage.png",
        target_risk=targets.pop() if len(targets) == 1 else None,
    )
    plot_ece_by_severity(summary["conditions"], out / "ece_by_severity.png")
    print(table, end="")
    print(f"saved 4 tables, calibration.md and 3 figures in {out}")


def cmd_calibration_summary(args) -> None:
    from signs.analysis.calibration import fit_comparison, fit_table, summarize
    from signs.runs import write_csv
    from signs.viz.figures import plot_fit_comparison

    models = _labelled(args.models, lambda first: first.name)
    fits = list(dict.fromkeys(args.fit_on))
    if len(fits) == 1:
        _calibration_folder(summarize(models, fits[0]), args.out)
        return
    summaries = {fit: summarize(models, fit) for fit in fits}
    for fit, summary in summaries.items():
        _calibration_folder(summary, args.out / fit)
    rows = fit_comparison(summaries)
    write_csv(args.out / "fit_comparison.csv", rows)
    table = fit_table(rows)
    (args.out / "fit_comparison.md").write_text(table)
    plot_fit_comparison(rows, args.out / "fit_comparison.png")
    print(table, end="")
    print(f"saved fit_comparison.csv, .md and .png in {args.out}")


def cmd_restoration_gain(args) -> None:
    import csv

    from signs.analysis.restoration_quality import rank_correlation, restoration_gain
    from signs.runs import write_csv
    from signs.viz.figures import plot_restoration_gain

    def read(path):
        with Path(path).open() as handle:
            return list(csv.DictReader(handle))

    gains = restoration_gain(
        read(args.quality), read(args.strategies), args.baseline, args.restored
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out.with_suffix(".csv"), gains)
    plot_restoration_gain(gains, args.out.with_suffix(".png"))
    for metric in ("psnr_gain", "ssim_gain"):
        rho = rank_correlation([g[metric] for g in gains], [g["accuracy_gain"] for g in gains])
        print(f"Spearman correlation of {metric} with accuracy_gain: {rho:+.2f}")
    print(f"saved {args.out.with_suffix('.csv')} and {args.out.with_suffix('.png')}")


def cmd_eval(args) -> None:
    from signs.evaluate import evaluate

    evaluate(_default_run(args))


def cmd_predict(args) -> None:
    from signs.predict import predict
    from signs.runs import load_run_config

    run = _default_run(args)
    top = predict(run, args.image, top_k=args.top_k)
    svm = load_run_config(run).model.name == "hog_svm"
    print(f"file: {args.image}" + ("   (SVM scores, not probabilities)" if svm else ""))
    for name, score in top:
        print(f"  {score:+7.3f}  {name}" if svm else f"  {score:6.1%}  {name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="signs", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="fetch the GTSRB tables into data/hf/")
    _add_config_args(download)
    download.set_defaults(func=cmd_download)

    gtsdb_download = commands.add_parser(
        "gtsdb-download", help="fetch the GTSDB street photos and boxes into data/gtsdb/"
    )
    gtsdb_download.add_argument("--data-dir", type=Path, default=Path("data/gtsdb"))
    gtsdb_download.add_argument(
        "--keep-archive", action="store_true", help="keep the 1.7 GB zip after extracting"
    )
    gtsdb_download.set_defaults(func=cmd_gtsdb_download)

    gtsdb_explore = commands.add_parser(
        "gtsdb-explore", help="GTSDB split, sign counts and sizes, a few annotated scenes"
    )
    gtsdb_explore.add_argument("--data-dir", type=Path, default=Path("data/gtsdb"))
    gtsdb_explore.add_argument("--out", type=Path, default=Path("results/phase7/gtsdb"))
    gtsdb_explore.set_defaults(func=cmd_gtsdb_explore)

    proposals = commands.add_parser(
        "proposals", help="colour-and-shape sign proposals on GTSDB: recall and box count"
    )
    proposals.add_argument("--data-dir", type=Path, default=Path("data/gtsdb"))
    proposals.add_argument("--out", type=Path, default=Path("results/phase7/proposals"))
    proposals.add_argument(
        "--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"]
    )
    proposals.add_argument(
        "--tune",
        action="store_true",
        help="grid-search thresholds on training photos first, save config.json in --out",
    )
    proposals.add_argument(
        "--tune-step", type=int, default=4, help="tune on every n-th training photo (default 4)"
    )
    proposals.add_argument(
        "--budget",
        type=float,
        default=80.0,
        help="most proposals per photo the tuned config may average",
    )
    proposals.add_argument("--workers", type=int, default=6)
    proposals.set_defaults(func=cmd_proposals)

    verifier = commands.add_parser(
        "verify", help="fit the HOG + SVM sign/background verifier on GTSDB training photos"
    )
    verifier.add_argument("--data-dir", type=Path, default=Path("data/gtsdb"))
    verifier.add_argument("--out", type=Path, default=Path("results/phase7/detection"))
    verifier.add_argument(
        "--jitters", type=int, default=2, help="shifted copies of each true sign added as positives"
    )
    verifier.add_argument("--workers", type=int, default=6)
    verifier.add_argument(
        "--proposal-config",
        type=Path,
        default=Path("results/phase7/proposals/config.json"),
        help="proposer thresholds saved by `signs proposals --tune`",
    )
    verifier.set_defaults(func=cmd_verify)

    detect = commands.add_parser(
        "detect", help="detect and name signs on GTSDB photos, score AP per category"
    )
    detect.add_argument("--data-dir", type=Path, default=Path("data/gtsdb"))
    detect.add_argument("--out", type=Path, default=Path("results/phase7/detection"))
    detect.add_argument("--classifier", type=Path, default=Path("runs/cnn_scratch-seed0"))
    detect.add_argument("--tag", default="cnn_scratch", help="name of the detections file")
    detect.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    detect.add_argument("--workers", type=int, default=6)
    detect.add_argument(
        "--proposal-config",
        type=Path,
        default=Path("results/phase7/proposals/config.json"),
        help="proposer thresholds saved by `signs proposals --tune`",
    )
    detect.set_defaults(func=cmd_detect)

    degraded = commands.add_parser(
        "detect-degraded", help="the detector on damaged GTSDB test photos, stage by stage"
    )
    degraded.add_argument("--data-dir", type=Path, default=Path("data/gtsdb"))
    degraded.add_argument("--out", type=Path, default=Path("results/phase7/robustness"))
    degraded.add_argument(
        "--detection-dir",
        type=Path,
        default=Path("results/phase7/detection"),
        help="where `signs detect` saved scores_val.json (the verifier cut)",
    )
    degraded.add_argument(
        "--classifiers",
        nargs="+",
        default=["clean CNN=runs/cnn_scratch-seed0", "damage-trained CNN=runs/cnn_degrade-seed0"],
        metavar="LABEL=RUN",
        help="first one sets the stage shares",
    )
    degraded.add_argument("--degradations", nargs="+", default=["all"])
    degraded.add_argument("--severities", type=int, nargs="+", default=[1, 3, 5])
    degraded.add_argument("--workers", type=int, default=6)
    degraded.add_argument(
        "--proposal-config", type=Path, default=Path("results/phase7/proposals/config.json")
    )
    degraded.set_defaults(func=cmd_detect_degraded)

    demo_bundle = commands.add_parser(
        "demo-bundle", help="copy the weights, thresholds and examples the web demo loads"
    )
    demo_bundle.add_argument("--out", type=Path, default=Path("demo_bundle"))
    demo_bundle.set_defaults(func=cmd_demo_bundle)

    explore = commands.add_parser("explore", help="class counts and one photo per class")
    _add_config_args(explore)
    explore.add_argument("--out", type=Path, default=Path("runs/explore"))
    explore.set_defaults(func=cmd_explore)

    tracks = commands.add_parser("tracks", help="check that training rows form 30-frame tracks")
    _add_config_args(tracks)
    tracks.add_argument("--out", type=Path, default=None, help="also save the numbers as JSON")
    tracks.set_defaults(func=cmd_tracks)

    hog_figure = commands.add_parser("hog-figure", help="draw what HOG sees on a few signs")
    _add_config_args(hog_figure)
    hog_figure.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=[1, 14, 13, 17, 25, 38],
        help="class ids to show (default: 30 km/h, stop, yield, no entry, road work, keep right)",
    )
    hog_figure.add_argument("--out", type=Path, default=Path("results/figures/hog_examples.png"))
    hog_figure.set_defaults(func=cmd_hog_figure)

    degrade = commands.add_parser("degrade", help="draw one sign under every degradation")
    _add_config_args(degrade)
    degrade.add_argument("--image", type=Path, default=None, help="a photo (default: a test sign)")
    degrade.add_argument("--class-id", type=int, default=1, help="class of the test sign")
    degrade.add_argument(
        "--min-size", type=int, default=64, help="smallest side of the test sign, in pixels"
    )
    degrade.add_argument("--seed", type=int, default=0, help="seed for noise and blur direction")
    degrade.add_argument(
        "--restore",
        action="store_true",
        help="draw each degradation next to its restoration (results/figures/restorations.png)",
    )
    degrade.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default: results/figures/degradations.png, or restorations.png with --restore",
    )
    degrade.set_defaults(func=cmd_degrade)

    quality = commands.add_parser(
        "restoration-quality", help="PSNR and SSIM of degraded and restored test images"
    )
    _add_config_args(quality)
    quality.add_argument("--images", type=int, default=500, help="test images, spread evenly")
    quality.add_argument("--seed", type=int, default=0, help="seed for noise and blur direction")
    quality.add_argument("--out", type=Path, default=Path("results/restoration_quality.csv"))
    quality.set_defaults(func=cmd_restoration_quality)

    train = commands.add_parser("train", help="train a run into runs/<run_name>/")
    _add_config_args(train)
    train.add_argument("--run-name", help="override run_name from the config")
    train.add_argument("--seed", type=int, help="override the training seed")
    train.add_argument("--overwrite", action="store_true", help="replace an existing run")
    train.set_defaults(func=cmd_train)

    experiment = commands.add_parser(
        "experiment", help="train and evaluate one config over several seeds"
    )
    _add_config_args(experiment)
    experiment.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    experiment.add_argument("--results", type=Path, default=Path("results"))
    experiment.add_argument("--overwrite", action="store_true", help="retrain finished seeds")
    experiment.set_defaults(func=cmd_experiment)

    table = commands.add_parser("table", help="collect experiment summaries into one table")
    table.add_argument("summaries", type=Path, nargs="+", help="results/<name>.json files")
    table.add_argument("--out", type=Path, default=Path("results/table"))
    table.add_argument(
        "--kind",
        choices=["split", "models"],
        default="split",
        help="split: validation vs test; models: test scores with size, latency, training time",
    )
    table.add_argument(
        "--runs-dir", type=Path, default=Path("runs"), help="where the seed runs are (models)"
    )
    table.set_defaults(func=cmd_table)

    profile = commands.add_parser(
        "profile", help="parameters, file size and CPU latency of trained runs"
    )
    profile.add_argument("runs", type=Path, nargs="+", help="run folders")
    profile.add_argument("--images", type=int, default=200, help="test images to time")
    profile.add_argument("--threads", type=int, default=1, help="CPU threads for PyTorch")
    profile.set_defaults(func=cmd_profile)

    curves = commands.add_parser("curves", help="validation curves of several runs, together")
    curves.add_argument(
        "runs", nargs="+", metavar="[LABEL=]RUN", help="run folders, optionally labelled"
    )
    curves.add_argument("--out", type=Path, default=Path("results/curves.png"))
    curves.set_defaults(func=cmd_curves)

    benchmark = commands.add_parser(
        "benchmark", help="score runs on the test set under every degradation and severity"
    )
    benchmark.add_argument("runs", type=Path, nargs="+", help="run folders")
    benchmark.add_argument(
        "--degradations", nargs="+", default=None, help="names to score (default: all)"
    )
    benchmark.add_argument(
        "--severities", type=int, nargs="+", default=None, help="severities (default: 1 to 5)"
    )
    benchmark.add_argument("--seed", type=int, default=0, help="seed for noise and blur direction")
    benchmark.add_argument(
        "--workers", type=int, default=None, help="loader workers (default: the run's config)"
    )
    benchmark.add_argument(
        "--restore",
        action="store_true",
        help="restore each degraded image first; writes robustness_restored.csv",
    )
    benchmark.add_argument("--overwrite", action="store_true", help="score runs again")
    benchmark.set_defaults(func=cmd_benchmark)

    robustness = commands.add_parser(
        "robustness", help="compare benchmarked models: table, heatmap and curves"
    )
    robustness.add_argument(
        "models",
        nargs="+",
        metavar="[LABEL=]RUN[,RUN...]",
        help=(
            "one model per argument; several runs (seeds) separated by commas. "
            "A run folder means its robustness.csv; a .csv path is read as given"
        ),
    )
    robustness.add_argument("--out", type=Path, default=Path("results/robustness"))
    robustness.set_defaults(func=cmd_robustness)

    frequency = commands.add_parser(
        "frequency", help="score runs on low- and high-pass filtered test images"
    )
    frequency.add_argument("runs", type=Path, nargs="+", help="run folders")
    frequency.add_argument(
        "--cutoffs",
        type=float,
        nargs="+",
        default=None,
        help="fractions of the Nyquist frequency (default: 0.05 0.1 0.2 0.3 0.5 0.75)",
    )
    frequency.add_argument(
        "--workers", type=int, default=None, help="loader workers (default: the run's config)"
    )
    frequency.add_argument("--overwrite", action="store_true", help="score runs again")
    frequency.set_defaults(func=cmd_frequency)

    frequency_summary = commands.add_parser(
        "frequency-summary", help="compare models on filtered images: table and figures"
    )
    frequency_summary.add_argument(
        "models",
        nargs="+",
        metavar="[LABEL=]RUN[,RUN...]",
        help="one model per argument; several runs (seeds) separated by commas",
    )
    frequency_summary.add_argument("--out", type=Path, default=Path("results/frequency"))
    frequency_summary.add_argument(
        "--class-id", type=int, default=1, help="class of the example sign (default: 1)"
    )
    frequency_summary.add_argument(
        "--min-size", type=int, default=64, help="smallest example sign, in pixels"
    )
    frequency_summary.set_defaults(func=cmd_frequency_summary)

    gradcam = commands.add_parser(
        "gradcam", help="Grad-CAM galleries and how attention moves under degradation"
    )
    gradcam.add_argument("runs", type=Path, nargs="+", help="network run folders")
    gradcam.add_argument("--out", type=Path, default=Path("results/gradcam"))
    gradcam.add_argument(
        "--degradations", nargs="+", default=None, help="names to measure (default: all)"
    )
    gradcam.add_argument("--severity", type=int, default=3, help="severity (default: 3)")
    gradcam.add_argument(
        "--images", type=int, default=500, help="evenly spaced test images for attention.csv"
    )
    gradcam.add_argument("--per-row", type=int, default=6, help="examples per gallery row")
    gradcam.add_argument("--seed", type=int, default=0, help="seed for noise and blur direction")
    gradcam.set_defaults(func=cmd_gradcam)

    calibrate = commands.add_parser(
        "calibrate",
        help="fit a temperature on validation, then score calibration and selective prediction",
    )
    calibrate.add_argument("runs", type=Path, nargs="+", help="network run folders")
    calibrate.add_argument(
        "--degradations", nargs="+", default=None, help="names to score (default: all)"
    )
    calibrate.add_argument(
        "--severities", type=int, nargs="+", default=[1, 3, 5], help="severities (default: 1 3 5)"
    )
    calibrate.add_argument("--seed", type=int, default=0, help="seed for noise and blur direction")
    calibrate.add_argument(
        "--workers", type=int, default=None, help="loader workers (default: the run's config)"
    )
    calibrate.add_argument(
        "--target-risk",
        type=float,
        default=0.01,
        help="error rate the threshold allows on validation (default: 0.01)",
    )
    calibrate.add_argument(
        "--fit-on",
        nargs="+",
        default=["clean"],
        choices=["clean", "damaged", "mixed", "held_out"],
        help="validation images T and the threshold are fitted on, one or more (default: clean)",
    )
    calibrate.add_argument("--overwrite", action="store_true", help="score runs again")
    calibrate.set_defaults(func=cmd_calibrate)

    calibration_summary = commands.add_parser(
        "calibration-summary", help="compare calibrated models: table, reliability, risk–coverage"
    )
    calibration_summary.add_argument(
        "models",
        nargs="+",
        metavar="[LABEL=]RUN[,RUN...]",
        help="one model per argument; several runs (seeds) separated by commas",
    )
    calibration_summary.add_argument("--out", type=Path, default=Path("results/calibration"))
    calibration_summary.add_argument(
        "--fit-on",
        nargs="+",
        default=["clean"],
        choices=["clean", "damaged", "mixed", "held_out"],
        help="fits to summarize; with several, one folder each and a comparison (default: clean)",
    )
    calibration_summary.set_defaults(func=cmd_calibration_summary)

    gain = commands.add_parser(
        "restoration-gain", help="compare restoration's PSNR/SSIM gain with its accuracy gain"
    )
    gain.add_argument("--quality", type=Path, required=True, help="restoration-quality CSV")
    gain.add_argument("--strategies", type=Path, required=True, help="robustness.csv of a summary")
    gain.add_argument(
        "--baseline", default="nothing", help="label of the model without restoration"
    )
    gain.add_argument("--restored", default="restore", help="label of the same model, restored")
    gain.add_argument("--out", type=Path, default=Path("results/restoration_gain"))
    gain.set_defaults(func=cmd_restoration_gain)

    run_help = "run folder (default: the run of the default config)"
    evaluate = commands.add_parser("eval", help="score a run on the official test set")
    evaluate.add_argument("--run", type=Path, default=None, help=run_help)
    evaluate.set_defaults(func=cmd_eval)

    predict = commands.add_parser("predict", help="classify one image")
    predict.add_argument("image", type=Path)
    predict.add_argument("--run", type=Path, default=None, help=run_help)
    predict.add_argument("--top-k", type=int, default=3)
    predict.set_defaults(func=cmd_predict)

    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.exit(2, f"signs {args.command}: {error}\n")


if __name__ == "__main__":
    main()
