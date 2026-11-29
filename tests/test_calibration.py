import json

import numpy as np
import pytest

from signs.analysis.calibration import (
    CALIBRATION_FILE,
    FITS,
    RELIABILITY_FILE,
    RISK_COVERAGE_FILE,
    TEMPERATURE_FILE,
    DamagedValidation,
    aurc,
    calibrate_run,
    calibration_table,
    fit_comparison,
    fit_files,
    fit_table,
    fit_temperature,
    nll,
    reliability,
    risk_at,
    risk_coverage,
    selective,
    softmax,
    summarize,
    threshold_for_risk,
)
from signs.analysis.metrics import expected_calibration_error
from signs.cli import main
from signs.training.trainer import train


def _sampled(temperature_true: float, n: int = 4000, classes: int = 5, seed: int = 0):
    """Logits whose labels are drawn from softmax(logits / T): T is the right answer."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 3, (n, classes))
    probabilities = softmax(logits, temperature_true)
    labels = np.array([rng.choice(classes, p=p) for p in probabilities])
    return logits, labels


@pytest.mark.parametrize("truth", [0.5, 2.0])
def test_fit_temperature_recovers_the_true_one(truth):
    logits, labels = _sampled(truth)
    assert fit_temperature(logits, labels) == pytest.approx(truth, rel=0.1)


def test_scaling_lowers_nll_and_ece_and_keeps_predictions():
    logits, labels = _sampled(2.0)
    temperature = fit_temperature(logits, labels)
    assert nll(logits, labels, temperature) < nll(logits, labels)
    before, after = softmax(logits), softmax(logits, temperature)
    assert (before.argmax(1) == after.argmax(1)).all()
    correct = before.argmax(1) == labels
    assert expected_calibration_error(after.max(1), correct) < expected_calibration_error(
        before.max(1), correct
    )
    with pytest.raises(ValueError):
        fit_temperature(np.zeros((0, 3)), np.zeros(0, dtype=int))


def test_reliability_bins_match_the_ece():
    rng = np.random.default_rng(1)
    confidences = rng.uniform(0, 1, 500)
    correct = rng.uniform(0, 1, 500) < confidences**2
    bins = reliability(confidences, correct)
    assert sum(b["count"] for b in bins) == 500
    ece = sum(b["count"] / 500 * abs(b["confidence"] - b["accuracy"]) for b in bins if b["count"])
    assert ece == pytest.approx(expected_calibration_error(confidences, correct), abs=1e-5)


def test_risk_coverage_puts_confident_answers_first():
    confidences = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([1, 1, 0, 1])
    coverage, risk = risk_coverage(confidences, correct)
    assert coverage.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([0, 0, 1 / 3, 1 / 4])
    assert aurc(confidences, correct) == pytest.approx((1 / 3 + 1 / 4) / 4)
    assert risk_at(np.array([0.5, 1.0]), coverage, risk).tolist() == pytest.approx([0, 0.25])
    # A model that puts its mistakes last has a lower area.
    assert aurc([0.9, 0.8, 0.7, 0.6], [1, 1, 1, 0]) < aurc([0.9, 0.8, 0.7, 0.6], [0, 1, 1, 1])


def test_threshold_keeps_the_risk_and_respects_ties():
    confidences = np.array([0.95, 0.9, 0.9, 0.8, 0.7])
    correct = np.array([1, 1, 0, 1, 1])
    # Risk 0 allowed: only the 0.95 answer qualifies, the 0.9 tie holds a mistake.
    assert threshold_for_risk(confidences, correct, 0.0) == 0.95
    # 1 mistake in 5 is 20%: everything can be answered.
    assert threshold_for_risk(confidences, correct, 0.2) == 0.7
    assert threshold_for_risk([0.9], [0], 0.0) > 1
    assert selective(confidences, correct, 0.9) == (0.6, pytest.approx(1 / 3))
    assert selective(confidences, correct, 1.5) == (0.0, "")


def test_calibrate_run_summary_and_cli(tiny_config, tmp_path):
    tiny_config.train.epochs = 1
    run_dirs = []
    for seed in (0, 1):
        tiny_config.seed = seed
        tiny_config.run_name = f"tiny-seed{seed}"
        train(tiny_config)
        run_dirs.append(tiny_config.run_dir)

    rows = calibrate_run(run_dirs[0], ["jpeg"], [2, 4])["clean"]
    assert [(r["degradation"], r["severity"]) for r in rows] == [
        ("clean", 0),
        ("jpeg", 2),
        ("jpeg", 4),
    ]
    for name in (CALIBRATION_FILE, RELIABILITY_FILE, RISK_COVERAGE_FILE, TEMPERATURE_FILE):
        assert (run_dirs[0] / name).is_file()
    scores = json.loads((run_dirs[0] / TEMPERATURE_FILE).read_text())
    assert 0.05 <= scores["temperature"] <= 20
    assert scores["val_nll_after"] <= scores["val_nll_before"] + 1e-9
    with pytest.raises(ValueError):
        calibrate_run(run_dirs[0], ["rain"])

    main(["calibrate", str(run_dirs[1]), "--degradations", "jpeg", "--severities", "2", "4"])
    summary = summarize({"tiny": run_dirs})
    assert [r["seeds"] for r in summary["conditions"]] == [2, 2, 2]
    assert {r["group"] for r in summary["curves"]} == {"clean", "severity 2", "severity 4"}
    assert "| tiny |" in calibration_table(summary)

    out = tmp_path / "calibration"
    main(["calibration-summary", "tiny=" + ",".join(map(str, run_dirs)), "--out", str(out)])
    for name in ("calibration.md", "reliability.png", "risk_coverage.png", "ece_by_severity.png"):
        assert (out / name).is_file()
    with pytest.raises(FileNotFoundError, match="signs calibrate"):
        summarize({"none": [run_dirs[0].parent / "missing"]})


def test_hog_runs_are_refused(fake_data_dir, tmp_path):
    from signs.config import load_config

    config = load_config(
        None,
        [
            f"data.data_dir={fake_data_dir}",
            "data.split=random",
            "data.image_size=24",
            "model.name=hog_svm",
            "model.pretrained=false",
            "model.freeze_features=false",
            "model.hog.svm_c=0.1",
            f"runs_dir={tmp_path}",
            "run_name=hog",
        ],
    )
    train(config)
    with pytest.raises(ValueError, match="HOG"):
        calibrate_run(config.run_dir)


def test_damaged_validation_draws_repeat(fake_data_dir):
    from signs.data.dataset import SignDataset

    base = SignDataset(fake_data_dir, "train", None)
    names = ["jpeg", "haze", "low_light"]
    first = DamagedValidation(base, names, transform=lambda image: image, seed=0)
    again = DamagedValidation(base, names, transform=lambda image: image, seed=0)
    assert first.draws == again.draws
    assert set(first.families) <= set(names) and len(set(first.families)) > 1
    assert all(1 <= severity <= 5 for _, severity in first.draws)
    assert (first[0][0].tobytes(), first[0][1]) == (again[0][0].tobytes(), again[0][1])
    with pytest.raises(ValueError):
        DamagedValidation(SignDataset(fake_data_dir, "train", lambda x: x), names, None)


def test_every_fit_scores_the_same_test_images(tiny_config, tmp_path):
    tiny_config.train.epochs = 1
    train(tiny_config)
    run_dir = tiny_config.run_dir
    results = calibrate_run(run_dir, ["jpeg", "haze"], [3], fits=FITS)
    assert list(results) == list(FITS)
    for fit, rows in results.items():
        files = fit_files(fit)
        for name in files.values():
            assert (run_dir / name).is_file()
        # T rescales the logits and never changes the answers.
        assert [r["accuracy"] for r in rows] == [r["accuracy"] for r in results["clean"]]
    held_out = json.loads((run_dir / fit_files("held_out")["temperature"]).read_text())
    assert "exact" not in held_out
    assert set(held_out["held_out"]) == {"jpeg", "haze"}
    by_name = {r["degradation"]: r["temperature"] for r in results["held_out"]}
    assert by_name["haze"] == held_out["held_out"]["haze"]["temperature"]
    with pytest.raises(ValueError):
        calibrate_run(run_dir, ["jpeg"], [3], fits=["held_out"])
    with pytest.raises(ValueError):
        fit_files("tuned")

    summaries = {fit: summarize({"tiny": [run_dir]}, fit) for fit in FITS}
    rows = fit_comparison(summaries)
    assert [r["fit"] for r in rows] == list(FITS)
    # held_out reports the T its degraded rows used, one per family.
    families = [r["temperature"] for r in results["held_out"] if r["degradation"] != "clean"]
    assert rows[-1]["temperature"] == pytest.approx(np.mean(families), abs=1e-6)

    # A clean file from before the temperature column still summarizes.
    path = run_dir / CALIBRATION_FILE
    lines = [line.split(",") for line in path.read_text().splitlines()]
    column = lines[0].index("temperature")
    kept = [",".join(c for i, c in enumerate(line) if i != column) for line in lines]
    path.write_text("\n".join(kept) + "\n")
    assert summarize({"tiny": [run_dir]})["conditions"][0]["temperature"] == ""
    assert fit_comparison({"clean": summarize({"tiny": [run_dir]})})[0]["temperature"] > 0
    assert rows[0]["worst_severity"] == 3
    assert "clean + damaged validation" in fit_table(rows)

    out = tmp_path / "fits"
    main(["calibration-summary", f"tiny={run_dir}", "--out", str(out), "--fit-on", *FITS])
    for name in ("fit_comparison.md", "fit_comparison.csv", "fit_comparison.png"):
        assert (out / name).is_file()
    assert (out / "damaged" / "calibration.md").is_file()
    # Every fit is on disk: the command has nothing left to do.
    main(["calibrate", str(run_dir), "--degradations", "jpeg", "haze", "--fit-on", *FITS])
