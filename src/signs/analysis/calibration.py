"""Calibration and selective prediction: when can a network's answer be trusted?

Temperature scaling (Guo et al., 2017) divides the logits by one number
T before the softmax. T > 1 lowers every confidence, T < 1 raises it,
and the predicted class never changes, so accuracy stays the same. T is
fitted on the clean validation images by minimizing the negative log
likelihood. The question here is whether a T fitted on clean images
still holds once the images are damaged.

Selective prediction lets the model answer only when its confidence
reaches a threshold. Sorting the test images from most to least
confident, the risk–coverage curve gives the error rate among the
answered images (risk) for each share of images answered (coverage).
Its area (AURC) is small when the wrong answers are the least confident
ones. A threshold is picked on clean validation images so that their
risk stays under a target, then applied as is to clean and damaged test
images: does the risk stay under the target, and how many images does
the model still answer?

`calibrate_run` writes into runs/<run>/:
calibration.csv    per condition: accuracy, NLL and ECE before and after
                   scaling, AURC, and coverage and risk at the threshold
reliability.csv    confidence bins, clean and degraded, before and after
risk_coverage.csv  risk at 100 coverage levels, clean and per severity
temperature.json   T, the threshold, and the validation scores
"""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from signs.analysis.metrics import expected_calibration_error
from signs.data.dataset import SignDataset, load_splits, make_loader
from signs.data.degradations import DEGRADATIONS, SEVERITIES, DegradedDataset
from signs.data.transforms import eval_transform
from signs.runs import load_run_config, load_trained_model, pick_device, write_csv

CALIBRATION_FILE = "calibration.csv"
RELIABILITY_FILE = "reliability.csv"
RISK_COVERAGE_FILE = "risk_coverage.csv"
TEMPERATURE_FILE = "temperature.json"
CLEAN = "clean"
# Scoring three severities keeps a run to a few minutes; the curves are smooth.
DEFAULT_SEVERITIES = (1, 3, 5)
TARGET_RISK = 0.01
BINS = 15
COVERAGES = np.linspace(0.01, 1.0, 100)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Mean negative log likelihood of the true class."""
    scaled = logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(shifted).sum(axis=1))
    return float(np.mean(log_norm - shifted[np.arange(len(labels)), labels]))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """The T in [0.05, 20] that minimizes the NLL of `labels`."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    if len(logits) == 0 or len(logits) != len(labels):
        raise ValueError("logits and labels must be non-empty and the same length")
    result = minimize_scalar(
        lambda log_t: nll(logits, labels, np.exp(log_t)),
        bounds=(np.log(0.05), np.log(20)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    return float(np.exp(result.x))


def reliability(confidences, correct, bins: int = BINS) -> list[dict]:
    """Per confidence bin: share of images, mean confidence and accuracy (the ECE bins)."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    which = np.clip(np.ceil(confidences * bins).astype(int) - 1, 0, bins - 1)
    rows = []
    for k in range(bins):
        members = which == k
        rows.append(
            {
                "bin_low": round(k / bins, 6),
                "bin_high": round((k + 1) / bins, 6),
                "count": int(members.sum()),
                "confidence": round(float(confidences[members].mean()), 6) if members.any() else "",
                "accuracy": round(float(correct[members].mean()), 6) if members.any() else "",
            }
        )
    return rows


def risk_coverage(confidences, correct) -> tuple[np.ndarray, np.ndarray]:
    """Coverage k/n and risk (error rate among the k most confident), for k = 1..n."""
    confidences = np.asarray(confidences, dtype=float)
    wrong = 1 - np.asarray(correct, dtype=float)
    if confidences.size == 0 or confidences.shape != wrong.shape:
        raise ValueError("confidences and correct must be non-empty and the same length")
    # Stable sort, so equal confidences keep a fixed order.
    order = np.argsort(-confidences, kind="stable")
    answered = np.arange(1, len(order) + 1)
    return answered / len(order), np.cumsum(wrong[order]) / answered


def aurc(confidences, correct) -> float:
    """Area under the risk–coverage curve: mean risk over all coverages."""
    _, risk = risk_coverage(confidences, correct)
    return float(risk.mean())


def risk_at(coverages: np.ndarray, coverage: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """Risk at given coverage levels (the curve's value at the first k reaching each)."""
    positions = np.searchsorted(coverage, coverages - 1e-12)
    return risk[np.clip(positions, 0, len(risk) - 1)]


def threshold_for_risk(confidences, correct, target: float = TARGET_RISK) -> float:
    """The lowest confidence threshold whose answered images keep risk ≤ target.

    Answering every image at or above the threshold. If even the most
    confident image is wrong, the threshold is above 1: answer nothing.
    """
    confidences = np.asarray(confidences, dtype=float)
    order = np.argsort(-confidences, kind="stable")
    sorted_conf = confidences[order]
    wrong = 1 - np.asarray(correct, dtype=float)[order]
    risk = np.cumsum(wrong) / np.arange(1, len(order) + 1)
    # A threshold must answer all images that tie at it, so only the last
    # position of each run of equal confidences is a valid cut.
    last_of_tie = np.append(sorted_conf[1:] != sorted_conf[:-1], True)
    valid = np.flatnonzero(last_of_tie & (risk <= target))
    if valid.size == 0:
        return float(np.nextafter(1.0, 2.0))
    return float(sorted_conf[valid[-1]])


def selective(confidences, correct, threshold: float) -> tuple[float, float | str]:
    """(coverage, risk) when answering only images with confidence ≥ threshold."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    answered = confidences >= threshold
    coverage = float(answered.mean())
    risk = float(1 - correct[answered].mean()) if answered.any() else ""
    return coverage, risk


def collect_logits(network, dataset, data_config, device) -> tuple[np.ndarray, np.ndarray]:
    logits, labels = [], []
    with torch.no_grad():
        for images, batch_labels in make_loader(dataset, data_config, shuffle=False):
            logits.append(network(images.to(device)).cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(logits).astype(np.float64), np.concatenate(labels)


def calibrate_run(
    run_dir: Path,
    names=None,
    severities=DEFAULT_SEVERITIES,
    seed: int = 0,
    workers: int | None = None,
    target_risk: float = TARGET_RISK,
) -> list[dict]:
    """Fit T on clean validation images, then score clean and degraded test images."""
    import copy

    run_dir = Path(run_dir)
    if load_run_config(run_dir).model.name == "hog_svm":
        raise ValueError("calibration needs probabilities; HOG + SVM gives scores")
    names = list(DEGRADATIONS) if names is None else list(names)
    severities = list(severities)
    for name in names:
        if name not in DEGRADATIONS:
            raise ValueError(f"unknown degradation {name!r}; known: {', '.join(DEGRADATIONS)}")
    for severity in severities:
        if not 1 <= severity <= SEVERITIES:
            raise ValueError(f"severities go from 1 to {SEVERITIES}, got {severity}")

    device = pick_device()
    network, config = load_trained_model(run_dir, device)
    data = copy.deepcopy(config.data)
    if workers is not None:
        data.num_workers = workers
    transform = eval_transform(data)

    _, val_set, _ = load_splits(data)
    val_logits, val_labels = collect_logits(network, val_set, data, device)
    temperature = fit_temperature(val_logits, val_labels)
    val_probabilities = softmax(val_logits, temperature)
    val_correct = val_probabilities.argmax(1) == val_labels
    threshold = threshold_for_risk(val_probabilities.max(1), val_correct, target_risk)
    val_scores = {
        "temperature": round(temperature, 6),
        "target_risk": target_risk,
        "threshold": round(threshold, 6),
        "val_images": len(val_labels),
        "val_nll_before": round(nll(val_logits, val_labels), 6),
        "val_nll_after": round(nll(val_logits, val_labels, temperature), 6),
        "val_ece_before": round(
            expected_calibration_error(softmax(val_logits).max(1), val_correct), 6
        ),
        "val_ece_after": round(
            expected_calibration_error(val_probabilities.max(1), val_correct), 6
        ),
    }
    print(
        f"{run_dir.name}  T = {temperature:.3f}  threshold {threshold:.3f} "
        f"(validation risk ≤ {target_risk:.0%})"
    )

    rows, pooled = [], {}
    test_conditions = [(CLEAN, 0)] + [(n, s) for n in names for s in severities]
    for name, severity in test_conditions:
        if name == CLEAN:
            dataset = SignDataset(data.data_dir, "test", transform=transform)
        else:
            raw = SignDataset(data.data_dir, "test", transform=None)
            dataset = DegradedDataset(raw, name, severity, transform, seed)
        logits, labels = collect_logits(network, dataset, data, device)
        before = softmax(logits)
        after = softmax(logits, temperature)
        correct = after.argmax(1) == labels
        coverage, risk = selective(after.max(1), correct, threshold)
        rows.append(
            {
                "run_name": config.run_name,
                "model": config.model.name,
                "degradation": name,
                "severity": severity,
                "images": len(labels),
                "accuracy": round(float(correct.mean()), 6),
                "nll_before": round(nll(logits, labels), 6),
                "nll_after": round(nll(logits, labels, temperature), 6),
                "ece_before": round(expected_calibration_error(before.max(1), correct), 6),
                "ece_after": round(expected_calibration_error(after.max(1), correct), 6),
                "confidence_before": round(float(before.max(1).mean()), 6),
                "confidence_after": round(float(after.max(1).mean()), 6),
                "aurc": round(aurc(after.max(1), correct), 6),
                "coverage_at_threshold": round(coverage, 6),
                "risk_at_threshold": round(risk, 6) if risk != "" else "",
            }
        )
        group = CLEAN if name == CLEAN else f"severity {severity}"
        parts = pooled.setdefault(group, ([], [], []))
        parts[0].append(before.max(1))
        parts[1].append(after.max(1))
        parts[2].append(correct)
        print(
            f"{run_dir.name}  {name:>14} {severity}  accuracy {correct.mean():.3f}  "
            f"ECE {rows[-1]['ece_before']:.3f} -> {rows[-1]['ece_after']:.3f}  "
            f"coverage {coverage:.2f}"
        )

    reliability_rows, curve_rows = [], []
    for group, (before, after, correct) in pooled.items():
        before, after, correct = map(np.concatenate, (before, after, correct))
        for scaled, confidences in (("before", before), ("after", after)):
            for row in reliability(confidences, correct):
                reliability_rows.append({"group": group, "scaling": scaled, **row})
        coverage, risk = risk_coverage(after, correct)
        for level, value in zip(COVERAGES, risk_at(COVERAGES, coverage, risk), strict=True):
            curve_rows.append(
                {"group": group, "coverage": round(float(level), 4), "risk": round(float(value), 6)}
            )

    write_csv(run_dir / CALIBRATION_FILE, rows)
    write_csv(run_dir / RELIABILITY_FILE, reliability_rows)
    write_csv(run_dir / RISK_COVERAGE_FILE, curve_rows)
    (run_dir / TEMPERATURE_FILE).write_text(json.dumps(val_scores, indent=2) + "\n")
    return rows


def _read_csv(path: Path, command: str) -> list[dict]:
    import csv

    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: signs {command} {path.parent}")
    with path.open() as handle:
        return list(csv.DictReader(handle))


METRICS = (
    "accuracy",
    "nll_before",
    "nll_after",
    "ece_before",
    "ece_after",
    "confidence_before",
    "confidence_after",
    "aurc",
    "coverage_at_threshold",
    "risk_at_threshold",
)


def _mean(values) -> float | str:
    values = [float(v) for v in values if v != ""]
    return round(float(np.mean(values)), 6) if values else ""


def summarize(models: dict[str, list[Path]]) -> dict:
    """Mean over seeds per model label: conditions, reliability bins, curves, temperatures.

    Returns {"conditions": [...], "reliability": [...], "curves": [...],
    "runs": [...]}, each a list of rows with a "model" column.
    """
    out = {"conditions": [], "reliability": [], "curves": [], "runs": []}
    for label, run_dirs in models.items():
        if not run_dirs:
            raise ValueError(f"no runs given for {label}")
        tables = [_read_csv(Path(r) / CALIBRATION_FILE, "calibrate") for r in run_dirs]
        keys = [[(row["degradation"], row["severity"]) for row in t] for t in tables]
        if any(k != keys[0] for k in keys):
            raise ValueError(f"the runs of {label} did not score the same conditions")
        for position, (name, severity) in enumerate(keys[0]):
            rows = [t[position] for t in tables]
            row = {"model": label, "degradation": name, "severity": int(severity)}
            row.update({m: _mean(r[m] for r in rows) for m in METRICS})
            row["seeds"] = len(rows)
            out["conditions"].append(row)

        for run_dir in run_dirs:
            path = Path(run_dir) / TEMPERATURE_FILE
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found. Run: signs calibrate {run_dir}")
            scores = json.loads(path.read_text())
            out["runs"].append({"model": label, "run": Path(run_dir).name, **scores})

        # Reliability: add the seeds' bins up, weighting by image count.
        bins = {}
        for run_dir in run_dirs:
            for row in _read_csv(Path(run_dir) / RELIABILITY_FILE, "calibrate"):
                key = (row["group"], row["scaling"], row["bin_low"], row["bin_high"])
                total = bins.setdefault(key, [0, 0.0, 0.0])
                count = int(row["count"])
                if count:
                    total[0] += count
                    total[1] += count * float(row["confidence"])
                    total[2] += count * float(row["accuracy"])
        for (group, scaling, low, high), (count, confidence, accuracy) in bins.items():
            out["reliability"].append(
                {
                    "model": label,
                    "group": group,
                    "scaling": scaling,
                    "bin_low": float(low),
                    "bin_high": float(high),
                    "count": count,
                    "confidence": round(confidence / count, 6) if count else "",
                    "accuracy": round(accuracy / count, 6) if count else "",
                }
            )

        curves = {}
        for run_dir in run_dirs:
            for row in _read_csv(Path(run_dir) / RISK_COVERAGE_FILE, "calibrate"):
                curves.setdefault((row["group"], row["coverage"]), []).append(float(row["risk"]))
        for (group, coverage), risks in curves.items():
            out["curves"].append(
                {
                    "model": label,
                    "group": group,
                    "coverage": float(coverage),
                    "risk": round(float(np.mean(risks)), 6),
                }
            )
    return out


def calibration_table(summary: dict) -> str:
    """Markdown: per model, T, ECE and selective prediction, clean and degraded."""
    lines = [
        "| Model | T | ECE clean (before → after) | ECE degraded (before → after) "
        "| AURC clean | AURC degraded | Clean: answered / error at threshold "
        "| Degraded: answered / error at threshold |",
        "|---|---|---|---|---|---|---|---|",
    ]
    models = list(dict.fromkeys(row["model"] for row in summary["conditions"]))
    for model in models:
        rows = [r for r in summary["conditions"] if r["model"] == model]
        clean = next(r for r in rows if r["degradation"] == CLEAN)
        damaged = [r for r in rows if r["degradation"] != CLEAN]
        temperatures = [r["temperature"] for r in summary["runs"] if r["model"] == model]

        def mean(metric, rows=damaged):
            return _mean(r[metric] for r in rows)

        def pct(value):
            return "–" if value == "" else f"{100 * value:.1f}%"

        lines.append(
            f"| {model} | {np.mean(temperatures):.2f} "
            f"| {clean['ece_before']:.3f} → {clean['ece_after']:.3f} "
            f"| {mean('ece_before'):.3f} → {mean('ece_after'):.3f} "
            f"| {clean['aurc']:.3f} | {mean('aurc'):.3f} "
            f"| {pct(clean['coverage_at_threshold'])} / {pct(clean['risk_at_threshold'])} "
            f"| {pct(mean('coverage_at_threshold'))} / {pct(mean('risk_at_threshold'))} |"
        )
    return "\n".join(lines) + "\n"
