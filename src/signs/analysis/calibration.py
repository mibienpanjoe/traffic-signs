"""Calibration and selective prediction: when can a network's answer be trusted?

Temperature scaling (Guo et al., 2017) divides the logits by one number
T before the softmax. T > 1 lowers every confidence, T < 1 raises it,
and the predicted class never changes, so accuracy stays the same. T is
fitted on validation images by minimizing the negative log likelihood.
By default those images are clean, as a deployed model would have them,
and the question is whether that T still holds once the images are
damaged. `--fit-on` also fits it on damaged validation images, on both,
or on both without the family being tested (FITS).

Selective prediction lets the model answer only when its confidence
reaches a threshold. Sorting the test images from most to least
confident, the risk–coverage curve gives the error rate among the
answered images (risk) for each share of images answered (coverage).
Its area (AURC) is small when the wrong answers are the least confident
ones. A threshold is picked on the same validation images so that their
risk stays under a target, then applied as is to clean and damaged test
images: does the risk stay under the target, and how many images does
the model still answer?

`calibrate_run` writes into runs/<run>/:
calibration.csv    per condition: accuracy, NLL and ECE before and after
                   scaling, AURC, and coverage and risk at the threshold
reliability.csv    confidence bins, clean and degraded, before and after
risk_coverage.csv  risk at 100 coverage levels, clean and per severity
temperature.json   T, the threshold, and the validation scores
Fits other than clean add their name: calibration_damaged.csv, and so on.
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


FITS = (CLEAN, "damaged", "mixed", "held_out")
FIT_TITLES = {
    CLEAN: "clean validation",
    "damaged": "damaged validation",
    "mixed": "clean + damaged validation",
    "held_out": "clean + damaged validation, tested family left out",
}


def fit_files(fit: str = CLEAN) -> dict[str, str]:
    """The run files one fit writes. The clean fit keeps the original names."""
    if fit not in FITS:
        raise ValueError(f"fit must be one of {', '.join(FITS)}, got {fit!r}")
    suffix = "" if fit == CLEAN else f"_{fit}"
    return {
        "calibration": f"calibration{suffix}.csv",
        "reliability": f"reliability{suffix}.csv",
        "risk_coverage": f"risk_coverage{suffix}.csv",
        "temperature": f"temperature{suffix}.json",
    }


class DamagedValidation:
    """Validation images, each under one degradation drawn for it.

    Every image gets its own (degradation, severity 1-5), drawn from a
    generator seeded with (seed, row index), so the set repeats. Its
    noise and blur use a different seed stream from the test benchmark.
    `families[i]` is the degradation image i received.
    """

    def __init__(self, base, names, transform, seed: int = 0):
        if base.transform is not None:
            raise ValueError("the base dataset must return untransformed images")
        self.base = base
        self.labels = [base.labels[i] for i in base.indices]
        self.transform = transform
        self.seed = seed
        self.draws = []
        for index in base.indices:
            rng = np.random.default_rng((seed, 1, index))
            name = names[rng.integers(len(names))]
            self.draws.append((name, int(rng.integers(1, SEVERITIES + 1))))
        self.families = np.array([name for name, _ in self.draws])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, position):
        from signs.data.degradations import degrade

        image, label = self.base[position]
        name, severity = self.draws[position]
        image = degrade(image, name, severity, seed=(self.seed, 1, self.base.indices[position]))
        return self.transform(image), label


def _fit(logits, labels, target_risk) -> dict:
    """Temperature, threshold and validation scores from one set of logits."""
    temperature = fit_temperature(logits, labels)
    probabilities = softmax(logits, temperature)
    correct = probabilities.argmax(1) == labels
    threshold = threshold_for_risk(probabilities.max(1), correct, target_risk)
    return {
        # Exact values score the test images; the rounded ones are written out.
        "exact": (temperature, threshold),
        "temperature": round(temperature, 6),
        "target_risk": target_risk,
        "threshold": round(threshold, 6),
        "val_images": len(labels),
        "val_nll_before": round(nll(logits, labels), 6),
        "val_nll_after": round(nll(logits, labels, temperature), 6),
        "val_ece_before": round(expected_calibration_error(softmax(logits).max(1), correct), 6),
        "val_ece_after": round(expected_calibration_error(probabilities.max(1), correct), 6),
    }


def calibrate_run(
    run_dir: Path,
    names=None,
    severities=DEFAULT_SEVERITIES,
    seed: int = 0,
    workers: int | None = None,
    target_risk: float = TARGET_RISK,
    fits=(CLEAN,),
) -> dict[str, list[dict]]:
    """Fit T and a threshold on validation images, then score clean and degraded test images.

    Each fit picks the validation images T and the threshold come from:
    clean ones (as a deployed model would), damaged ones (each under one
    random degradation of `names`, severity 1 to 5), both, or both minus
    the family being tested (held_out: how the fit carries over to damage
    it never saw; the clean test row uses all of them). The test images
    are scored once and every fit is applied to the same logits.
    Returns {fit: rows}.
    """
    import copy

    run_dir = Path(run_dir)
    if load_run_config(run_dir).model.name == "hog_svm":
        raise ValueError("calibration needs probabilities; HOG + SVM gives scores")
    names = list(DEGRADATIONS) if names is None else list(names)
    severities = list(severities)
    fits = list(dict.fromkeys(fits))
    for fit in fits:
        fit_files(fit)
    for name in names:
        if name not in DEGRADATIONS:
            raise ValueError(f"unknown degradation {name!r}; known: {', '.join(DEGRADATIONS)}")
    for severity in severities:
        if not 1 <= severity <= SEVERITIES:
            raise ValueError(f"severities go from 1 to {SEVERITIES}, got {severity}")
    if "held_out" in fits and len(names) < 2:
        raise ValueError("held_out needs at least two degradations, one to leave out")

    device = pick_device()
    network, config = load_trained_model(run_dir, device)
    data = copy.deepcopy(config.data)
    if workers is not None:
        data.num_workers = workers
    transform = eval_transform(data)

    _, val_set, _ = load_splits(data)
    clean_logits, clean_labels = collect_logits(network, val_set, data, device)
    if fits != [CLEAN]:
        raw_val = SignDataset(data.data_dir, "train", None, val_set.indices)
        damaged_val = DamagedValidation(raw_val, names, transform, seed)
        damaged_logits, damaged_labels = collect_logits(network, damaged_val, data, device)

    def mixed(keep=None):
        keep = slice(None) if keep is None else keep
        return (
            np.concatenate([clean_logits, damaged_logits[keep]]),
            np.concatenate([clean_labels, damaged_labels[keep]]),
        )

    # Per fit: the parameters for each test degradation ("clean" for the clean row).
    parameters = {}
    for fit in fits:
        if fit == CLEAN:
            whole = _fit(clean_logits, clean_labels, target_risk)
        elif fit == "damaged":
            whole = _fit(damaged_logits, damaged_labels, target_risk)
        else:
            whole = _fit(*mixed(), target_risk)
        per_test = {CLEAN: whole, **{name: whole for name in names}}
        if fit == "held_out":
            for name in names:
                per_test[name] = _fit(*mixed(damaged_val.families != name), target_risk)
        parameters[fit] = per_test
        print(
            f"{run_dir.name}  fit on {FIT_TITLES[fit]}: T = {whole['temperature']:.3f}  "
            f"threshold {whole['threshold']:.3f} (validation risk ≤ {target_risk:.0%})"
        )

    tests = []
    for name, severity in [(CLEAN, 0)] + [(n, s) for n in names for s in severities]:
        if name == CLEAN:
            dataset = SignDataset(data.data_dir, "test", transform=transform)
        else:
            raw = SignDataset(data.data_dir, "test", transform=None)
            dataset = DegradedDataset(raw, name, severity, transform, seed)
        tests.append((name, severity, *collect_logits(network, dataset, data, device)))

    results = {}
    for fit in fits:
        rows, pooled = [], {}
        for name, severity, logits, labels in tests:
            chosen = parameters[fit][name]
            temperature, threshold = chosen["exact"]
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
                    "temperature": chosen["temperature"],
                    "threshold": chosen["threshold"],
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
                f"{run_dir.name}  {fit:>8}  {name:>14} {severity}  accuracy {correct.mean():.3f}  "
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
                    {
                        "group": group,
                        "coverage": round(float(level), 4),
                        "risk": round(float(value), 6),
                    }
                )

        files = fit_files(fit)
        scores = {"fit": fit, **parameters[fit][CLEAN]}
        del scores["exact"]
        if fit == "held_out":
            scores["held_out"] = {
                name: {k: parameters[fit][name][k] for k in ("temperature", "threshold")}
                for name in names
            }
        write_csv(run_dir / files["calibration"], rows)
        write_csv(run_dir / files["reliability"], reliability_rows)
        write_csv(run_dir / files["risk_coverage"], curve_rows)
        (run_dir / files["temperature"]).write_text(json.dumps(scores, indent=2) + "\n")
        results[fit] = rows
    return results


def _read_csv(path: Path, command: str) -> list[dict]:
    import csv

    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: signs {command} {path.parent}")
    with path.open() as handle:
        return list(csv.DictReader(handle))


METRICS = (
    "temperature",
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


def summarize(models: dict[str, list[Path]], fit: str = CLEAN) -> dict:
    """Mean over seeds per model label: conditions, reliability bins, curves, temperatures.

    Returns {"conditions": [...], "reliability": [...], "curves": [...],
    "runs": [...]}, each a list of rows with a "model" column.
    """
    files = fit_files(fit)
    command = "calibrate" if fit == CLEAN else f"calibrate --fit-on {fit}"
    out = {"conditions": [], "reliability": [], "curves": [], "runs": []}
    for label, run_dirs in models.items():
        if not run_dirs:
            raise ValueError(f"no runs given for {label}")
        tables = [_read_csv(Path(r) / files["calibration"], command) for r in run_dirs]
        keys = [[(row["degradation"], row["severity"]) for row in t] for t in tables]
        if any(k != keys[0] for k in keys):
            raise ValueError(f"the runs of {label} did not score the same conditions")
        for position, (name, severity) in enumerate(keys[0]):
            rows = [t[position] for t in tables]
            row = {"model": label, "degradation": name, "severity": int(severity)}
            # Files written before the temperature column was added lack it.
            row.update({m: _mean(r.get(m, "") for r in rows) for m in METRICS})
            row["seeds"] = len(rows)
            out["conditions"].append(row)

        for run_dir in run_dirs:
            path = Path(run_dir) / files["temperature"]
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found. Run: signs {command} {run_dir}")
            scores = json.loads(path.read_text())
            # Older files lack "fit"; drop it so every run row has the same columns.
            scores.pop("held_out", None)
            scores.pop("fit", None)
            out["runs"].append({"model": label, "run": Path(run_dir).name, **scores})

        # Reliability: add the seeds' bins up, weighting by image count.
        bins = {}
        for run_dir in run_dirs:
            for row in _read_csv(Path(run_dir) / files["reliability"], command):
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
            for row in _read_csv(Path(run_dir) / files["risk_coverage"], command):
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


def fit_comparison(summaries: dict[str, dict]) -> list[dict]:
    """One row per model × fit: T, ECE after scaling and selective prediction.

    `summaries` maps a fit to its `summarize` result. Degraded columns
    are means over the degraded test conditions; "worst" ones are at the
    highest severity scored.
    """
    rows = []
    models = list(dict.fromkeys(r["model"] for s in summaries.values() for r in s["conditions"]))
    for model in models:
        for fit, summary in summaries.items():
            conditions = [r for r in summary["conditions"] if r["model"] == model]
            if not conditions:
                continue
            clean = next(r for r in conditions if r["degradation"] == CLEAN)
            damaged = [r for r in conditions if r["degradation"] != CLEAN]
            worst = max(r["severity"] for r in damaged)
            hardest = [r for r in damaged if r["severity"] == worst]
            # The T the degraded rows were scored with (one per family for held_out).
            rows.append(
                {
                    "model": model,
                    "fit": fit,
                    "temperature": _mean(r["temperature"] for r in damaged)
                    or _mean(r["temperature"] for r in summary["runs"] if r["model"] == model),
                    "ece_clean": clean["ece_after"],
                    "ece_degraded": _mean(r["ece_after"] for r in damaged),
                    "coverage_clean": clean["coverage_at_threshold"],
                    "risk_clean": clean["risk_at_threshold"],
                    "coverage_degraded": _mean(r["coverage_at_threshold"] for r in damaged),
                    "risk_degraded": _mean(r["risk_at_threshold"] for r in damaged),
                    "target_risk": _mean(
                        r["target_risk"] for r in summary["runs"] if r["model"] == model
                    ),
                    "worst_severity": worst,
                    "coverage_worst": _mean(r["coverage_at_threshold"] for r in hardest),
                    "risk_worst": _mean(r["risk_at_threshold"] for r in hardest),
                }
            )
    return rows


def fit_table(rows: list[dict]) -> str:
    """Markdown of `fit_comparison`: answered / error in percent."""

    def pct(value):
        return "–" if value == "" else f"{100 * value:.1f}%"

    worst = rows[0]["worst_severity"] if rows else ""
    lines = [
        "| Model | Fitted on | T | ECE clean | ECE degraded | Clean: answered / error "
        f"| Degraded: answered / error | Severity {worst}: answered / error |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {FIT_TITLES[r['fit']]} | {r['temperature']:.2f} "
            f"| {r['ece_clean']:.3f} | {r['ece_degraded']:.3f} "
            f"| {pct(r['coverage_clean'])} / {pct(r['risk_clean'])} "
            f"| {pct(r['coverage_degraded'])} / {pct(r['risk_degraded'])} "
            f"| {pct(r['coverage_worst'])} / {pct(r['risk_worst'])} |"
        )
    return "\n".join(lines) + "\n"
