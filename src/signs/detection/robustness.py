"""The detector on damaged street photos: which stage breaks first?

Each test photo is damaged as a whole (blur sized to the reference sign,
see `scene_degrade`), then goes through every stage again: proposals,
verifier, classifier. The verifier cut stays the one chosen on clean
validation photos, as a deployed detector would keep it. Two classifiers
name the same kept boxes in one pass: the small CNN trained on clean
crops and the one trained on damaged crops (Phase 5), so the difference
between them is the classifier alone.
"""

from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from signs.data.degradations import DEGRADATIONS
from signs.detection import gtsdb, metrics, verify
from signs.detection import proposal_eval as pe
from signs.detection.boxes import iou_matrix
from signs.detection.scene_degrade import degrade_scene

_STATE: dict = {}


def _init(data_dir, proposal_config, verifier_path, classifier_runs):
    import torch

    torch.set_num_threads(1)
    _STATE.update(
        data_dir=data_dir,
        config=pe.load_config(proposal_config),
        verifier=verify.Verifier.load(verifier_path),
        classifiers={name: verify.Classifier(run) for name, run in classifier_runs.items()},
    )


def _photo(job):
    """Detections of one damaged photo, one list per classifier, plus its proposals."""
    name, degradation, severity, seed = job
    image = verify.load_image(_STATE["data_dir"], name)
    if degradation != "clean":
        image = degrade_scene(image, degradation, severity, (seed, gtsdb.image_index(name)))
    proposals = verify.propose(image, _STATE["config"])
    out = {}
    first = None
    for tag, classifier in _STATE["classifiers"].items():
        if first is None:
            first = verify.detect(image, name, proposals, _STATE["verifier"], classifier)
            out[tag] = first
        else:
            # Same boxes and scores; only the names change.
            crops = [verify.crop(image, (d.x1, d.y1, d.x2, d.y2)) for d in first]
            classes, probabilities = classifier(crops)
            out[tag] = [
                verify.Detection(
                    d.image,
                    d.x1,
                    d.y1,
                    d.x2,
                    d.y2,
                    d.score,
                    int(c),
                    round(float(p), 4),
                    d.colour,
                    d.shape,
                )
                for d, c, p in zip(first, classes, probabilities, strict=True)
            ]
    return name, [p.box for p in proposals], out


def stages(detections, proposal_boxes, boxes, names, cut) -> dict:
    """Share of true signs proposed, kept at the cut, and named right."""
    signs = proposed = kept = named = 0
    for name in names:
        truths = boxes[name]
        signs += len(truths)
        if not truths:
            continue
        found = iou_matrix(truths, proposal_boxes[name])
        if found.shape[1]:
            proposed += int((found.max(axis=1) >= pe.IOU).sum())
        mine = [d for d in detections if d.image == name and d.score >= cut]
        overlaps = iou_matrix(truths, [(d.x1, d.y1, d.x2, d.y2) for d in mine])
        for t, truth in enumerate(truths):
            if overlaps.shape[1] and overlaps[t].max() >= pe.IOU:
                kept += 1
                named += mine[int(np.argmax(overlaps[t]))].class_id == truth.class_id
    return {"proposed": proposed / signs, "kept": kept / signs, "named": named / signs}


def run(
    data_dir: Path,
    proposal_config: Path,
    verifier_path: Path,
    classifier_runs: dict,
    cut: float,
    conditions: list[tuple[str, int]],
    out_csv: Path,
    workers: int = 6,
    seed: int = 0,
) -> list[dict]:
    """Score every (degradation, severity) on the test photos; one CSV row per classifier."""
    boxes = gtsdb.parse_ground_truth(Path(data_dir) / "gt.txt")
    names = gtsdb.official_split(boxes)["test"]
    rows = []
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.is_file():
        with open(out_csv, newline="") as handle:
            rows = list(csv.DictReader(handle))
        done = {(r["degradation"], int(r["severity"])) for r in rows}
    init = (str(data_dir), proposal_config, verifier_path, classifier_runs)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=init) as pool:
        for degradation, severity in conditions:
            if degradation != "clean" and degradation not in DEGRADATIONS:
                raise ValueError(f"unknown degradation {degradation!r}")
            if (degradation, severity) in done:
                continue
            jobs = [(n, degradation, severity, seed) for n in names]
            results = list(pool.map(_photo, jobs, chunksize=2))
            proposal_boxes = {n: b for n, b, _ in results}
            for tag in classifier_runs:
                detections = [d for _, _, out in results for d in out[tag]]
                scores = metrics.category_scores(detections, boxes, names)
                share = stages(detections, proposal_boxes, boxes, names, cut)
                row = {
                    "degradation": degradation,
                    "severity": severity,
                    "classifier": tag,
                    **{
                        f"ap_{k.replace(' ', '_')}": v["average_precision"]
                        for k, v in scores.items()
                    },
                    **{f"{k}_share": round(v, 4) for k, v in share.items()},
                }
                rows.append(row)
                print(
                    f"{degradation:>14} s{severity} {tag:>12}: AP {row['ap_any_sign']:.3f}  "
                    f"proposed {share['proposed']:.1%} kept {share['kept']:.1%} "
                    f"named {share['named']:.1%}",
                    flush=True,
                )
            with open(out_csv, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[-1]))
                writer.writeheader()
                writer.writerows(rows)
    return rows


# ---------------------------------------------------------------- report


def _float(row, key):
    return float(row[key])


def figure(rows: list[dict], path: Path, classifiers: list[str]) -> None:
    """Share of true signs left after each stage against severity, one panel per degradation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lead = classifiers[0]

    def curve(name, tag, key):
        clean = next(r for r in rows if r["degradation"] == "clean" and r["classifier"] == tag)
        pts = sorted(
            (int(r["severity"]), _float(r, key))
            for r in rows
            if r["degradation"] == name and r["classifier"] == tag
        )
        return [0] + [p[0] for p in pts], [_float(clean, key)] + [p[1] for p in pts]

    names = [n for n in DEGRADATIONS if any(r["degradation"] == n for r in rows)]
    figure, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharey=True)
    lines = [
        (lead, "proposed_share", "proposed", ":", "#1f77b4"),
        (lead, "kept_share", "kept by the verifier", "-.", "#7f7f7f"),
        (lead, "named_share", f"named right, {lead}", "-", "#222222"),
    ]
    lines += [
        (tag, "named_share", f"named right, {tag}", "--", "#d62728") for tag in classifiers[1:]
    ]
    for axis, name in zip(axes.ravel(), names, strict=False):
        for tag, key, label, style, colour in lines:
            xs, ys = curve(name, tag, key)
            axis.plot(xs, ys, style, marker="o", markersize=3, color=colour, label=label)
        axis.set_title(DEGRADATIONS[name].title)
        axis.set_xticks(range(0, 6))
        axis.set_ylim(0, 0.8)
        axis.grid(alpha=0.3)
    for axis in axes[:, 0]:
        axis.set_ylabel("share of true signs")
    for axis in axes[1]:
        axis.set_xlabel("severity")
    axes[0, 0].legend(frameon=False, fontsize=7)
    figure.suptitle(
        "GTSDB test photos under damage: signs left after each stage "
        "(blur scaled to a 49 px sign crop)"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def markdown(rows: list[dict], classifiers: list[str]) -> str:
    lead = classifiers[0]
    lines = [
        "# Detection under damage, GTSDB test photos",
        "",
        "Whole photos damaged, blur sized to a 49 px reference crop (the median sign "
        "plus the GTSRB border). Verifier cut fixed at the clean validation best-F1 value. "
        f"Stage shares use the {lead} classifier; the last column names the same kept boxes "
        "with the other one. AP is for any sign (box right, class ignored) and per "
        "category (class decides the category).",
        "",
        "| degradation | severity | proposed | kept | named right | AP any sign | "
        "AP prohibitory | AP danger | AP mandatory | AP other | "
        + " | ".join(f"named right, {c}" for c in classifiers[1:])
        + " |",
        "|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(classifiers[1:]),
    ]
    for r in rows:
        if r["classifier"] != lead:
            continue
        others = [
            next(
                (
                    o
                    for o in rows
                    if o["degradation"] == r["degradation"]
                    and o["severity"] == r["severity"]
                    and o["classifier"] == c
                ),
                None,
            )
            for c in classifiers[1:]
        ]
        lines.append(
            f"| {r['degradation']} | {r['severity']} | {_float(r, 'proposed_share'):.1%} | "
            f"{_float(r, 'kept_share'):.1%} | {_float(r, 'named_share'):.1%} | "
            f"{_float(r, 'ap_any_sign'):.3f} | {_float(r, 'ap_prohibitory'):.3f} | "
            f"{_float(r, 'ap_danger'):.3f} | {_float(r, 'ap_mandatory'):.3f} | "
            f"{_float(r, 'ap_other'):.3f} | "
            + " | ".join(f"{_float(o, 'named_share'):.1%}" if o else "-" for o in others)
            + " |"
        )
    return "\n".join(lines) + "\n"
