"""Detection results as tables and figures: AP per category, PR curves, stage losses."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from signs.detection import metrics  # noqa: E402
from signs.detection import proposal_eval as pe  # noqa: E402
from signs.detection.boxes import iou_matrix  # noqa: E402
from signs.detection.explore import CATEGORY_COLOURS  # noqa: E402

COLOURS = {"any sign": "#222222", **CATEGORY_COLOURS}


def stage_losses(detections, proposals, boxes, names, score_cut: float) -> list[dict]:
    """How many true signs survive each stage, for one score cut.

    1. proposed: some proposal overlaps the sign (IoU >= 0.5);
    2. kept: a detection at or above the cut overlaps it, after NMS;
    3. named: that detection also carries the sign's class.
    """
    signs = sum(len(boxes[n]) for n in names)
    proposed = kept = named = 0
    for name in names:
        truths = boxes[name]
        if not truths:
            continue
        found = iou_matrix(truths, [p.box for p in proposals[name]])
        if found.shape[1]:
            proposed += int((found.max(axis=1) >= pe.IOU).sum())
        mine = [d for d in detections if d.image == name and d.score >= score_cut]
        overlaps = iou_matrix(truths, [(d.x1, d.y1, d.x2, d.y2) for d in mine])
        for t, truth in enumerate(truths):
            if overlaps.shape[1] and overlaps[t].max() >= pe.IOU:
                kept += 1
                named += mine[int(overlaps[t].argmax())].class_id == truth.class_id
    rows = [
        ("true signs", signs),
        ("proposed", proposed),
        ("kept by the verifier", kept),
        ("named right", int(named)),
    ]
    return [{"stage": s, "signs": n, "share": round(n / max(signs, 1), 4)} for s, n in rows]


def pr_figure(detections, boxes, names, path: Path, title: str) -> None:
    figure, axis = plt.subplots(figsize=(6, 4.5))
    for category, (precision, recall) in metrics.curves(detections, boxes, names).items():
        if len(recall):
            ap = metrics.average_precision(precision, recall)
            axis.plot(
                recall,
                precision,
                color=COLOURS[category],
                linewidth=1.8,
                linestyle="--" if category == "any sign" else "-",
                label=f"{category} (AP {ap:.2f})",
            )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("recall")
    axis.set_ylabel("precision")
    axis.set_title(title)
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def markdown(scores: dict, stages: list[dict], side: str, score_cut: float) -> str:
    lines = [
        f"# Detection on GTSDB {side} photos",
        "",
        "Colour-and-shape proposals, HOG + linear SVM verifier, small CNN classifier. "
        "A detection counts when IoU >= 0.5 with a true sign of its category.",
        "",
        "| | signs | detections | AP | best F1 | recall at end |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in scores.items():
        lines.append(
            f"| {name} | {row['signs']} | {row['detections']} | "
            f"{row['average_precision']:.3f} | {row['best_f1']:.3f} | "
            f"{row['max_recall']:.3f} |"
        )
    lines += [
        "",
        f"## Where signs are lost (verifier cut {score_cut:+.3f}, best F1 on validation)",
        "",
        "| stage | signs | share |",
        "|---|---|---|",
        *[f"| {r['stage']} | {r['signs']} | {r['share']:.1%} |" for r in stages],
        "",
    ]
    return "\n".join(lines)


def write(out: Path, side: str, detections, proposals, boxes, names, score_cut: float) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scores = metrics.category_scores(detections, boxes, names)
    stages = stage_losses(detections, proposals, boxes, names, score_cut)
    (out / f"scores_{side}.json").write_text(
        json.dumps(
            {"split": side, "score_cut": score_cut, "categories": scores, "stages": stages},
            indent=2,
        )
        + "\n"
    )
    (out / f"detection_{side}.md").write_text(markdown(scores, stages, side, score_cut))
    pr_figure(
        detections,
        boxes,
        names,
        out / f"pr_{side}.png",
        f"GTSDB {side}: precision-recall per category",
    )
    return scores


def scenes_figure(data_dir, detections, boxes, names, score_cut: float, path: Path) -> None:
    """Kept detections (coloured, with class) and true signs (white) on a few photos."""
    import matplotlib.patches as patches
    from PIL import Image

    from signs.class_names import CLASS_NAMES

    figure, axes = plt.subplots(2, 2, figsize=(14, 8.6))
    for axis, name in zip(axes.ravel(), names, strict=False):
        axis.imshow(Image.open(Path(data_dir) / "images" / name))
        for b in boxes[name]:
            axis.add_patch(
                patches.Rectangle(
                    (b.x1 - 3, b.y1 - 3),
                    b.width + 6,
                    b.height + 6,
                    fill=False,
                    edgecolor="white",
                    linewidth=2.2,
                )
            )
        for d in detections:
            if d.image != name or d.score < score_cut:
                continue
            colour = COLOURS[d.category]
            axis.add_patch(
                patches.Rectangle(
                    (d.x1, d.y1),
                    d.x2 - d.x1 + 1,
                    d.y2 - d.y1 + 1,
                    fill=False,
                    edgecolor=colour,
                    linewidth=1.6,
                )
            )
            axis.text(
                d.x1,
                d.y2 + 14,
                f"{CLASS_NAMES[d.class_id]} {d.probability:.0%}",
                color="white",
                fontsize=6.5,
                bbox={"facecolor": colour, "edgecolor": "none", "pad": 1},
            )
        axis.set_title(f"{name}: {len(boxes[name])} true sign(s) in white", fontsize=9)
        axis.axis("off")
    figure.suptitle(f"Detections kept at verifier score >= {score_cut:+.2f}")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
