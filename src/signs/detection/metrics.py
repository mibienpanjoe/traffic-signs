"""Detection scores: IoU matching, precision-recall and average precision.

A detection is right when it overlaps a not-yet-matched true sign of the
same kind with IoU >= 0.5, taking detections from the highest score
down (PASCAL VOC). Each true sign can be matched once; a second
detection on it is a false positive.

Average precision (AP) is the area under the precision-recall curve,
with precision made monotone from the right (the all-point VOC rule).
It is computed per GTSDB category, where a detection belongs to the
category of the class the classifier gave it, and once for "any sign",
where the class is ignored and only the box counts.
"""

from __future__ import annotations

import numpy as np

from signs.detection import gtsdb
from signs.detection.boxes import match

IOU = 0.5


def pr_curve(detections, truths_by_image: dict[str, list], iou: float = IOU):
    """Precision and recall after each detection, best score first.

    `detections` need .image, .score and x1..y2; `truths_by_image` maps
    every scored photo to its true boxes (photos without any must be
    present too, with []). Returns (precision, recall, scores, n_truths).
    """
    n_truths = sum(len(t) for t in truths_by_image.values())
    detections = [d for d in detections if d.image in truths_by_image]
    if not detections:
        return np.zeros(0), np.zeros(0), np.zeros(0), n_truths
    hits = {}
    for name, truths in truths_by_image.items():
        mine = [d for d in detections if d.image == name]
        if not mine:
            continue
        matched = match(mine, truths, scores=[d.score for d in mine], threshold=iou)
        for d, j in zip(mine, matched, strict=True):
            hits[id(d)] = j >= 0
    order = sorted(detections, key=lambda d: -d.score)
    tp = np.cumsum([hits[id(d)] for d in order])
    fp = np.cumsum([not hits[id(d)] for d in order])
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(n_truths, 1)
    return precision, recall, np.array([d.score for d in order]), n_truths


def average_precision(precision: np.ndarray, recall: np.ndarray) -> float:
    """All-point interpolated AP: area under the right-to-left maximum of precision."""
    if not len(precision):
        return 0.0
    p = np.concatenate([[0.0], precision, [0.0]])
    r = np.concatenate([[0.0], recall, [recall[-1]]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    steps = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[steps + 1] - r[steps]) * p[steps + 1]))


def _truths(boxes, names, category=None):
    return {n: [b for b in boxes[n] if category is None or b.category == category] for n in names}


def category_scores(detections, boxes, names, iou: float = IOU) -> dict:
    """AP, best F1 and recall at the end of the list, per category and for any sign."""
    results = {}
    for category in (None, *gtsdb.CATEGORIES):
        truths = _truths(boxes, names, category)
        mine = [d for d in detections if category is None or d.category == category]
        precision, recall, scores, n = pr_curve(mine, truths, iou)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
        best = int(np.argmax(f1)) if len(f1) else None
        results[category or "any sign"] = {
            "signs": n,
            "detections": len(mine),
            "average_precision": round(average_precision(precision, recall), 4),
            "max_recall": round(float(recall[-1]), 4) if len(recall) else 0.0,
            "best_f1": round(float(f1[best]), 4) if best is not None else 0.0,
            "best_f1_score_cut": round(float(scores[best]), 4) if best is not None else None,
        }
    return results


def curves(detections, boxes, names, iou: float = IOU) -> dict:
    """Precision-recall arrays per category, for plotting."""
    out = {}
    for category in (None, *gtsdb.CATEGORIES):
        mine = [d for d in detections if category is None or d.category == category]
        precision, recall, _, _ = pr_curve(mine, _truths(boxes, names, category), iou)
        out[category or "any sign"] = (precision, recall)
    return out
