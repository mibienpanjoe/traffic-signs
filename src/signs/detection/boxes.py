"""Box overlap and matching, shared by proposals, verification and scoring.

Boxes are (x1, y1, x2, y2) with inclusive pixel bounds, as in GTSDB, so
a box from column 10 to column 19 is 10 pixels wide.
"""

from __future__ import annotations

import numpy as np


def as_array(boxes) -> np.ndarray:
    """Any list of boxes (tuples or objects with x1..y2) -> float array N x 4."""
    rows = [(b.x1, b.y1, b.x2, b.y2) if hasattr(b, "x1") else tuple(b[:4]) for b in boxes]
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


def area(boxes: np.ndarray) -> np.ndarray:
    return (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)


def iou_matrix(a, b) -> np.ndarray:
    """Intersection over union of every box of a with every box of b, shape len(a) x len(b)."""
    a, b = as_array(a), as_array(b)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1 + 1, 0, None) * np.clip(y2 - y1 + 1, 0, None)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def match(detections, truths, scores=None, threshold: float = 0.5) -> list[int]:
    """Greedy one-to-one matching, the PASCAL VOC way.

    Detections are taken from the highest score down. Each looks at the
    truth it overlaps most: if that overlap reaches the threshold and the
    truth is still free, it is matched; otherwise the detection is a
    false positive, even if it also covers a free neighbouring sign.
    Returns, per detection in the given order, the index of its truth or -1.
    """
    overlaps = iou_matrix(detections, truths)
    n = overlaps.shape[0]
    order = np.argsort(-np.asarray(scores, dtype=float)) if scores is not None else range(n)
    taken = np.zeros(overlaps.shape[1], dtype=bool)
    result = [-1] * n
    for i in order:
        if not overlaps.shape[1]:
            break
        j = int(np.argmax(overlaps[i]))
        if overlaps[i, j] >= threshold and not taken[j]:
            taken[j] = True
            result[i] = j
    return result


def non_max_suppression(boxes, scores, threshold: float = 0.3) -> list[int]:
    """Indices of the boxes kept: highest score first, dropping any that overlaps a kept one."""
    boxes = as_array(boxes)
    order = list(np.argsort(-np.asarray(scores, dtype=float)))
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if order:
            overlaps = iou_matrix(boxes[[i]], boxes[order])[0]
            order = [j for j, o in zip(order, overlaps, strict=True) if o <= threshold]
    return keep
