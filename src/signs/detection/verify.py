"""Second and third stages: is a proposal a sign, and which one?

The proposer is tuned to miss little, so most of its boxes are red cars,
brake lights, blue shop fronts or sky. A HOG + linear SVM verifier,
trained on GTSDB training photos only, scores each box as sign against
background: HOG sees the edges of the pictogram and the clean ring or
triangle outline, which a red car has not. Boxes that survive are cut
out with the GTSRB margin and named by a classifier from Phase 3.

Positives for the verifier are the true sign boxes, slightly shifted,
plus the proposals that overlap a sign (IoU >= 0.5): the verifier then
sees signs framed the way the proposer frames them. Negatives are the
proposals that overlap no sign (IoU < 0.3). The SVM strength C is chosen
by average precision on the validation photos.
"""

from __future__ import annotations

import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from sklearn.svm import LinearSVC

from signs.config import HogConfig
from signs.detection import gtsdb
from signs.detection.boxes import iou_matrix, non_max_suppression
from signs.detection.proposals import Proposal, ProposalConfig, propose
from signs.models.hog_svm import HogTransform

POSITIVE_IOU = 0.5
NEGATIVE_IOU = 0.3
# GTSRB crops keep a border of 10% of the sign, at least 5 pixels, on each side.
CROP_MARGIN = 0.1
CROP_MIN_PAD = 5
VERIFIER_SIZE = 32
VERIFIER_HOG = HogConfig(orientations=9, pixels_per_cell=4, cells_per_block=2)
SVM_C = (0.01, 0.1, 1.0, 10.0)
NMS_IOU = 0.3


def crop(image: np.ndarray, box, margin: float = CROP_MARGIN, min_pad: int = CROP_MIN_PAD):
    """The box with a GTSRB-style border, clipped to the photo, as a PIL image."""
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    pad_x = max(min_pad, round(margin * (x2 - x1 + 1)))
    pad_y = max(min_pad, round(margin * (y2 - y1 + 1)))
    height, width = image.shape[:2]
    return Image.fromarray(
        image[
            max(0, y1 - pad_y) : min(height, y2 + pad_y + 1),
            max(0, x1 - pad_x) : min(width, x2 + pad_x + 1),
        ]
    )


def load_image(data_dir: Path, name: str) -> np.ndarray:
    return np.asarray(Image.open(Path(data_dir) / "images" / name).convert("RGB"))


# ---------------------------------------------------------------- proposals cache


def _propose_one(args):
    data_dir, name, config = args
    return name, propose(load_image(data_dir, name), config)


def proposals_for(
    data_dir, names, config: ProposalConfig, cache: Path | None = None, workers: int = 1
) -> dict[str, list[Proposal]]:
    """Proposals of every named photo, read from `cache` when it was saved with this config."""
    key = json.dumps(asdict(config), sort_keys=True, default=str)
    if cache is not None and Path(cache).is_file():
        saved = json.loads(Path(cache).read_text())
        if saved["config"] == key and set(names) <= set(saved["proposals"]):
            return {n: [Proposal(**p) for p in saved["proposals"][n]] for n in names}
    jobs = [(str(data_dir), n, config) for n in names]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            found = dict(pool.map(_propose_one, jobs, chunksize=4))
    else:
        found = dict(map(_propose_one, jobs))
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(
            json.dumps(
                {
                    "config": key,
                    "proposals": {n: [asdict(p) for p in ps] for n, ps in found.items()},
                }
            )
        )
    return found


# ---------------------------------------------------------------- verifier


@dataclass
class Verifier:
    """HOG + linear SVM, sign (1) against background (0)."""

    svm: LinearSVC
    size: int = VERIFIER_SIZE

    def features(self, crops: list[Image.Image]) -> np.ndarray:
        transform = HogTransform(self.size, VERIFIER_HOG)
        return np.stack([transform(c) for c in crops]).astype(np.float32)

    def score(self, crops: list[Image.Image]) -> np.ndarray:
        if not crops:
            return np.zeros(0)
        return self.svm.decision_function(self.features(crops))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as handle:
            pickle.dump(self, handle)

    @staticmethod
    def load(path: Path) -> Verifier:
        # Only load files this project wrote: pickle runs code from the file.
        with Path(path).open("rb") as handle:
            return pickle.load(handle)


def _jitter(box, rng, shift: float = 0.08):
    x1, y1, x2, y2 = box
    w, h = x2 - x1 + 1, y2 - y1 + 1
    dx, dy = rng.uniform(-shift, shift, 2) * (w, h)
    grow = rng.uniform(1 - shift, 1 + shift)
    cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
    return (
        round(cx - grow * w / 2),
        round(cy - grow * h / 2),
        round(cx + grow * w / 2),
        round(cy + grow * h / 2),
    )


def labelled_crops(data_dir, names, boxes, proposals, jitters: int = 0, seed: int = 0):
    """Crops and 0/1 labels: proposals by overlap, plus jittered true boxes if `jitters`."""
    rng = np.random.default_rng(seed)
    crops, labels = [], []
    for name in names:
        image = load_image(data_dir, name)
        truths = [(b.x1, b.y1, b.x2, b.y2) for b in boxes[name]]
        found = [p.box for p in proposals[name]]
        overlaps = iou_matrix(found, truths)
        best = overlaps.max(axis=1) if overlaps.shape[1] else np.zeros(len(found))
        for box, iou in zip(found, best, strict=True):
            if iou >= POSITIVE_IOU or iou < NEGATIVE_IOU:
                crops.append(crop(image, box))
                labels.append(int(iou >= POSITIVE_IOU))
        for truth in truths:
            for _ in range(jitters):
                crops.append(crop(image, _jitter(truth, rng)))
                labels.append(1)
            if jitters:
                crops.append(crop(image, truth))
                labels.append(1)
    return crops, np.array(labels)


def fit_verifier(train_crops, train_labels, val_crops, val_labels, seed: int = 0):
    """Fit one SVM per C, keep the one with the best validation average precision."""
    probe = Verifier(LinearSVC())
    x_train, x_val = probe.features(train_crops), probe.features(val_crops)
    rows, best = [], None
    for c in SVM_C:
        svm = LinearSVC(
            C=c, class_weight="balanced", dual=False, max_iter=5000, random_state=seed
        ).fit(x_train, train_labels)
        ap = float(average_precision_score(val_labels, svm.decision_function(x_val)))
        rows.append({"C": c, "val_average_precision": round(ap, 4)})
        if best is None or ap > best[0]:
            best = (ap, svm)
    return Verifier(best[1]), rows


# ---------------------------------------------------------------- classifier


class Classifier:
    """A Phase 3 network run on sign crops, with its fitted temperature when present."""

    def __init__(self, run_dir: Path):
        from signs.data.transforms import eval_transform
        from signs.runs import load_trained_model

        self.run_dir = Path(run_dir)
        self.device = torch.device("cpu")
        self.network, config = load_trained_model(self.run_dir, self.device)
        self.transform = eval_transform(config.data)
        path = self.run_dir / "temperature.json"
        self.temperature = json.loads(path.read_text())["temperature"] if path.is_file() else 1.0

    @torch.no_grad()
    def __call__(self, crops: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        """(class id, probability) of each crop."""
        if not crops:
            return np.zeros(0, dtype=int), np.zeros(0)
        batch = torch.stack([self.transform(c) for c in crops]).to(self.device)
        probabilities = torch.softmax(self.network(batch) / self.temperature, dim=1)
        top = probabilities.max(dim=1)
        return top.indices.numpy(), top.values.numpy()


# ---------------------------------------------------------------- detector


@dataclass(frozen=True)
class Detection:
    image: str
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    class_id: int
    probability: float
    colour: str
    shape: str

    @property
    def category(self) -> str:
        return gtsdb.CATEGORY_OF[self.class_id]


def detect(
    image: np.ndarray,
    name: str,
    proposals: list[Proposal],
    verifier: Verifier,
    classifier: Classifier,
    min_score: float = -np.inf,
) -> list[Detection]:
    """Score the proposals, drop overlaps, name the rest. Scores are SVM distances."""
    crops = [crop(image, p.box) for p in proposals]
    scores = verifier.score(crops)
    kept = [
        i
        for i in non_max_suppression([p.box for p in proposals], scores, NMS_IOU)
        if scores[i] >= min_score
    ]
    classes, probabilities = classifier([crops[i] for i in kept])
    return [
        Detection(
            name,
            *proposals[i].box,
            round(float(scores[i]), 4),
            int(c),
            round(float(p), 4),
            proposals[i].colour,
            proposals[i].shape,
        )
        for i, c, p in zip(kept, classes, probabilities, strict=True)
    ]
