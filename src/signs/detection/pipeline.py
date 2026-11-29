"""The detector end to end: fit the verifier, then detect on a split.

Everything fitted here sees training photos only; validation photos pick
the SVM strength. Proposals are cached under runs/phase7/, keyed by the
proposer config, since they take most of the time.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from signs.detection import gtsdb, verify
from signs.detection import proposal_eval as pe

CACHE_DIR = Path("runs/phase7")
DETECTION_FIELDS = [
    "image",
    "x1",
    "y1",
    "x2",
    "y2",
    "score",
    "class_id",
    "probability",
    "category",
    "colour",
    "shape",
]


def _split(data_dir: Path):
    boxes = gtsdb.parse_ground_truth(Path(data_dir) / "gt.txt")
    return boxes, gtsdb.official_split(boxes)


def _proposals(data_dir, names, side, config, workers):
    return verify.proposals_for(
        data_dir, names, config, CACHE_DIR / f"proposals_{side}.json", workers
    )


def fit(
    data_dir: Path,
    proposal_config: Path,
    out: Path,
    verifier_path: Path,
    jitters: int = 2,
    workers: int = 6,
) -> dict:
    """Fit the sign/background verifier and report it on validation photos."""
    boxes, split = _split(data_dir)
    config = pe.load_config(proposal_config)
    found = {
        side: _proposals(data_dir, split[side], side, config, workers) for side in ("train", "val")
    }
    train_crops, train_labels = verify.labelled_crops(
        data_dir, split["train"], boxes, found["train"], jitters=jitters
    )
    val_crops, val_labels = verify.labelled_crops(data_dir, split["val"], boxes, found["val"])
    print(
        f"verifier training crops: {int(train_labels.sum())} signs, "
        f"{int((train_labels == 0).sum())} background"
    )
    verifier, rows = verify.fit_verifier(train_crops, train_labels, val_crops, val_labels)
    verifier.save(verifier_path)
    for row in rows:
        print(f"  C={row['C']}: validation average precision {row['val_average_precision']}")
    report = {
        "train_signs": int(train_labels.sum()),
        "train_background": int((train_labels == 0).sum()),
        "val_signs": int(val_labels.sum()),
        "val_background": int((val_labels == 0).sum()),
        "svm_c": rows,
        "chosen_c": float(verifier.svm.C),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "verifier.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {verifier_path} and {out / 'verifier.json'}")
    return report


def detect_split(
    data_dir: Path,
    side: str,
    proposal_config: Path,
    verifier_path: Path,
    classifier_run: Path,
    out_csv: Path,
    workers: int = 6,
    degrade=None,
) -> list[verify.Detection]:
    """Detections on every photo of one split, written to out_csv.

    `degrade`, when given, maps (image, name) to a damaged image before
    anything runs; damaged photos are not cached.
    """
    boxes, split = _split(data_dir)
    config = pe.load_config(proposal_config)
    verifier = verify.Verifier.load(verifier_path)
    classifier = verify.Classifier(classifier_run)
    names = split[side]
    found = None if degrade else _proposals(data_dir, names, side, config, workers)
    detections: list[verify.Detection] = []
    for name in names:
        image = verify.load_image(data_dir, name)
        if degrade:
            image = degrade(image, name)
            proposals = verify.propose(image, config)
        else:
            proposals = found[name]
        detections += verify.detect(image, name, proposals, verifier, classifier)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETECTION_FIELDS)
        writer.writeheader()
        for d in detections:
            writer.writerow({**asdict(d), "category": d.category})
    return detections


def read_detections(path: Path) -> list[verify.Detection]:
    rows = []
    with open(path, newline="") as handle:
        for r in csv.DictReader(handle):
            rows.append(
                verify.Detection(
                    r["image"],
                    int(r["x1"]),
                    int(r["y1"]),
                    int(r["x2"]),
                    int(r["y2"]),
                    float(r["score"]),
                    int(r["class_id"]),
                    float(r["probability"]),
                    r["colour"],
                    r["shape"],
                )
            )
    return rows
