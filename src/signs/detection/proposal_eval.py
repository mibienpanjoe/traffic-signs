"""How many signs the proposer finds, how many boxes it costs, and tuning it.

A sign counts as found when one proposal overlaps its box with an IoU of
at least 0.5, the PASCAL VOC rule used later for the detector as a whole.
Whatever the proposer misses, no later stage can recover, so its recall
is the ceiling of the whole detector.
"""

from __future__ import annotations

import csv
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from signs.detection import gtsdb
from signs.detection.boxes import iou_matrix
from signs.detection.proposals import ColourRange, ProposalConfig, propose

IOU = 0.5
SIGN_FIELDS = ["image", "class_id", "category", "size", "best_iou", "found"]
SIZE_BINS = (0, 24, 32, 48, 64, 1000)
SIZE_LABELS = ("<24", "24-31", "32-47", "48-63", "64+")


def config_to_dict(config: ProposalConfig) -> dict:
    values = asdict(config)
    values["close_radii"] = list(config.close_radii)
    return values


def config_from_dict(values: dict) -> ProposalConfig:
    values = dict(values)
    values["colours"] = {k: ColourRange(**v) for k, v in values["colours"].items()}
    values["close_radii"] = tuple(values["close_radii"])
    return ProposalConfig(**values)


def provenance(out: Path) -> str:
    """Where the thresholds in use came from, for the report."""
    out = Path(out)
    tuning = out / "tuning.json"
    if (out / "config.json").is_file() and tuning.is_file():
        info = json.loads(tuning.read_text())
        return (
            f"Thresholds grid-searched on one training photo in every {info['tune_step']}, "
            f"best recall at most {info['budget']:g} proposals per photo (`tuning.csv`)."
        )
    if (out / "config.json").is_file():
        return "Thresholds read from `config.json`."
    return "Untuned default thresholds (no `config.json`; run with `--tune`)."


def load_config(path: Path | None) -> ProposalConfig:
    """The tuned config saved by `signs proposals --tune`, or the defaults."""
    if path is None or not Path(path).is_file():
        return ProposalConfig()
    return config_from_dict(json.loads(Path(path).read_text()))


def _one_photo(args):
    data_dir, name, boxes, config = args
    from PIL import Image

    image = np.asarray(Image.open(Path(data_dir) / "images" / name).convert("RGB"))
    start = time.perf_counter()
    found = propose(image, config)
    seconds = time.perf_counter() - start
    overlaps = iou_matrix(boxes, [p.box for p in found])
    best = overlaps.max(axis=1) if overlaps.shape[1] else np.zeros(len(boxes))
    return name, [float(v) for v in best], len(found), seconds


def evaluate(data_dir, names, boxes, config, workers: int = 1) -> dict:
    """Per-sign best IoU and per-photo proposal counts over the named photos."""
    jobs = [(str(data_dir), n, boxes[n], config) for n in names]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_one_photo, jobs, chunksize=4))
    else:
        results = [_one_photo(job) for job in jobs]
    signs = []
    for name, best, _, _ in results:
        for box, iou in zip(boxes[name], best, strict=True):
            signs.append(
                {
                    "image": name,
                    "class_id": box.class_id,
                    "category": box.category,
                    "size": box.size,
                    "best_iou": round(iou, 4),
                    "found": iou >= IOU,
                }
            )
    return {
        "signs": signs,
        "proposals_per_photo": float(np.mean([r[2] for r in results])),
        "seconds_per_photo": float(np.mean([r[3] for r in results])),
        "photos": len(results),
    }


def recall_table(signs: list[dict]) -> dict:
    """Recall overall, per category and per size bin."""

    def rate(rows):
        return {
            "found": sum(r["found"] for r in rows),
            "signs": len(rows),
            "recall": round(sum(r["found"] for r in rows) / len(rows), 4) if rows else None,
        }

    table = {"all": rate(signs)}
    for category in gtsdb.CATEGORIES:
        table[category] = rate([r for r in signs if r["category"] == category])
    for lo, hi, label in zip(SIZE_BINS[:-1], SIZE_BINS[1:], SIZE_LABELS, strict=True):
        table[f"size {label}"] = rate([r for r in signs if lo <= r["size"] < hi])
    return table


# ---------------------------------------------------------------- tuning

# Knobs searched, each a list of values. Everything else stays at its default.
GRID = {
    "val_min": (0.06, 0.12),
    "sat_min": (0.30, 0.40),
    "min_shape_score": (0.60, 0.70),
}


def _with(config: ProposalConfig, val_min: float, sat_min: float, min_shape_score: float):
    colours = {
        name: ColourRange(
            r.hue_lo,
            r.hue_hi,
            sat_min if name != "yellow" else max(sat_min, r.sat_min),
            val_min if name != "yellow" else max(val_min, r.val_min),
        )
        for name, r in config.colours.items()
    }
    return config.replace(colours=colours, min_shape_score=min_shape_score)


def tune(data_dir, names, boxes, budget: float, workers: int = 1, base=None):
    """Grid search on the given (training) photos.

    Picks the config with the highest recall among those averaging at most
    `budget` proposals per photo; ties go to fewer proposals. When none
    is within budget, the one with the fewest proposals. Returns
    (best config, one row per grid point).
    """
    base = base or ProposalConfig()
    rows = []
    for values in itertools.product(*GRID.values()):
        knobs = dict(zip(GRID, values, strict=True))
        config = _with(base, **knobs)
        result = evaluate(data_dir, names, boxes, config, workers)
        recall = recall_table(result["signs"])["all"]["recall"]
        rows.append(
            {
                **knobs,
                "recall": recall,
                "proposals_per_photo": round(result["proposals_per_photo"], 2),
                "config": config,
            }
        )
        print(
            f"{knobs}  recall {recall:.3f}  proposals/photo {result['proposals_per_photo']:.1f}",
            flush=True,
        )
    within = [r for r in rows if r["proposals_per_photo"] <= budget]
    if within:
        best = max(within, key=lambda r: (r["recall"], -r["proposals_per_photo"]))
    else:
        best = min(rows, key=lambda r: r["proposals_per_photo"])
        print(
            f"no config averages {budget} proposals per photo or fewer; "
            f"keeping the one with the fewest ({best['proposals_per_photo']})"
        )
    return best["config"], [{k: v for k, v in r.items() if k != "config"} for r in rows]


# ---------------------------------------------------------------- report


def write_report(out: Path, split: str, result: dict, config: ProposalConfig) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = recall_table(result["signs"])
    with open(out / f"signs_{split}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SIGN_FIELDS)
        writer.writeheader()
        writer.writerows(result["signs"])
    summary = {
        "split": split,
        "photos": result["photos"],
        "iou": IOU,
        "proposals_per_photo": round(result["proposals_per_photo"], 2),
        "seconds_per_photo": round(result["seconds_per_photo"], 3),
        "recall": table,
        "config": config_to_dict(config),
    }
    (out / f"recall_{split}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def write_markdown(out: Path, summaries: list[dict], provenance: str) -> Path:
    """One table of recall per category and size, a column per split."""
    sides = [s["split"] for s in summaries]
    keys = list(summaries[0]["recall"])
    lines = [
        "# Sign proposals: colour, morphology, shape",
        "",
        f"A sign is found when a proposal overlaps it with IoU >= {IOU}. {provenance}",
        "",
        "| | " + " | ".join(sides) + " |",
        "|---|" + "---|" * len(sides),
        "| proposals per photo | "
        + " | ".join(f"{s['proposals_per_photo']:.1f}" for s in summaries)
        + " |",
        "| seconds per photo | "
        + " | ".join(f"{s['seconds_per_photo']:.2f}" for s in summaries)
        + " |",
    ]
    for key in keys:
        cells = []
        for s in summaries:
            row = s["recall"][key]
            cells.append(
                "-"
                if row["recall"] is None
                else f"{row['recall']:.1%} ({row['found']}/{row['signs']})"
            )
        lines.append(f"| recall, {key} | " + " | ".join(cells) + " |")
    path = Path(out) / "recall.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def example_figure(data_dir, name, boxes, config, path: Path) -> None:
    """One photo with its proposals (thin, by colour) and true signs (thick white)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from PIL import Image

    image = np.asarray(Image.open(Path(data_dir) / "images" / name).convert("RGB"))
    found = propose(image, config)
    edge = {"red": "#ff3030", "blue": "#30a0ff", "yellow": "#ffd000"}
    figure, axis = plt.subplots(figsize=(13, 7.8))
    axis.imshow(image)
    for p in found:
        axis.add_patch(
            patches.Rectangle(
                (p.x1, p.y1),
                p.x2 - p.x1 + 1,
                p.y2 - p.y1 + 1,
                fill=False,
                edgecolor=edge[p.colour],
                linewidth=0.8,
            )
        )
    for b in boxes:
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
    axis.set_title(
        f"{name}: {len(found)} proposals (thin, by colour), {len(boxes)} true signs (white)"
    )
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
