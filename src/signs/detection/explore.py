"""Look at GTSDB before detecting anything: counts, sign sizes, a few scenes."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from signs.class_names import CLASS_NAMES  # noqa: E402
from signs.detection import gtsdb  # noqa: E402
from signs.runs import write_json  # noqa: E402

CATEGORY_COLOURS = {
    "prohibitory": "#d62728",
    "danger": "#ff7f0e",
    "mandatory": "#1f77b4",
    "other": "#7f7f7f",
}


def _size_figure(boxes, split, path: Path) -> None:
    bins = np.geomspace(8, 256, 21)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for category in gtsdb.CATEGORIES:
        sizes = [
            b.size
            for names in split.values()
            for n in names
            for b in boxes[n]
            if b.category == category
        ]
        axes[0].hist(
            sizes,
            bins=bins,
            histtype="step",
            linewidth=1.8,
            color=CATEGORY_COLOURS[category],
            label=f"{category} ({len(sizes)})",
        )
    for side in gtsdb.SPLITS:
        sizes = [b.size for n in split[side] for b in boxes[n]]
        axes[1].hist(
            sizes, bins=bins, histtype="step", linewidth=1.8, label=f"{side} ({len(sizes)})"
        )
    for axis, title in zip(axes, ("by category", "by split"), strict=True):
        axis.set_xscale("log")
        axis.set_xticks([8, 16, 32, 64, 128, 256], ["8", "16", "32", "64", "128", "256"])
        axis.set_xlabel("sign size, longer side (px)")
        axis.set_ylabel("signs")
        axis.set_title(f"GTSDB sign sizes, {title}")
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def _scene_figure(data_dir: Path, boxes, names, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    for axis, name in zip(axes.ravel(), names, strict=False):
        axis.imshow(Image.open(data_dir / "images" / name))
        for box in boxes[name]:
            colour = CATEGORY_COLOURS[box.category]
            axis.add_patch(
                patches.Rectangle(
                    (box.x1, box.y1),
                    box.width,
                    box.height,
                    fill=False,
                    edgecolor=colour,
                    linewidth=2,
                )
            )
            axis.text(
                box.x1,
                box.y1 - 6,
                f"{box.class_id} {CLASS_NAMES[box.class_id]}",
                color="white",
                fontsize=7,
                bbox={"facecolor": colour, "edgecolor": "none", "pad": 1},
            )
        axis.set_title(f"{name}: {len(boxes[name])} sign(s)", fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def _markdown(summary: dict, similarity: dict, split_args: dict) -> str:
    rows = ["| | " + " | ".join(gtsdb.SPLITS) + " |", "|---|" + "---|" * len(gtsdb.SPLITS)]

    def row(label, get):
        rows.append(f"| {label} | " + " | ".join(str(get(summary[s])) for s in gtsdb.SPLITS) + " |")

    row("photos", lambda s: s["photos"])
    row("photos without signs", lambda s: s["photos_without_signs"])
    row("signs", lambda s: s["signs"])
    for category in gtsdb.CATEGORIES:
        row(f"  {category}", lambda s, c=category: s["signs_per_category"][c])
    row("classes present (of 43)", lambda s: s["classes_present"])
    row("sign size, median px", lambda s: s["sign_size_px"]["median"])
    row(
        "sign size, 10th-90th pct px",
        lambda s: f"{s['sign_size_px']['p10']:.0f}-{s['sign_size_px']['p90']:.0f}",
    )
    row("sign size, min-max px", lambda s: f"{s['sign_size_px']['min']}-{s['sign_size_px']['max']}")
    return "\n".join(
        [
            "# GTSDB: street scenes and their signs",
            "",
            f"Official cut: photos 00000-00{gtsdb.N_OFFICIAL_TRAIN - 1} train, the rest test. "
            f"Validation: {split_args['val_fraction']:.0%} of the training photos, in whole blocks "
            f"of {split_args['block']} consecutive numbers, drawn within strata of blocks with "
            f"as many photos without signs (seed {split_args['seed']}).",
            "",
            *rows,
            "",
            "## Do neighbouring photos show the same place?",
            "",
            "Correlation of 34 x 20 grey thumbnails, photo i against photo i+1, "
            "and random pairs more than 50 numbers apart:",
            "",
            f"- neighbours, median: {similarity['neighbour_correlation_median']}",
            f"- random pairs, median: {similarity['random_pair_correlation_median']}, "
            f"99th percentile: {similarity['random_pair_correlation_p99']}",
            f"- neighbours above that 99th percentile: "
            f"{similarity['neighbours_above_random_p99']:.1%}",
            "",
        ]
    )


def explore(data_dir: Path, out: Path, val_fraction=0.2, block=20, seed=42) -> dict:
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_images = len(list((data_dir / "images").glob("*.png")))
    if n_images != gtsdb.N_IMAGES:
        raise FileNotFoundError(
            f"{data_dir / 'images'} holds {n_images} photos, expected {gtsdb.N_IMAGES}; "
            "run `signs gtsdb-download`"
        )
    split_args = {"val_fraction": val_fraction, "block": block, "seed": seed}
    boxes = gtsdb.parse_ground_truth(data_dir / "gt.txt")
    split = gtsdb.official_split(boxes, **split_args)
    summary = gtsdb.split_summary(boxes, split)
    similarity = gtsdb.neighbour_similarity(data_dir / "images", n_images)

    write_json(
        out / "summary.json", {"split": split_args, "splits": summary, "neighbours": similarity}
    )
    with open(out / "split.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "split", "signs"])
        for side in gtsdb.SPLITS:
            for name in split[side]:
                writer.writerow([name, side, len(boxes[name])])
    with open(out / "classes.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_id", "name", "category", *gtsdb.SPLITS])
        for class_id, counts in gtsdb.class_counts(boxes, split).items():
            writer.writerow(
                [
                    class_id,
                    CLASS_NAMES[class_id],
                    gtsdb.CATEGORY_OF[class_id],
                    *(counts[s] for s in gtsdb.SPLITS),
                ]
            )
    (out / "summary.md").write_text(_markdown(summary, similarity, split_args))
    _size_figure(boxes, split, out / "sign_sizes.png")
    busiest = sorted(split["train"], key=lambda n: -len(boxes[n]))[:2]
    smallest = min(
        (n for n in split["train"] if boxes[n]), key=lambda n: min(b.size for b in boxes[n])
    )
    empty = next(n for n in split["train"] if not boxes[n])
    _scene_figure(data_dir, boxes, [*busiest, smallest, empty], out / "scenes.png")
    for path in (
        "summary.md",
        "summary.json",
        "split.csv",
        "classes.csv",
        "sign_sizes.png",
        "scenes.png",
    ):
        print(f"saved {out / path}")
    return summary
