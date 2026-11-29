"""Figures drawn from the files a run saved, never from live training state."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_training_curves(history_csv: Path, path: Path, best_epoch: int | None = None) -> None:
    """Loss, accuracy and learning rate per epoch, train against validation."""
    with Path(history_csv).open() as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(row["epoch"]) for row in rows]

    def column(name):
        return [float(row[name]) for row in rows]

    figure, (loss_axis, accuracy_axis, lr_axis) = plt.subplots(1, 3, figsize=(13, 3.6))
    for axis, metric, title in (
        (loss_axis, "loss", "Cross-entropy loss"),
        (accuracy_axis, "accuracy", "Accuracy"),
    ):
        axis.plot(epochs, column(f"train_{metric}"), marker="o", label="train")
        axis.plot(epochs, column(f"val_{metric}"), marker="o", label="validation")
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        if best_epoch:
            axis.axvline(best_epoch, color="gray", linestyle="--", linewidth=1)
    accuracy_axis.legend()
    lr_axis.plot(epochs, column("lr"), marker="o", color="tab:green")
    lr_axis.set_title("Learning rate (last layer)")
    lr_axis.set_xlabel("epoch")
    lr_axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    lr_axis.grid(alpha=0.3)
    if best_epoch:
        figure.suptitle(f"Kept checkpoint: epoch {best_epoch} (dashed line)", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_hog_examples(dataset, transform, class_ids: list[int], path: Path) -> None:
    """For a few signs: the photo, the grayscale image HOG reads, and its gradient histograms.

    Each HOG cell is drawn as a star of lines, one per orientation bin, as
    long as that bin is strong. Edges of the sign's outline and symbol show
    up as long strokes along the edge.
    """
    from skimage import exposure

    from signs.class_names import CLASS_NAMES

    first_index = {}
    for index, label in enumerate(dataset.labels):
        if label in class_ids and label not in first_index:
            first_index[label] = index
    missing = [class_id for class_id in class_ids if class_id not in first_index]
    if missing:
        raise ValueError(f"no training image for class(es) {missing}")

    figure, axes = plt.subplots(3, len(class_ids), figsize=(2.2 * len(class_ids), 6.8))
    axes = axes.reshape(3, len(class_ids))
    for column, class_id in enumerate(class_ids):
        # Take a frame from the middle of the track, where the sign is mid-size.
        image, _ = dataset[first_index[class_id] + 15]
        gray = transform.image(image)
        _, drawing = transform(image, visualize=True)
        drawing = exposure.rescale_intensity(drawing, in_range=(0, drawing.max() or 1))
        for row, (picture, cmap) in enumerate(((image, None), (gray, "gray"), (drawing, "gray"))):
            axes[row, column].imshow(picture, cmap=cmap)
            axes[row, column].axis("off")
        axes[0, column].set_title(CLASS_NAMES[class_id], fontsize=8)
    for row, label in enumerate(("photo", "grayscale input", "HOG cells")):
        axes[row, 0].text(
            -0.08,
            0.5,
            label,
            transform=axes[row, 0].transAxes,
            rotation=90,
            va="center",
            ha="right",
            fontsize=9,
        )
    cells = transform.config.pixels_per_cell
    figure.suptitle(
        f"HOG at {transform.image_size}×{transform.image_size}: {cells}×{cells}-pixel cells, "
        f"{transform.config.orientations} orientation bins, "
        f"{transform.feature_size()} features per sign",
        fontsize=10,
    )
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_validation_curves(runs: dict[str, Path], path: Path) -> None:
    """Validation accuracy and loss per epoch for several runs, on shared axes.

    runs maps a legend label to a run folder. A run whose history has no
    epochs (HOG + SVM) is skipped.
    """
    figure, (accuracy_axis, loss_axis) = plt.subplots(1, 2, figsize=(11, 3.8))
    drawn = 0
    for label, run_dir in runs.items():
        with (Path(run_dir) / "history.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        if not rows or "epoch" not in rows[0]:
            continue
        epochs = [int(row["epoch"]) for row in rows]
        accuracy_axis.plot(
            epochs, [float(r["val_accuracy"]) for r in rows], marker="o", label=label
        )
        loss_axis.plot(epochs, [float(r["val_loss"]) for r in rows], marker="o", label=label)
        drawn += 1
    if not drawn:
        plt.close(figure)
        raise ValueError("none of the runs has a per-epoch history")
    accuracy_axis.set_title("Validation accuracy")
    loss_axis.set_title("Validation loss")
    for axis in (accuracy_axis, loss_axis):
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
    accuracy_axis.legend(fontsize=8)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_degradation_grid(image, path: Path, seed: int = 0, title: str = "") -> None:
    """One sign under every degradation (rows) at every severity (columns, 0 = clean)."""
    from signs.data.degradations import DEGRADATIONS, SEVERITIES, degrade

    rows = len(DEGRADATIONS)
    figure, axes = plt.subplots(rows, SEVERITIES + 1, figsize=(1.6 * (SEVERITIES + 1), 1.75 * rows))
    for row, degradation in enumerate(DEGRADATIONS.values()):
        for severity in range(SEVERITIES + 1):
            axis = axes[row, severity]
            axis.imshow(degrade(image, degradation.name, severity, seed))
            axis.set_xticks([])
            axis.set_yticks([])
            if severity:
                axis.set_title(f"{degradation.levels[severity - 1]:g}", fontsize=7, pad=2)
        axes[row, 0].set_ylabel(
            f"{degradation.title}\n({degradation.parameter})",
            fontsize=7,
            rotation=0,
            ha="right",
            va="center",
            labelpad=4,
        )
    axes[0, 0].set_title("clean", fontsize=7, pad=2)
    figure.suptitle(
        title or "Each degradation at severities 1 to 5 (number above: the model's parameter)",
        fontsize=9,
    )
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_robustness_heatmap(summary: list[dict], path: Path) -> None:
    """Models × degradations: clean accuracy, then mean accuracy over severities 1 to 5."""
    import numpy as np

    from signs.data.degradations import DEGRADATIONS

    models = list(dict.fromkeys(row["model"] for row in summary))
    names = [n for n in dict.fromkeys(row["degradation"] for row in summary) if n != "clean"]
    grid = np.zeros((len(models), len(names) + 1))
    for i, model in enumerate(models):
        rows = [row for row in summary if row["model"] == model]
        grid[i, 0] = next(row["accuracy_mean"] for row in rows if row["degradation"] == "clean")
        for j, name in enumerate(names, start=1):
            grid[i, j] = np.mean(
                [row["accuracy_mean"] for row in rows if row["degradation"] == name]
            )
    figure, axis = plt.subplots(figsize=(1.15 * (len(names) + 1) + 2.5, 0.6 * len(models) + 1.6))
    image = axis.imshow(grid, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            axis.text(
                j,
                i,
                f"{100 * grid[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=9,
                color="black" if grid[i, j] > 0.6 else "white",
            )
    axis.set_xticks(
        range(len(names) + 1),
        ["Clean"] + [DEGRADATIONS[n].title for n in names],
        rotation=30,
        ha="right",
        fontsize=8,
    )
    axis.set_yticks(range(len(models)), models, fontsize=8)
    axis.axvline(0.5, color="white", linewidth=2)
    axis.set_title("Test accuracy (%): clean, and mean over the degraded severities", fontsize=10)
    figure.colorbar(image, ax=axis, fraction=0.03)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_robustness_curves(summary: list[dict], path: Path, metric: str = "accuracy") -> None:
    """One panel per degradation: the metric against severity (0 = clean), one line per model.

    The band is ± one standard deviation over seeds. Models without the
    metric (HOG + SVM has no ECE) are left out.
    """
    import numpy as np

    from signs.data.degradations import DEGRADATIONS

    if not any(row[f"{metric}_mean"] != "" for row in summary):
        raise ValueError(f"no model has {metric} scores to draw")
    models = list(dict.fromkeys(row["model"] for row in summary))
    names = [n for n in dict.fromkeys(row["degradation"] for row in summary) if n != "clean"]
    columns = 4
    panel_rows = -(-len(names) // columns)
    figure, axes = plt.subplots(
        panel_rows, columns, figsize=(3.2 * columns, 2.7 * panel_rows), sharey=True, squeeze=False
    )
    for axis, name in zip(axes.flat, names, strict=False):
        for model in models:
            rows = [r for r in summary if r["model"] == model]
            clean = next(r for r in rows if r["degradation"] == "clean")
            points = [clean] + sorted(
                (r for r in rows if r["degradation"] == name), key=lambda r: r["severity"]
            )
            if any(p[f"{metric}_mean"] == "" for p in points):
                continue
            x = [0] + [p["severity"] for p in points[1:]]
            mean = np.array([p[f"{metric}_mean"] for p in points], dtype=float)
            std = np.array([p[f"{metric}_std"] for p in points], dtype=float)
            axis.plot(x, mean, marker="o", markersize=3, label=model)
            axis.fill_between(x, mean - std, mean + std, alpha=0.2)
        axis.set_title(DEGRADATIONS[name].title, fontsize=9)
        axis.set_xticks(range(0, 6))
        if metric == "accuracy":
            axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)
    for axis in axes.flat[len(names) :]:
        axis.axis("off")
    for axis in axes[-1]:
        axis.set_xlabel("severity (0 = clean)", fontsize=8)
    label = {"accuracy": "test accuracy", "ece": "ECE (lower is better)"}.get(metric, metric)
    for axis in axes[:, 0]:
        axis.set_ylabel(label, fontsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_restoration_examples(image, path: Path, severities=(2, 4), seed: int = 0) -> None:
    """For each degradation: the degraded sign and its restoration, at two severities."""
    from signs.data.degradations import DEGRADATIONS, degrade
    from signs.data.restoration import RESTORATIONS, restore

    rows = len(DEGRADATIONS)
    columns = 1 + 2 * len(severities)
    figure, axes = plt.subplots(rows, columns, figsize=(1.6 * columns + 1.4, 1.75 * rows))
    for row, (name, degradation) in enumerate(DEGRADATIONS.items()):
        pictures = [("clean", image)]
        for severity in severities:
            damaged = degrade(image, name, severity, seed)
            pictures.append((f"severity {severity}", damaged))
            pictures.append(("restored", restore(damaged, name, severity, seed)))
        for column, (title, picture) in enumerate(pictures):
            axis = axes[row, column]
            axis.imshow(picture)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(title, fontsize=8)
        axes[row, 0].set_ylabel(
            f"{degradation.title}\n→ {RESTORATIONS[name].title}",
            fontsize=7,
            rotation=0,
            ha="right",
            va="center",
            labelpad=4,
        )
    figure.suptitle("Classical restoration of each degradation", fontsize=9)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_restoration_gain(gains: list[dict], path: Path) -> None:
    """Accuracy gain against PSNR gain, one point per degradation × severity."""
    from signs.data.degradations import DEGRADATIONS

    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    for name in dict.fromkeys(row["degradation"] for row in gains):
        rows = [row for row in gains if row["degradation"] == name]
        axis.scatter(
            [row["psnr_gain"] for row in rows],
            [100 * row["accuracy_gain"] for row in rows],
            s=[14 + 8 * row["severity"] for row in rows],
            label=DEGRADATIONS[name].title,
            alpha=0.85,
        )
    axis.axhline(0, color="gray", linewidth=1)
    axis.axvline(0, color="gray", linewidth=1)
    axis.set_xlabel("PSNR gain from restoration (dB)")
    axis.set_ylabel("accuracy gain from restoration (points)")
    axis.set_title(
        "Does a cleaner image mean a better answer? (larger dot = more severe)", fontsize=9
    )
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7, loc="best")
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_frequency_curves(summary: list[dict], path: Path) -> None:
    """Accuracy against cutoff: low-pass on the left, high-pass on the right."""
    models = list(dict.fromkeys(row["model"] for row in summary))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    titles = {
        "low_pass": "Low-pass: only frequencies below the cutoff",
        "high_pass": "High-pass: only frequencies above the cutoff",
    }
    for axis, kind in zip(axes, ("low_pass", "high_pass"), strict=True):
        for index, model in enumerate(models):
            color = f"C{index}"
            rows = [r for r in summary if r["model"] == model and r["filter"] == kind]
            cutoffs = [r["cutoff"] for r in rows]
            means = [r["accuracy_mean"] for r in rows]
            stds = [r["accuracy_std"] for r in rows]
            axis.plot(cutoffs, means, marker="o", markersize=3, color=color, label=model)
            axis.fill_between(
                cutoffs,
                [m - s for m, s in zip(means, stds, strict=True)],
                [m + s for m, s in zip(means, stds, strict=True)],
                color=color,
                alpha=0.15,
                linewidth=0,
            )
            clean = next(
                r["accuracy_mean"]
                for r in summary
                if r["model"] == model and r["filter"] == "clean"
            )
            axis.axhline(clean, color=color, linestyle=":", linewidth=1)
        axis.set_xscale("log")
        axis.set_xlabel("cutoff (fraction of the Nyquist frequency)")
        axis.set_title(titles[kind], fontsize=9)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy (dotted: unfiltered)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_frequency_examples(image, size: int, cutoffs, path: Path) -> None:
    """One sign at the model's input size, low- and high-passed at each cutoff."""
    from signs.analysis.frequency import filter_image

    cutoffs = list(cutoffs)
    figure, axes = plt.subplots(2, len(cutoffs) + 1, figsize=(1.5 * (len(cutoffs) + 1), 3.4))
    original = image.convert("RGB").resize((size, size))
    for row, kind in enumerate(("low_pass", "high_pass")):
        pictures = [("unfiltered", original)] + [
            (f"{cutoff:g}", filter_image(image, size, kind, cutoff)) for cutoff in cutoffs
        ]
        for column, (title, picture) in enumerate(pictures):
            axis = axes[row, column]
            axis.imshow(picture)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(title, fontsize=8)
        axes[row, 0].set_ylabel(kind.replace("_", "-"), fontsize=8)
    figure.suptitle("One sign, filtered at each cutoff (fraction of Nyquist)", fontsize=9)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _overlay(axis, example, title: str) -> None:
    axis.imshow(example["image"])
    axis.imshow(example["cam"], cmap="jet", alpha=0.4, vmin=0, vmax=1)
    right = example["prediction"] == example["truth"]
    axis.set_title(title, fontsize=6.5, color="black" if right else "firebrick")
    axis.set_xticks([])
    axis.set_yticks([])


def plot_gradcam_gallery(found: dict, path: Path, title: str = "") -> None:
    """Two rows of heatmaps: right answers, then wrong ones."""
    from signs.class_names import CLASS_NAMES

    columns = max(len(found["right"]), len(found["wrong"]), 1)
    figure, axes = plt.subplots(2, columns, figsize=(1.7 * columns, 4.4), squeeze=False)
    for row, kind in enumerate(("right", "wrong")):
        for column in range(columns):
            axis = axes[row, column]
            if column >= len(found[kind]):
                axis.axis("off")
                continue
            example = found[kind][column]
            label = (
                f"{CLASS_NAMES[example['truth']]}\n"
                f"→ {CLASS_NAMES[example['prediction']]} ({example['confidence']:.0%})"
            )
            _overlay(axis, example, label)
        axes[row, 0].set_ylabel(kind, fontsize=9)
    figure.suptitle(title or "Grad-CAM of the predicted class (red title: wrong)", fontsize=9)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_gradcam_degraded(grid: list[list[dict]], path: Path, title: str = "") -> None:
    """One row per sign: its heatmap clean and under each degradation."""
    from signs.class_names import CLASS_NAMES

    rows, columns = len(grid), len(grid[0])
    figure, axes = plt.subplots(
        rows, columns, figsize=(1.35 * columns, 1.6 * rows + 0.5), squeeze=False
    )
    for row, examples in enumerate(grid):
        for column, example in enumerate(examples):
            label = f"{example['title']}\n→ {CLASS_NAMES[example['prediction']][:18]}"
            _overlay(axes[row, column], example, label)
    figure.suptitle(
        title or "Grad-CAM of the predicted class, clean and degraded (red title: wrong)",
        fontsize=9,
    )
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_reliability(rows: list[dict], path: Path) -> None:
    """Reliability diagrams: accuracy against confidence, per model × group.

    Grey: before temperature scaling; colour: after. On the diagonal the
    model is right as often as it says. Below it, it is overconfident.
    """
    models = list(dict.fromkeys(r["model"] for r in rows))
    groups = list(dict.fromkeys(r["group"] for r in rows))
    figure, axes = plt.subplots(
        len(models),
        len(groups),
        figsize=(2.4 * len(groups), 2.4 * len(models) + 0.4),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for i, model in enumerate(models):
        for j, group in enumerate(groups):
            axis = axes[i, j]
            axis.plot([0, 1], [0, 1], color="black", linewidth=0.8, linestyle=":")
            for scaling, color in (("before", "0.6"), ("after", f"C{i}")):
                bins = [
                    r
                    for r in rows
                    if r["model"] == model
                    and r["group"] == group
                    and r["scaling"] == scaling
                    and r["count"]
                ]
                axis.plot(
                    [b["confidence"] for b in bins],
                    [b["accuracy"] for b in bins],
                    marker="o",
                    markersize=2.5,
                    color=color,
                    linewidth=1.2,
                    label=f"{scaling} scaling",
                )
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 1)
            axis.grid(alpha=0.3)
            if i == 0:
                axis.set_title(group, fontsize=9)
            if j == 0:
                axis.set_ylabel(f"{model}\naccuracy", fontsize=8)
            if i == len(models) - 1:
                axis.set_xlabel("confidence", fontsize=8)
            if i == 0 and j == 0:
                axis.legend(fontsize=6, loc="upper left")
    figure.suptitle(
        "Reliability: degraded columns pool all degradations at that severity", fontsize=9
    )
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_risk_coverage(rows: list[dict], path: Path, target_risk: float | None = None) -> None:
    """Error among the answered images against the share answered, one panel per model."""
    models = list(dict.fromkeys(r["model"] for r in rows))
    groups = list(dict.fromkeys(r["group"] for r in rows))
    figure, axes = plt.subplots(
        1, len(models), figsize=(3.2 * len(models), 3.4), squeeze=False, sharey=True
    )
    colors = plt.get_cmap("viridis")
    for i, model in enumerate(models):
        axis = axes[0, i]
        for j, group in enumerate(groups):
            points = [r for r in rows if r["model"] == model and r["group"] == group]
            color = "black" if group == "clean" else colors(0.15 + 0.7 * j / max(1, len(groups)))
            axis.plot(
                [p["coverage"] for p in points],
                [p["risk"] for p in points],
                color=color,
                linewidth=1.3,
                label=group,
            )
        if target_risk is not None:
            axis.axhline(target_risk, color="firebrick", linestyle=":", linewidth=1)
        axis.set_title(model, fontsize=9)
        axis.set_xlabel("coverage (share of images answered)", fontsize=8)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, None)
        axis.grid(alpha=0.3)
    axes[0, 0].set_ylabel("risk (error among answered)", fontsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_ece_by_severity(conditions: list[dict], path: Path) -> None:
    """ECE before (dashed) and after (solid) temperature scaling, mean over degradations."""
    models = list(dict.fromkeys(r["model"] for r in conditions))
    figure, axis = plt.subplots(figsize=(5.6, 3.8))
    for i, model in enumerate(models):
        rows = [r for r in conditions if r["model"] == model]
        severities = sorted({r["severity"] for r in rows})
        for metric, style in (("ece_before", "--"), ("ece_after", "-")):
            means = [
                sum(r[metric] for r in rows if r["severity"] == s)
                / sum(1 for r in rows if r["severity"] == s)
                for s in severities
            ]
            axis.plot(
                severities,
                means,
                linestyle=style,
                marker="o",
                markersize=3,
                color=f"C{i}",
                label=f"{model}, {'before' if metric == 'ece_before' else 'after'}",
            )
    axis.set_xlabel("severity (0 = clean; mean over degradations)")
    axis.set_ylabel("expected calibration error")
    axis.set_ylim(0, None)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_fit_comparison(rows: list[dict], path: Path) -> None:
    """Share answered and error among answered on damaged test images, per model and fit."""
    from signs.analysis.calibration import FIT_TITLES

    targets = {r["target_risk"] for r in rows}

    models = list(dict.fromkeys(r["model"] for r in rows))
    fits = list(dict.fromkeys(r["fit"] for r in rows))
    width = 0.8 / len(fits)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for axis, metric, title in (
        (axes[0], "coverage_degraded", "share of damaged images answered"),
        (axes[1], "risk_degraded", "error among the answered ones"),
    ):
        for j, fit in enumerate(fits):
            values = [
                next((r[metric] for r in rows if r["model"] == m and r["fit"] == fit), "")
                for m in models
            ]
            positions = [i + (j - (len(fits) - 1) / 2) * width for i in range(len(models))]
            axis.bar(
                positions,
                [0 if v == "" else 100 * v for v in values],
                width,
                color=f"C{j}",
                label=f"fitted on {FIT_TITLES[fit]}",
            )
        axis.set_xticks(range(len(models)))
        axis.set_xticklabels(models, fontsize=7, rotation=15, ha="right")
        axis.set_ylabel(f"{title} (%)")
        axis.grid(axis="y", alpha=0.3)
    if len(targets) == 1:
        target = 100 * targets.pop()
        axes[1].axhline(target, color="black", linestyle=":", linewidth=1)
        axes[1].text(len(models) - 0.5, target, "target", va="bottom", ha="right", fontsize=7)
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=7)
    figure.suptitle("Abstaining under damage: mean over the damaged test conditions", fontsize=9)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
