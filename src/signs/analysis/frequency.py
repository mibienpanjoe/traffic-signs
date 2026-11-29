"""Which spatial frequencies a model relies on.

Each test image is resized to the model's input size, then filtered in
the Fourier domain. A low-pass keeps the frequencies below a cutoff: the
coarse shape and colour of the sign. A high-pass keeps those above it:
edges, digits and fine texture. If a model still reads high-passed signs,
it uses fine detail, and blur or JPEG, which remove fine detail first,
should hurt it most.

Cutoffs are fractions of the Nyquist frequency, the finest pattern a
pixel grid holds (one cycle every two pixels). The filter is a smooth
Gaussian on the radius, with gain one half at the cutoff, so it does not
ring the way a sharp disc does. A high-pass also removes the mean colour,
which is added back so the picture stays in range.

`frequency_run` writes runs/<run>/frequency.csv; `summarize` averages
several seeds per model.
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from signs.analysis.aggregate import mean_std
from signs.analysis.metrics import classification_scores, expected_calibration_error
from signs.data.dataset import SignDataset
from signs.data.degradations import to_array, to_image
from signs.runs import write_csv

FREQUENCY_FILE = "frequency.csv"
KINDS = ("low_pass", "high_pass")
CUTOFFS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75)
CLEAN = "clean"
FIELDS = [
    "run_name",
    "model",
    "filter",
    "cutoff",
    "images",
    "accuracy",
    "macro_f1",
    "ece",
    "mean_confidence",
]


def radial_frequency(height: int, width: int) -> np.ndarray:
    """Distance of each FFT coefficient from zero frequency, 1 = Nyquist."""
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    return np.hypot(fy, fx) / 0.5


def frequency_filter(image: np.ndarray, kind: str, cutoff: float) -> np.ndarray:
    """Low- or high-pass an H×W×3 image in [0, 1]; returns the same shape, clipped."""
    if kind not in KINDS:
        raise ValueError(f"filter must be one of {', '.join(KINDS)}, got {kind!r}")
    if not cutoff > 0:
        raise ValueError(f"cutoff must be positive, got {cutoff}")
    height, width = image.shape[:2]
    # Reflect-pad so the FFT does not see a jump where the image wraps around.
    pad_y, pad_x = height // 2, width // 2
    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect")
    radius = radial_frequency(*padded.shape[:2])
    low = np.exp(-np.log(2) * (radius / cutoff) ** 2)
    gain = low if kind == "low_pass" else 1 - low
    spectrum = np.fft.fft2(padded, axes=(0, 1)) * gain[..., None]
    filtered = np.real(np.fft.ifft2(spectrum, axes=(0, 1)))[pad_y:-pad_y, pad_x:-pad_x]
    if kind == "high_pass":
        filtered = filtered + image.mean(axis=(0, 1))
    return np.clip(filtered, 0, 1)


def filter_image(image: Image.Image, size: int, kind: str, cutoff: float) -> Image.Image:
    """Resize to the model's input size, then filter: the model sees exactly this."""
    resized = image.convert("RGB").resize((size, size), Image.BILINEAR)
    return to_image(frequency_filter(to_array(resized), kind, cutoff))


class FilteredDataset:
    """Test images, resized and frequency-filtered, then given to `transform`."""

    def __init__(self, base, size: int, kind: str, cutoff: float, transform):
        self.base = base
        self.size = size
        self.kind = kind
        self.cutoff = cutoff
        self.transform = transform
        self.labels = [base.labels[i] for i in base.indices]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, position):
        image, label = self.base[position]
        image = filter_image(image, self.size, self.kind, self.cutoff)
        return self.transform(image), label


def conditions(cutoffs=None) -> list[tuple[str, float | str]]:
    """(filter, cutoff) pairs to score, the unfiltered test set first."""
    cutoffs = list(CUTOFFS if cutoffs is None else cutoffs)
    for cutoff in cutoffs:
        if not cutoff > 0:
            raise ValueError(f"cutoffs must be positive, got {cutoff}")
    return [(CLEAN, "")] + [(kind, cutoff) for kind in KINDS for cutoff in cutoffs]


def frequency_run(run_dir: Path, cutoffs=None, workers: int | None = None) -> list[dict]:
    """Score one trained run on low- and high-passed test images; writes frequency.csv."""
    from signs.analysis.robustness import Scorer

    run_dir = Path(run_dir)
    scorer = Scorer(run_dir, workers)
    data_dir = scorer.config.data.data_dir
    size = scorer.config.data.image_size
    rows = []
    for kind, cutoff in conditions(cutoffs):
        if kind == CLEAN:
            dataset = SignDataset(data_dir, "test", transform=scorer.transform)
        else:
            raw = SignDataset(data_dir, "test", transform=None)
            dataset = FilteredDataset(raw, size, kind, cutoff, scorer.transform)
        truths, predictions, confidences = scorer(dataset)
        scores = classification_scores(truths, predictions)
        row = {
            "run_name": scorer.config.run_name,
            "model": scorer.config.model.name,
            "filter": kind,
            "cutoff": cutoff,
            "images": len(truths),
            "accuracy": round(scores["accuracy"], 6),
            "macro_f1": round(scores["macro_f1"], 6),
            "ece": "",
            "mean_confidence": "",
        }
        if confidences is not None:
            row["ece"] = round(expected_calibration_error(confidences, predictions == truths), 6)
            row["mean_confidence"] = round(float(confidences.mean()), 6)
        rows.append(row)
        print(f"{run_dir.name}  {kind:>9} {cutoff!s:>5}  accuracy {row['accuracy']:.3f}")
    write_csv(run_dir / FREQUENCY_FILE, rows, fieldnames=FIELDS)
    return rows


def _read(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / FREQUENCY_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: signs frequency {run_dir}")
    with path.open() as handle:
        return list(csv.DictReader(handle))


def summarize(models: dict[str, list[Path]]) -> list[dict]:
    """Mean ± std of accuracy over seeds, per model label × filter × cutoff."""
    summary = []
    first_keys = None
    for label, run_dirs in models.items():
        if not run_dirs:
            raise ValueError(f"no runs given for {label}")
        tables = [_read(run_dir) for run_dir in run_dirs]
        keys = [[(r["filter"], r["cutoff"]) for r in table] for table in tables]
        if any(k != keys[0] for k in keys):
            raise ValueError(f"the runs of {label} did not score the same cutoffs")
        # The table and the figure compare models column by column.
        first_keys = keys[0] if first_keys is None else first_keys
        if keys[0] != first_keys:
            raise ValueError(f"{label} was scored at other cutoffs than the first model")
        for position, (kind, cutoff) in enumerate(keys[0]):
            values = [float(table[position]["accuracy"]) for table in tables]
            mean, std = mean_std(values)
            summary.append(
                {
                    "model": label,
                    "filter": kind,
                    "cutoff": float(cutoff) if cutoff else "",
                    "seeds": len(values),
                    "accuracy_mean": round(mean, 6),
                    "accuracy_std": round(std, 6),
                }
            )
    return summary


def frequency_table(summary: list[dict]) -> str:
    """Markdown: accuracy in percent, unfiltered then each filter × cutoff."""
    models = list(dict.fromkeys(row["model"] for row in summary))
    columns = [(row["filter"], row["cutoff"]) for row in summary if row["model"] == models[0]]
    titles = [
        "Unfiltered" if kind == CLEAN else f"{'Low' if kind == 'low_pass' else 'High'} {cutoff:g}"
        for kind, cutoff in columns
    ]
    lines = ["| Model | " + " | ".join(titles) + " |", "|---" * (len(titles) + 1) + "|"]
    for model in models:
        values = {
            (row["filter"], row["cutoff"]): row["accuracy_mean"]
            for row in summary
            if row["model"] == model
        }
        cells = [f"{100 * values[key]:.1f}" for key in columns]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
