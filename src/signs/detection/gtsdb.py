"""The German Traffic Sign Detection Benchmark (GTSDB): street photos and their signs.

GTSDB holds 900 photos of 1360 x 800 pixels, shot from a car around
Bochum. Each sign in them has a box and one of the 43 GTSRB classes, in
`gt.txt`, one sign per line:

    00000.ppm;774;411;815;446;11

The four numbers are the leftmost column, top row, rightmost column and
bottom row of the sign, all inclusive. A photo without signs has no
line. The benchmark scores three categories of sign, by shape and
colour: prohibitory (round, red rim), danger (triangle, red rim) and
mandatory (round, blue). The rest (priority road, yield, stop, no entry,
end-of signs) are "other".

The official split trains on photos 00000-00599 and tests on
00600-00899. Validation comes out of the training photos in blocks of
consecutive numbers, because neighbouring photos can come from the same
stretch of road (see `neighbour_similarity`).
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

URL = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
ARCHIVE = "FullIJCNN2013.zip"
ARCHIVE_BYTES = 1_661_866_983
IMAGE_WIDTH, IMAGE_HEIGHT = 1360, 800
N_IMAGES = 900
N_OFFICIAL_TRAIN = 600

CATEGORY_CLASSES = {
    "prohibitory": (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16),
    "danger": (11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31),
    "mandatory": (33, 34, 35, 36, 37, 38, 39, 40),
    "other": (6, 12, 13, 14, 17, 32, 41, 42),
}
CATEGORIES = tuple(CATEGORY_CLASSES)
CATEGORY_OF = {c: name for name, classes in CATEGORY_CLASSES.items() for c in classes}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Box:
    """One sign: inclusive pixel bounds and its GTSRB class."""

    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1 + 1

    @property
    def height(self) -> int:
        return self.y2 - self.y1 + 1

    @property
    def size(self) -> int:
        """Longer side in pixels, the size the degradation study scales by."""
        return max(self.width, self.height)

    @property
    def category(self) -> str:
        return CATEGORY_OF[self.class_id]


def image_name(index: int) -> str:
    return f"{index:05d}.png"


def image_index(name: str) -> int:
    return int(Path(name).stem)


# ---------------------------------------------------------------- download


def _fetch(url: str, path: Path) -> None:
    partial = path.with_suffix(path.suffix + ".part")
    print(f"downloading {url} (about {ARCHIVE_BYTES / 1e9:.1f} GB)")
    urllib.request.urlretrieve(url, partial)
    partial.replace(path)


def extract(archive: Path, dest: Path) -> int:
    """Copy gt.txt and every top-level photo out of the archive, as PNG.

    The archive also holds each sign cut out per class; those are skipped,
    since the boxes in gt.txt give the same crops. PNG keeps every pixel
    of the PPM originals at half the disk space. Returns the photo count.
    """
    images = dest / "images"
    images.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if len(parts) != 2:
                continue
            name = parts[1]
            if name == "gt.txt":
                with zf.open(info) as src, open(dest / "gt.txt", "wb") as out:
                    shutil.copyfileobj(src, out)
            elif name.endswith(".ppm"):
                target = images / image_name(image_index(name))
                if not target.is_file():
                    # Write under a temporary name, so an interrupted run never
                    # leaves a truncated photo that a rerun would take as done.
                    partial = target.with_suffix(".part")
                    with zf.open(info) as src:
                        Image.open(src).convert("RGB").save(partial, format="PNG")
                    partial.replace(target)
                count += 1
    return count


def download(dest: Path, keep_archive: bool = False) -> None:
    """Fetch the archive into dest, extract photos and boxes, then drop the archive."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    images = dest / "images"
    have = len(list(images.glob("*.png"))) if images.is_dir() else 0
    if (dest / "gt.txt").is_file() and have == N_IMAGES:
        print(f"already present: {dest}")
        return
    archive = dest / ARCHIVE
    if not archive.is_file() or archive.stat().st_size != ARCHIVE_BYTES:
        _fetch(URL, archive)
    count = extract(archive, dest)
    if count != N_IMAGES:
        raise ValueError(f"{archive} held {count} photos, expected {N_IMAGES}")
    print(f"saved {count} photos to {images} and boxes to {dest / 'gt.txt'}")
    if not keep_archive:
        archive.unlink()
        print(f"removed {archive}")


# ---------------------------------------------------------------- ground truth


def parse_ground_truth(path: Path, n_images: int = N_IMAGES) -> dict[str, list[Box]]:
    """Boxes of every photo, by PNG name. Photos without a sign map to []."""
    boxes: dict[str, list[Box]] = {image_name(i): [] for i in range(n_images)}
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        fields = line.split(";")
        if len(fields) != 6:
            raise ValueError(f"{path}:{number}: expected 6 fields, got {line!r}")
        name = image_name(image_index(fields[0]))
        if name not in boxes:
            raise ValueError(f"{path}:{number}: photo {fields[0]} is outside 0..{n_images - 1}")
        x1, y1, x2, y2, class_id = (int(v) for v in fields[1:])
        if not (0 <= x1 <= x2 < IMAGE_WIDTH and 0 <= y1 <= y2 < IMAGE_HEIGHT):
            raise ValueError(f"{path}:{number}: box outside the photo: {line!r}")
        if class_id not in CATEGORY_OF:
            raise ValueError(f"{path}:{number}: unknown class {class_id}")
        boxes[name].append(Box(x1, y1, x2, y2, class_id))
    return boxes


# ---------------------------------------------------------------- split


def split_images(
    n_images: int = N_IMAGES,
    n_train: int = N_OFFICIAL_TRAIN,
    val_fraction: float = 0.2,
    block: int = 20,
    seed: int = 42,
    empty: set[int] | frozenset[int] = frozenset(),
) -> dict[str, list[str]]:
    """Official train/test cut, then whole blocks of training photos to validation.

    Photos 0..n_train-1 are training, the rest test, as in the benchmark.
    The training photos are cut into blocks of `block` consecutive
    numbers, so two neighbouring photos of one road never sit on both
    sides. Photos without signs (`empty`, by number) bunch together in
    GTSDB, so blocks are drawn by stratum: sorted by how many empty
    photos they hold, cut into groups, and a seeded draw takes the
    validation share from every group. Validation then sees about as
    much empty road as training, and its false-alarm rate means the same.
    """
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must be between 0 and 1, got {val_fraction}")
    if n_train % block:
        raise ValueError(f"{n_train} training photos do not divide into blocks of {block}")
    n_blocks = n_train // block
    n_val = max(1, round(n_blocks * val_fraction))
    generator = torch.Generator().manual_seed(seed)
    # Ties in the empty count are broken at random, so equal blocks still mix.
    tiebreak = torch.randperm(n_blocks, generator=generator).tolist()
    empties = [
        sum(1 for i in range(b * block, (b + 1) * block) if i in empty) for b in range(n_blocks)
    ]
    ranked = sorted(range(n_blocks), key=lambda b: (empties[b], tiebreak[b]))
    val_blocks = set()
    for k in range(n_val):
        stratum = ranked[k * n_blocks // n_val : (k + 1) * n_blocks // n_val]
        pick = torch.randint(len(stratum), (1,), generator=generator).item()
        val_blocks.add(stratum[pick])
    split: dict[str, list[str]] = {name: [] for name in SPLITS}
    for i in range(n_images):
        if i >= n_train:
            side = "test"
        elif i // block in val_blocks:
            side = "val"
        else:
            side = "train"
        split[side].append(image_name(i))
    return split


def empty_photos(boxes: dict[str, list[Box]]) -> frozenset[int]:
    """Numbers of the photos without a sign."""
    return frozenset(image_index(name) for name, signs in boxes.items() if not signs)


SPLIT_DEFAULTS = {"val_fraction": 0.2, "block": 20, "seed": 42}


def official_split(boxes: dict[str, list[Box]]) -> dict[str, list[str]]:
    """The split every Phase 7 step uses: `split_images` stratified by these boxes."""
    return split_images(n_images=len(boxes), empty=empty_photos(boxes), **SPLIT_DEFAULTS)


# ---------------------------------------------------------------- dataset


class Scenes:
    """The photos of one split with their boxes; scenes[i] is (RGB array, boxes, name)."""

    def __init__(self, data_dir: Path, split: str):
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; known: {list(SPLITS)}")
        self.data_dir = Path(data_dir)
        gt = self.data_dir / "gt.txt"
        if not gt.is_file():
            raise FileNotFoundError(f"{gt} is missing; run `signs gtsdb-download` first")
        all_boxes = parse_ground_truth(gt)
        self.names = official_split(all_boxes)[split]
        self.boxes = {name: all_boxes[name] for name in self.names}

    def __len__(self) -> int:
        return len(self.names)

    def image(self, name: str) -> np.ndarray:
        return np.asarray(Image.open(self.data_dir / "images" / name).convert("RGB"))

    def __getitem__(self, index: int):
        name = self.names[index]
        return self.image(name), self.boxes[name], name


# ---------------------------------------------------------------- statistics


def split_summary(boxes: dict[str, list[Box]], split: dict[str, list[str]]) -> dict:
    """Photo and sign counts per split, per category, and sign sizes."""
    summary = {}
    for side, names in split.items():
        signs = [box for name in names for box in boxes[name]]
        sizes = np.array([box.size for box in signs]) if signs else np.zeros(1)
        categories = Counter(box.category for box in signs)
        summary[side] = {
            "photos": len(names),
            "photos_without_signs": sum(1 for name in names if not boxes[name]),
            "signs": len(signs),
            "max_signs_in_one_photo": max((len(boxes[name]) for name in names), default=0),
            "signs_per_category": {name: categories[name] for name in CATEGORIES},
            "classes_present": len({box.class_id for box in signs}),
            "sign_size_px": {
                "min": int(sizes.min()),
                "median": float(np.median(sizes)),
                "max": int(sizes.max()),
                "p10": float(np.percentile(sizes, 10)),
                "p90": float(np.percentile(sizes, 90)),
            },
            "aspect_ratio_w_over_h": round(
                float(np.median([b.width / b.height for b in signs])) if signs else 0.0, 3
            ),
        }
    return summary


def class_counts(boxes: dict[str, list[Box]], split: dict[str, list[str]]) -> dict[int, dict]:
    """Signs of each class on each side of the split."""
    counts: dict[int, dict] = defaultdict(lambda: {side: 0 for side in split})
    for side, names in split.items():
        for name in names:
            for box in boxes[name]:
                counts[box.class_id][side] += 1
    return dict(sorted(counts.items()))


def _thumb(path: Path) -> np.ndarray:
    gray = np.asarray(Image.open(path).convert("L").resize((34, 20)), dtype=np.float64).ravel()
    gray = (gray - gray.mean()) / (gray.std() + 1e-6)
    return gray / np.sqrt(gray.size)


def neighbour_similarity(images_dir: Path, n_images: int, seed: int = 0) -> dict:
    """Do neighbouring photo numbers show the same place?

    Compares the correlation of 34 x 20 grey thumbnails of photo i and
    i+1 with that of random pairs. A high share of neighbours far above
    the random pairs means a random split would leak near-copies.
    """
    thumbs = np.stack([_thumb(Path(images_dir) / image_name(i)) for i in range(n_images)])
    neighbours = (thumbs[:-1] * thumbs[1:]).sum(axis=1)
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n_images, size=4 * n_images)
    b = rng.integers(0, n_images, size=4 * n_images)
    keep = np.abs(a - b) > 50
    random_pairs = (thumbs[a[keep]] * thumbs[b[keep]]).sum(axis=1)
    cut = float(np.percentile(random_pairs, 99))
    return {
        "neighbour_correlation_median": round(float(np.median(neighbours)), 3),
        "random_pair_correlation_median": round(float(np.median(random_pairs)), 3),
        "random_pair_correlation_p99": round(cut, 3),
        "neighbours_above_random_p99": round(float((neighbours > cut).mean()), 3),
    }
