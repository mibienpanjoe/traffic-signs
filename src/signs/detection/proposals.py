"""Classical sign proposals: colour segmentation, morphology, shape tests.

German signs are painted in a few saturated colours: a red rim
(prohibitory, danger, stop, yield, no entry), a blue disc (mandatory) or
a yellow diamond (priority road). The proposer finds them in four steps,
no learning involved:

1. Colour. Each pixel's hue, saturation and value (HSV) decide whether
   it is sign red, sign blue or sign yellow. Hue does not change with
   the brightness of the light, so one threshold works in sun and shade.
2. Morphology. A closing joins a red rim broken by glare, filling the
   holes turns a ring or a triangle outline into a solid shape, and an
   opening removes specks of a few pixels.
3. Regions. Each connected blob is a candidate, judged by its convex
   hull: the hull of a triangle rim with a gap is still a triangle,
   where filling holes cannot close it. Blobs too small, too large, too
   long, or whose hull fills too little of its box (a diagonal stroke),
   are dropped.
4. Shape. The blob, scaled into a 32 x 32 square, is compared with a
   disc, a triangle pointing up, one pointing down, an octagon and a
   diamond. The best overlap is the shape score, and blobs that look
   like none of them are dropped.

Every threshold lives in `ProposalConfig`. `signs proposals --tune`
searches the colour floors and the shape cutoff on training photos only.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.color import rgb2hsv
from skimage.draw import polygon
from skimage.morphology import convex_hull_image
from skimage.transform import resize

COLOURS = ("red", "blue", "yellow")
SHAPES = ("disc", "triangle_up", "triangle_down", "octagon", "diamond")
TEMPLATE = 32


@dataclass(frozen=True)
class ColourRange:
    """Hue interval (wrapping past 1 when lo > hi) and minimum saturation and value."""

    hue_lo: float
    hue_hi: float
    sat_min: float
    val_min: float

    def mask(self, hsv: np.ndarray) -> np.ndarray:
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        if self.hue_lo <= self.hue_hi:
            hue = (h >= self.hue_lo) & (h <= self.hue_hi)
        else:
            hue = (h >= self.hue_lo) | (h <= self.hue_hi)
        return hue & (s >= self.sat_min) & (v >= self.val_min)


@dataclass(frozen=True)
class ProposalConfig:
    colours: dict = field(
        default_factory=lambda: {
            "red": ColourRange(0.93, 0.04, 0.30, 0.06),
            "blue": ColourRange(0.55, 0.70, 0.35, 0.06),
            "yellow": ColourRange(0.08, 0.18, 0.40, 0.20),
        }
    )
    # One pass per closing radius: 1 keeps neighbouring signs apart, 3
    # joins a rim broken by glare or a blue disc cut by its white arrow.
    close_radii: tuple = (1, 3)
    open_radius: int = 1
    min_size: int = 10
    max_size: int = 250
    max_aspect: float = 1.6
    min_fill: float = 0.35
    min_shape_score: float = 0.6
    # Two passes often find the same sign; keep the best-shaped of boxes
    # overlapping more than this.
    dedupe_iou: float = 0.6
    # Grow each box by this share of its size on every side: blob edges
    # fall a pixel or two inside the painted rim.
    margin: float = 0.05

    def replace(self, **changes) -> ProposalConfig:
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class Proposal:
    x1: int
    y1: int
    x2: int
    y2: int
    colour: str
    shape: str
    shape_score: float
    fill: float

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


def _templates() -> dict[str, np.ndarray]:
    n = TEMPLATE
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    shapes = {"disc": (xx - c) ** 2 + (yy - c) ** 2 <= (n / 2) ** 2}

    def poly(points):
        mask = np.zeros((n, n), dtype=bool)
        rows, cols = polygon([p[1] for p in points], [p[0] for p in points], (n, n))
        mask[rows, cols] = True
        return mask

    shapes["triangle_up"] = poly([(c, 0), (n - 1, n - 1), (0, n - 1)])
    shapes["triangle_down"] = poly([(0, 0), (n - 1, 0), (c, n - 1)])
    angles = np.deg2rad(22.5 + 45 * np.arange(8))
    r = (n / 2) / np.cos(np.deg2rad(22.5))
    shapes["octagon"] = poly([(c + r * np.cos(a), c + r * np.sin(a)) for a in angles])
    shapes["diamond"] = poly([(c, 0), (n - 1, c), (c, n - 1), (0, c)])
    return shapes


TEMPLATES = _templates()


def shape_scores(blob: np.ndarray) -> dict[str, float]:
    """IoU of a filled blob, scaled to 32 x 32, with each ideal sign shape."""
    small = resize(blob.astype(float), (TEMPLATE, TEMPLATE), order=1, anti_aliasing=True) >= 0.5
    scores = {}
    for name, template in TEMPLATES.items():
        union = (small | template).sum()
        scores[name] = float((small & template).sum() / union) if union else 0.0
    return scores


def colour_masks(image: np.ndarray, config: ProposalConfig) -> dict[str, np.ndarray]:
    """Boolean mask per sign colour, before any morphology."""
    hsv = rgb2hsv(image)
    return {name: config.colours[name].mask(hsv) for name in COLOURS if name in config.colours}


def _disk(radius: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return xx**2 + yy**2 <= radius**2


def clean_mask(mask: np.ndarray, config: ProposalConfig, close_radius: int = 1) -> np.ndarray:
    if close_radius:
        mask = ndimage.binary_closing(mask, structure=_disk(close_radius))
    mask = ndimage.binary_fill_holes(mask)
    if config.open_radius:
        mask = ndimage.binary_opening(mask, structure=_disk(config.open_radius))
    return mask


def regions(mask: np.ndarray, colour: str, config: ProposalConfig, shape) -> list[Proposal]:
    """Blobs of a cleaned mask that pass the size, aspect, fill and shape tests."""
    height, width = shape
    labels, _ = ndimage.label(mask)
    found = []
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        rows, cols = slices
        h, w = rows.stop - rows.start, cols.stop - cols.start
        if not config.min_size <= max(h, w) <= config.max_size or min(h, w) < config.min_size / 2:
            continue
        if max(h, w) / min(h, w) > config.max_aspect:
            continue
        # The convex hull closes a triangle whose rim has a gap, where
        # filling holes cannot: the shape is judged on the hull.
        blob = convex_hull_image(labels[slices] == index)
        fill = float(blob.mean())
        if fill < config.min_fill:
            continue
        scores = shape_scores(blob)
        best = max(scores, key=scores.get)
        if scores[best] < config.min_shape_score:
            continue
        grow_x, grow_y = round(config.margin * w), round(config.margin * h)
        found.append(
            Proposal(
                max(0, cols.start - grow_x),
                max(0, rows.start - grow_y),
                min(width - 1, cols.stop - 1 + grow_x),
                min(height - 1, rows.stop - 1 + grow_y),
                colour,
                best,
                round(scores[best], 4),
                round(fill, 4),
            )
        )
    return found


def propose(image: np.ndarray, config: ProposalConfig | None = None) -> list[Proposal]:
    """Candidate sign boxes in one RGB photo (H x W x 3, uint8 or float in [0, 1])."""
    from signs.detection.boxes import non_max_suppression

    config = config or ProposalConfig()
    found: list[Proposal] = []
    for colour, mask in colour_masks(image, config).items():
        for radius in config.close_radii:
            found += regions(clean_mask(mask, config, radius), colour, config, image.shape[:2])
    if not found:
        return found
    keep = non_max_suppression(
        [p.box for p in found], [p.shape_score for p in found], config.dedupe_iou
    )
    return [found[i] for i in sorted(keep)]
