"""Phase 4 degradations on full street photos, scaled to sign size.

On GTSRB crops a blur is a fraction of the crop's shorter side, so a
severity means the same visible damage on every sign. A street photo is
1360 x 800 pixels, but the signs in it are small: a blur scaled to the
photo would wipe every sign out, and a blur in crop pixels would leave
them untouched. Here the fraction applies to a reference crop: the
median GTSDB sign (39 px) with the GTSRB border of 5 px on each side,
49 px. A sign of median size then gets the same damage at severity s as
a GTSRB crop at severity s; smaller signs get more, larger ones less, as
they would from a real camera.

The other degradations act per pixel (noise, light, exposure, haze) or
at a factor (resolution, JPEG quality) and need no scaling.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from signs.data import degradations as d

REFERENCE_CROP = 49
BLURS = {"motion_blur": "length", "defocus_blur": "radius"}


def degrade_scene(image: np.ndarray, name: str, severity: int, seed=0) -> np.ndarray:
    """A uint8 RGB photo under one degradation, blur sized to the reference crop."""
    degradation = d.check(name, severity)
    if severity == 0:
        return image
    rng = np.random.default_rng(seed)
    level = degradation.levels[severity - 1]
    pixels = image.astype(np.float64) / 255.0
    if name == "motion_blur":
        kernel = d.line_kernel(level * REFERENCE_CROP, rng.uniform(0, 180))
        out = d.to_srgb(d.convolve(d.to_linear(pixels), kernel))
    elif name == "defocus_blur":
        kernel = d.disk_kernel(level * REFERENCE_CROP)
        out = d.to_srgb(d.convolve(d.to_linear(pixels), kernel))
    else:
        out = degradation.apply(pixels, level, rng)
    return np.asarray(d.to_image(out))


def degrader(name: str, severity: int, seed: int = 0):
    """A (image, photo name) -> image function, seeded per photo."""
    from signs.detection.gtsdb import image_index

    def apply(image: np.ndarray, photo: str) -> np.ndarray:
        return degrade_scene(image, name, severity, (seed, image_index(photo)))

    return apply


def preview(image: np.ndarray, box, names, severity: int, seed: int = 0) -> list[Image.Image]:
    """One sign cut from the photo under each degradation, for a figure."""
    from signs.detection.verify import crop

    return [
        Image.fromarray(np.asarray(crop(degrade_scene(image, n, severity, seed), box)))
        for n in names
    ]
