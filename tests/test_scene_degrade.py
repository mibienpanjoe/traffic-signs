import numpy as np
import pytest

from signs.data.degradations import DEGRADATIONS
from signs.detection import robustness
from signs.detection.gtsdb import Box
from signs.detection.scene_degrade import REFERENCE_CROP, degrade_scene
from signs.detection.verify import Detection


def _photo():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (60, 90, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", list(DEGRADATIONS))
def test_every_degradation_keeps_shape_and_type_and_is_repeatable(name):
    photo = _photo()
    out = degrade_scene(photo, name, 3, seed=(0, 7))
    assert out.shape == photo.shape and out.dtype == np.uint8
    assert np.array_equal(out, degrade_scene(photo, name, 3, seed=(0, 7)))
    assert np.array_equal(degrade_scene(photo, name, 0), photo)


def test_blur_is_sized_to_the_reference_crop_not_the_photo():
    # A single bright dot spreads over a disk of radius 0.10 * 49 px at defocus severity 5.
    photo = np.zeros((200, 300, 3), dtype=np.uint8)
    photo[100, 150] = 255
    out = degrade_scene(photo, "defocus_blur", 5)
    lit = np.argwhere(out[..., 0] > 0)
    radius = np.abs(lit - [100, 150]).max()
    assert radius == pytest.approx(0.10 * REFERENCE_CROP, abs=1.5)


def test_stage_shares_follow_each_sign():
    boxes = {"a": [Box(0, 0, 9, 9, 1), Box(30, 30, 39, 39, 25)], "b": []}
    proposals = {"a": [(0, 0, 9, 9), (30, 30, 39, 39)], "b": [(5, 5, 14, 14)]}
    detections = [
        Detection("a", 0, 0, 9, 9, 1.5, 1, 0.9, "red", "disc"),
        Detection("a", 30, 30, 39, 39, 1.2, 14, 0.9, "red", "triangle_up"),
    ]
    shares = robustness.stages(detections, proposals, boxes, ["a", "b"], cut=1.0)
    assert shares == {"proposed": 1.0, "kept": 1.0, "named": 0.5}
    shares = robustness.stages(detections, proposals, boxes, ["a", "b"], cut=1.3)
    assert shares == {"proposed": 1.0, "kept": 0.5, "named": 0.5}
