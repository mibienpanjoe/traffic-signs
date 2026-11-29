from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from signs import demo


def _crop():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (30, 34, 3), dtype=np.uint8))


def test_choices_start_with_none_and_list_every_degradation():
    values = [value for _, value in demo.degradation_choices()]
    assert values[0] == demo.NONE
    assert "motion_blur" in values and "haze" in values


def test_no_damage_returns_the_crop_and_no_restoration():
    damaged, restored = demo.damage_crop(_crop(), demo.NONE, 3, repair=True)
    assert restored is None
    assert np.array_equal(np.asarray(damaged), np.asarray(_crop()))


def test_damage_then_restore_gives_two_crops_of_the_same_size():
    damaged, restored = demo.damage_crop(_crop(), "sensor_noise", 4, repair=True)
    assert damaged.size == restored.size == (34, 30)
    assert not np.array_equal(np.asarray(damaged), np.asarray(_crop()))


def test_overlay_and_enlarge_sizes():
    overlay = demo.heat_overlay(_crop(), np.linspace(0, 1, 64 * 64).reshape(64, 64))
    assert overlay.size == (demo.DISPLAY, demo.DISPLAY)
    assert demo.enlarge(_crop()).size == (34 * 5, 30 * 5)
    assert demo.enlarge(None) is None


def test_scene_damage_keeps_the_photo_shape():
    photo = Image.fromarray(np.full((80, 120, 3), 128, dtype=np.uint8))
    assert demo.damage_scene(photo, demo.NONE, 0).shape == (80, 120, 3)
    assert demo.damage_scene(photo, "defocus_blur", 5).shape == (80, 120, 3)


@pytest.mark.skipif(
    not Path("demo_bundle/detector.json").is_file(),
    reason="needs `signs demo-bundle` (trained runs)",
)
def test_bundle_runs_both_tabs():
    models = demo.Models.load(Path("demo_bundle"))
    result = demo.explain(models, Image.open("demo_bundle/examples/crop_01.png"))
    assert max(result["clean"]["top"], key=result["clean"]["top"].get) == "Speed limit 30"
    photo = Image.open("demo_bundle/examples/scene_00846.png")
    picture, rows, n = demo.detect_scene(models, demo.damage_scene(photo, demo.NONE, 0))
    assert picture.size == photo.size and n >= len(rows) >= 1
