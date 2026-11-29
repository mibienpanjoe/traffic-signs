import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from signs.detection import gtsdb


def _write_gt(path, lines):
    path.write_text("\n".join(lines) + "\n")
    return path


def test_ground_truth_keeps_empty_photos_and_inclusive_bounds(tmp_path):
    gt = _write_gt(
        tmp_path / "gt.txt",
        [
            "00000.ppm;774;411;815;446;11",
            "00000.ppm;10;10;29;49;38",
            "00002.ppm;0;0;15;15;14",
        ],
    )
    boxes = gtsdb.parse_ground_truth(gt, n_images=3)
    assert list(boxes) == ["00000.png", "00001.png", "00002.png"]
    assert boxes["00001.png"] == []
    first = boxes["00000.png"][0]
    assert (first.width, first.height, first.size) == (42, 36, 42)
    assert first.category == "danger"
    assert boxes["00000.png"][1].category == "mandatory"
    assert boxes["00002.png"][0].category == "other"


@pytest.mark.parametrize(
    "line",
    [
        "00000.ppm;10;10;5;20;1",  # x2 < x1
        "00000.ppm;10;10;20;900;1",  # below the photo
        "00000.ppm;10;10;20;20;43",  # no class 43
        "00000.ppm;10;10;20;20",  # field missing
        "00009.ppm;10;10;20;20;1",  # photo outside the range
    ],
)
def test_ground_truth_refuses_bad_lines(tmp_path, line):
    with pytest.raises(ValueError):
        gtsdb.parse_ground_truth(_write_gt(tmp_path / "gt.txt", [line]), n_images=3)


def test_categories_cover_all_43_classes_once():
    classes = [c for group in gtsdb.CATEGORY_CLASSES.values() for c in group]
    assert sorted(classes) == list(range(43))


def test_split_keeps_official_test_and_whole_blocks():
    split = gtsdb.split_images(val_fraction=0.2, block=20, seed=42)
    assert sorted(sum(split.values(), [])) == [gtsdb.image_name(i) for i in range(900)]
    assert split["test"] == [gtsdb.image_name(i) for i in range(600, 900)]
    assert len(split["val"]) == 120
    val_blocks = {gtsdb.image_index(n) // 20 for n in split["val"]}
    train_blocks = {gtsdb.image_index(n) // 20 for n in split["train"]}
    assert not val_blocks & train_blocks
    assert split == gtsdb.split_images(val_fraction=0.2, block=20, seed=42)
    assert split["val"] != gtsdb.split_images(val_fraction=0.2, block=20, seed=1)["val"]


def test_split_gives_validation_its_share_of_empty_photos():
    # Empty photos bunched at the end of the training range, as in GTSDB.
    empty = frozenset(range(480, 600))
    split = gtsdb.split_images(val_fraction=0.2, block=20, seed=0, empty=empty)
    val_empty = sum(1 for n in split["val"] if gtsdb.image_index(n) in empty)
    train_empty = sum(1 for n in split["train"] if gtsdb.image_index(n) in empty)
    assert val_empty / len(split["val"]) == pytest.approx(0.2, abs=0.1)
    assert train_empty / len(split["train"]) == pytest.approx(0.2, abs=0.1)


def test_split_refuses_blocks_that_do_not_divide():
    with pytest.raises(ValueError):
        gtsdb.split_images(block=7)


def test_extract_takes_photos_and_boxes_not_crops(tmp_path):
    archive = tmp_path / "full.zip"
    pixels = np.random.default_rng(0).integers(0, 256, (8, 12, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PPM")
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("FullIJCNN2013/00000.ppm", buffer.getvalue())
        zf.writestr("FullIJCNN2013/00001.ppm", buffer.getvalue())
        zf.writestr("FullIJCNN2013/00/00000.ppm", buffer.getvalue())
        zf.writestr("FullIJCNN2013/gt.txt", "00000.ppm;1;1;4;4;0\n")
        zf.writestr("FullIJCNN2013/ReadMe.txt", "readme")
    dest = tmp_path / "gtsdb"
    assert gtsdb.extract(archive, dest) == 2
    assert sorted(p.name for p in (dest / "images").iterdir()) == ["00000.png", "00001.png"]
    restored = np.asarray(Image.open(dest / "images" / "00000.png"))
    assert np.array_equal(restored, pixels)
    assert (dest / "gt.txt").read_text() == "00000.ppm;1;1;4;4;0\n"


def test_summary_counts_signs_per_split_and_category(tmp_path):
    gt = _write_gt(
        tmp_path / "gt.txt",
        [
            "00000.ppm;0;0;19;19;1",
            "00000.ppm;0;0;39;29;12",
            "00003.ppm;0;0;9;9;25",
        ],
    )
    boxes = gtsdb.parse_ground_truth(gt, n_images=4)
    split = {"train": ["00000.png", "00001.png"], "val": ["00002.png"], "test": ["00003.png"]}
    summary = gtsdb.split_summary(boxes, split)
    assert summary["train"]["signs"] == 2
    assert summary["train"]["photos_without_signs"] == 1
    assert summary["train"]["signs_per_category"]["prohibitory"] == 1
    assert summary["train"]["signs_per_category"]["other"] == 1
    assert summary["train"]["sign_size_px"]["max"] == 40
    assert summary["val"]["signs"] == 0
    assert summary["test"]["signs_per_category"]["danger"] == 1
    counts = gtsdb.class_counts(boxes, split)
    assert counts[25] == {"train": 0, "val": 0, "test": 1}


def test_neighbour_similarity_flags_repeated_photos(tmp_path):
    rng = np.random.default_rng(0)
    images = tmp_path / "images"
    images.mkdir()
    for i in range(120):
        if i % 2 == 0:
            base = rng.integers(0, 256, (20, 34, 3), dtype=np.uint8)
        Image.fromarray(base).save(images / gtsdb.image_name(i))
    result = gtsdb.neighbour_similarity(images, 120)
    assert result["neighbours_above_random_p99"] >= 0.45
    assert result["neighbour_correlation_median"] > result["random_pair_correlation_median"]
