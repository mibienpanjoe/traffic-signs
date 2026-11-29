import json

import numpy as np
from PIL import Image

from signs.detection import verify
from signs.detection.gtsdb import Box
from signs.detection.proposals import Proposal


def test_crop_keeps_gtsrb_border_and_clips_to_photo():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    assert verify.crop(image, (50, 40, 99, 59)).size == (50 + 2 * 5, 20 + 2 * 5)
    assert verify.crop(image, (0, 0, 99, 9)).size == (100 + 10, 10 + 5)
    big = verify.crop(image, (20, 20, 119, 79))
    assert big.size == (100 + 2 * 10, 60 + 2 * 6)


def _photo(path, sign_at=None):
    image = np.full((80, 120, 3), 100, dtype=np.uint8)
    if sign_at:
        x, y = sign_at
        image[y : y + 20, x : x + 20] = (220, 20, 20)
        image[y + 5 : y + 15, x + 5 : x + 15] = 255
    Image.fromarray(image).save(path)


def test_labelled_crops_use_overlap_and_skip_the_grey_zone(tmp_path):
    (tmp_path / "images").mkdir()
    _photo(tmp_path / "images" / "00000.png", sign_at=(10, 10))
    boxes = {"00000.png": [Box(10, 10, 29, 29, 1)]}
    proposals = {
        "00000.png": [
            Proposal(10, 10, 29, 29, "red", "disc", 0.9, 0.8),  # on the sign
            Proposal(60, 40, 79, 59, "red", "disc", 0.9, 0.8),  # background
            Proposal(18, 10, 37, 29, "red", "disc", 0.9, 0.8),  # IoU 0.43: skipped
        ]
    }
    crops, labels = verify.labelled_crops(tmp_path, ["00000.png"], boxes, proposals)
    assert labels.tolist() == [1, 0]
    crops, labels = verify.labelled_crops(tmp_path, ["00000.png"], boxes, proposals, jitters=2)
    assert labels.tolist() == [1, 0, 1, 1, 1]


def test_verifier_learns_ringed_squares_from_flat_patches():
    rng = np.random.default_rng(0)

    def sign():
        a = np.full((30, 30, 3), rng.integers(90, 130), dtype=np.uint8)
        a[4:26, 4:26] = (220, 20, 20)
        a[9:21, 9:21] = 250
        return Image.fromarray(a)

    def background():
        return Image.fromarray(rng.integers(0, 256, (30, 30, 3), dtype=np.uint8))

    crops = [sign() for _ in range(20)] + [background() for _ in range(20)]
    labels = np.array([1] * 20 + [0] * 20)
    verifier, rows = verify.fit_verifier(crops, labels, crops, labels)
    assert len(rows) == len(verify.SVM_C)
    scores = verifier.score([sign(), background()])
    assert scores[0] > 0 > scores[1]


def test_proposal_cache_is_reused_only_for_the_same_config(tmp_path):
    from signs.detection.proposals import ProposalConfig

    (tmp_path / "images").mkdir()
    _photo(tmp_path / "images" / "00000.png")
    cache = tmp_path / "cache.json"
    config = ProposalConfig()
    first = verify.proposals_for(tmp_path, ["00000.png"], config, cache)
    assert cache.is_file()
    assert verify.proposals_for(tmp_path, ["00000.png"], config, cache) == first
    other = config.replace(min_shape_score=0.9)
    verify.proposals_for(tmp_path, ["00000.png"], other, cache)
    saved = json.loads(json.loads(cache.read_text())["config"])
    assert saved["min_shape_score"] == 0.9
