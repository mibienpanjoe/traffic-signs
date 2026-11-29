import numpy as np
import pytest
from skimage.draw import disk, polygon_perimeter

from signs.detection import proposal_eval
from signs.detection.boxes import iou_matrix, match, non_max_suppression
from signs.detection.proposals import TEMPLATES, ProposalConfig, propose, shape_scores

RED = (200, 30, 30)
BLUE = (30, 70, 190)
WHITE = (235, 235, 235)


def _scene():
    """Grey road scene, 200 x 300, with three painted signs."""
    image = np.full((200, 300, 3), 110, dtype=np.uint8)
    # Prohibitory: red ring around white, centre (50, 50), radius 20.
    image[disk((50, 50), 20)] = RED
    image[disk((50, 50), 14)] = WHITE
    # Danger: red triangle outline with a gap in its base, box x 120-159, y 30-69.
    rows, cols = polygon_perimeter([30, 69, 69], [140, 159, 120], shape=image.shape)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            image[np.clip(rows + dr, 0, 199), np.clip(cols + dc, 0, 299)] = RED
    image[66:71, 136:144] = 110
    # Mandatory: blue disc cut by a white bar, centre (140, 220), radius 22.
    image[disk((140, 220), 22)] = BLUE
    image[118:163, 218:223] = WHITE
    return image


def _truths():
    return [(30, 30, 70, 70), (120, 30, 159, 69), (198, 118, 242, 162)]


def test_iou_of_same_and_disjoint_boxes():
    m = iou_matrix([(0, 0, 9, 9), (0, 0, 9, 9)], [(0, 0, 9, 9), (20, 20, 29, 29), (5, 0, 14, 9)])
    assert m[0, 0] == 1.0
    assert m[0, 1] == 0.0
    assert m[0, 2] == pytest.approx(50 / 150)


def test_match_gives_each_truth_one_detection_highest_score_first():
    truths = [(0, 0, 9, 9)]
    detections = [(1, 0, 10, 9), (0, 0, 9, 9)]
    assert match(detections, truths, scores=[0.2, 0.9]) == [-1, 0]
    assert match(detections, truths, scores=[0.9, 0.2]) == [0, -1]
    assert match([(50, 50, 59, 59)], truths) == [-1]
    assert match([], truths) == []


def test_non_max_suppression_keeps_best_of_overlapping():
    boxes = [(0, 0, 9, 9), (1, 1, 10, 10), (30, 30, 39, 39)]
    assert sorted(non_max_suppression(boxes, [0.5, 0.9, 0.1], 0.3)) == [1, 2]


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_each_template_scores_best_as_itself(name):
    scores = shape_scores(TEMPLATES[name])
    assert scores[name] == pytest.approx(1.0)
    assert max(scores, key=scores.get) == name


def test_proposer_finds_ring_broken_triangle_and_cut_blue_disc():
    image = _scene()
    found = propose(image, ProposalConfig())
    overlaps = iou_matrix(_truths(), [p.box for p in found])
    assert (overlaps.max(axis=1) >= 0.5).all(), overlaps.max(axis=1)
    best = [found[j] for j in overlaps.argmax(axis=1)]
    assert [p.colour for p in best] == ["red", "red", "blue"]
    assert best[1].shape == "triangle_up"


def test_proposer_finds_nothing_on_plain_grey():
    assert propose(np.full((120, 160, 3), 110, dtype=np.uint8)) == []


def test_config_round_trips_through_json_values():
    config = ProposalConfig().replace(min_shape_score=0.7, close_radii=(2,))
    assert proposal_eval.config_from_dict(proposal_eval.config_to_dict(config)) == config


def test_recall_table_counts_by_category_and_size():
    signs = [
        {"category": "danger", "size": 20, "found": True},
        {"category": "danger", "size": 40, "found": False},
        {"category": "mandatory", "size": 70, "found": True},
    ]
    table = proposal_eval.recall_table(signs)
    assert table["all"] == {"found": 2, "signs": 3, "recall": 0.6667}
    assert table["danger"]["recall"] == 0.5
    assert table["size <24"]["found"] == 1
    assert table["other"]["recall"] is None


def test_report_says_where_the_thresholds_came_from(tmp_path):
    assert "Untuned" in proposal_eval.provenance(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    assert "config.json" in proposal_eval.provenance(tmp_path)
    (tmp_path / "tuning.json").write_text('{"tune_step": 2, "budget": 50}')
    assert "one training photo in every 2" in proposal_eval.provenance(tmp_path)
    assert "at most 50 proposals" in proposal_eval.provenance(tmp_path)


def test_report_of_photos_without_signs_writes_an_empty_table(tmp_path):
    result = {"signs": [], "proposals_per_photo": 3.0, "seconds_per_photo": 0.1, "photos": 2}
    summary = proposal_eval.write_report(tmp_path, "val", result, ProposalConfig())
    assert summary["recall"]["all"]["recall"] is None
    assert (tmp_path / "signs_val.csv").read_text().startswith("image,class_id")


def test_a_detection_whose_best_sign_is_taken_is_a_false_positive():
    # Two stacked signs; the second detection sits on A but also reaches 0.5 with B.
    truths = [(0, 0, 9, 19), (0, 10, 9, 29)]
    detections = [(0, 0, 9, 19), (0, 5, 9, 24)]
    assert match(detections, truths, scores=[0.9, 0.8]) == [0, -1]
