import pytest

from signs.detection import metrics
from signs.detection.gtsdb import Box
from signs.detection.verify import Detection


def _det(image, box, score, class_id=1):
    return Detection(image, *box, score, class_id, 0.9, "red", "disc")


def test_average_precision_of_a_perfect_ranking_is_one():
    boxes = {"a": [Box(0, 0, 9, 9, 1)], "b": [Box(0, 0, 9, 9, 1)]}
    detections = [
        _det("a", (0, 0, 9, 9), 0.9),
        _det("b", (0, 0, 9, 9), 0.8),
        _det("b", (50, 50, 59, 59), 0.1),
    ]
    precision, recall, _, n = metrics.pr_curve(detections, boxes)
    assert n == 2
    assert recall.tolist() == [0.5, 1.0, 1.0]
    assert metrics.average_precision(precision, recall) == pytest.approx(1.0)


def test_a_false_alarm_ranked_first_costs_precision():
    boxes = {"a": [Box(0, 0, 9, 9, 1)]}
    detections = [_det("a", (50, 50, 59, 59), 0.9), _det("a", (0, 0, 9, 9), 0.5)]
    precision, recall, _, _ = metrics.pr_curve(detections, boxes)
    assert precision.tolist() == [0.0, 0.5]
    assert metrics.average_precision(precision, recall) == pytest.approx(0.5)


def test_a_second_detection_on_one_sign_is_a_false_positive():
    boxes = {"a": [Box(0, 0, 9, 9, 1)]}
    detections = [_det("a", (0, 0, 9, 9), 0.9), _det("a", (0, 0, 9, 10), 0.8)]
    precision, _, _, _ = metrics.pr_curve(detections, boxes)
    assert precision.tolist() == [1.0, 0.5]


def test_missed_signs_cap_recall_and_ap():
    boxes = {"a": [Box(0, 0, 9, 9, 1), Box(30, 30, 39, 39, 1)], "b": []}
    precision, recall, _, _ = metrics.pr_curve([_det("a", (0, 0, 9, 9), 0.9)], boxes)
    assert recall[-1] == 0.5
    assert metrics.average_precision(precision, recall) == pytest.approx(0.5)


def test_category_follows_the_predicted_class():
    # A danger sign boxed right but named as a prohibitory class counts for neither.
    boxes = {"a": [Box(0, 0, 9, 9, 25)]}
    scores = metrics.category_scores([_det("a", (0, 0, 9, 9), 0.9, class_id=1)], boxes, ["a"])
    assert scores["any sign"]["average_precision"] == pytest.approx(1.0)
    assert scores["danger"]["average_precision"] == 0.0
    assert scores["danger"]["signs"] == 1
    assert scores["prohibitory"]["detections"] == 1
    assert scores["prohibitory"]["average_precision"] == 0.0


def test_stage_losses_count_signs_lost_at_each_stage():
    from signs.detection.proposals import Proposal
    from signs.detection.report import stage_losses

    boxes = {"a": [Box(0, 0, 9, 9, 1), Box(30, 30, 39, 39, 25), Box(60, 60, 69, 69, 38)]}
    proposals = {
        "a": [
            Proposal(0, 0, 9, 9, "red", "disc", 0.9, 0.8),
            Proposal(30, 30, 39, 39, "red", "triangle_up", 0.9, 0.5),
        ]
    }
    detections = [
        _det("a", (0, 0, 9, 9), 2.0, class_id=1),
        _det("a", (30, 30, 39, 39), -1.0, class_id=25),
    ]
    stages = stage_losses(detections, proposals, boxes, ["a"], score_cut=0.0)
    assert [s["signs"] for s in stages] == [3, 2, 1, 1]
    stages = stage_losses(detections, proposals, boxes, ["a"], score_cut=-2.0)
    assert [s["signs"] for s in stages] == [3, 2, 2, 2]
