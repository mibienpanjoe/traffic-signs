import csv

import numpy as np
import pytest
import torch
import torch.nn as nn

from signs.analysis.gradcam import (
    GradCAM,
    attention_shift,
    centre_share,
    cosine,
    target_layer,
)
from signs.cli import main
from signs.models.mobilenet import build_mobilenet
from signs.models.small_cnn import SmallCNN
from signs.training.trainer import train


def _red_detector():
    """Class 0 = 'how red is the image', class 1 = the opposite."""
    network = nn.Sequential(
        nn.Conv2d(3, 1, kernel_size=1, bias=False),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(1, 2, bias=False),
    )
    with torch.no_grad():
        network[0].weight.copy_(torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1))
        network[4].weight.copy_(torch.tensor([[1.0], [-1.0]]))
    return network.eval()


def test_heatmap_points_at_the_evidence():
    network = _red_detector()
    image = torch.zeros(1, 3, 16, 16)
    image[0, 0, 2:6, 10:14] = 1.0  # a red patch, top right
    cams, probabilities = GradCAM(network, network[1])(image, [0])
    assert cams.shape == (1, 16, 16)
    assert cams.max() == pytest.approx(1)
    peak = np.unravel_index(cams[0].argmax(), cams[0].shape)
    assert 2 <= peak[0] < 6 and 10 <= peak[1] < 14
    assert cams[0, 12, 2] == pytest.approx(0)  # nothing where there is no red
    assert probabilities.shape == (1, 2)
    # Evidence against class 1 is cut at zero: an empty map, not a negative one.
    cams, _ = GradCAM(network, network[1])(image, [1])
    assert cams.max() == pytest.approx(0)


@pytest.mark.parametrize(
    "name, network, side",
    [("small_cnn", SmallCNN(43), 16), ("mobilenet_v2", build_mobilenet(43, False, False), 4)],
)
def test_target_layers_work_on_both_networks(name, network, side):
    network.eval()
    seen = []
    layer = target_layer(network, name)
    layer.register_forward_hook(lambda module, inputs, output: seen.append(output.shape[-1]))
    cams, _ = GradCAM(network, layer)(torch.randn(2, 3, 64, 64))
    assert seen[0] == side
    assert cams.shape == (2, 64, 64)
    assert ((cams >= 0) & (cams <= 1 + 1e-6)).all()
    with pytest.raises(ValueError):
        target_layer(network, "hog_svm")


def test_frozen_trunk_still_gives_a_heatmap():
    network = build_mobilenet(43, pretrained=False, freeze_features=True).eval()
    layer = target_layer(network, "mobilenet_v2")
    # Without the input tracking gradients, the hook on this layer would never fire.
    cams, _ = GradCAM(network, layer)(torch.randn(1, 3, 64, 64))
    assert cams.shape == (1, 64, 64) and np.isfinite(cams).all()


def test_centre_share_and_cosine():
    centre = np.zeros((20, 20))
    centre[8:12, 8:12] = 1
    corner = np.zeros((20, 20))
    corner[:3, :3] = 1
    assert centre_share(centre) == pytest.approx(1)
    assert centre_share(corner) == pytest.approx(0)
    assert centre_share(np.zeros((20, 20))) == 0
    assert cosine(centre, 2 * centre) == pytest.approx(1)
    assert cosine(centre, corner) == pytest.approx(0)
    assert cosine(np.zeros((4, 4)), np.zeros((4, 4))) == 1
    assert cosine(np.zeros((4, 4)), centre[:4, :4] + 1) == 0


def test_attention_shift_and_cli(tiny_config, tmp_path):
    tiny_config.train.epochs = 1
    train(tiny_config)
    rows = attention_shift(tiny_config.run_dir, ["jpeg", "haze"], severity=4, images=20)
    assert [row["degradation"] for row in rows] == ["clean", "jpeg", "haze"]
    assert rows[0]["similarity_to_clean"] == pytest.approx(1)
    for row in rows:
        assert row["images"] == 20
        assert 0 <= row["centre_share"] <= 1
        assert 0 <= row["accuracy"] <= 1
    with pytest.raises(ValueError):
        attention_shift(tiny_config.run_dir, ["rain"])

    out = tmp_path / "gradcam"
    main(
        [
            "gradcam",
            str(tiny_config.run_dir),
            "--images",
            "10",
            "--degradations",
            "jpeg",
            "--per-row",
            "2",
            "--out",
            str(out),
        ]
    )
    folder = out / tiny_config.run_dir.name
    with (folder / "attention.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 2
    assert (folder / "gradcam_gallery.png").is_file()
    assert (folder / "gradcam_degraded.png").is_file()
