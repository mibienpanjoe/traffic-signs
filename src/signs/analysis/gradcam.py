"""Grad-CAM: which part of the image a network's answer rests on.

Grad-CAM (Selvaraju et al., 2017) takes the feature maps of one late
convolutional layer and weighs each map by how much the class score
grows when that map grows (the mean of its gradient). The weighted sum,
with negative evidence cut at zero, is a coarse heatmap of where the
evidence for the class lies. It is upsampled to the image and scaled to
[0, 1].

The layer is the last one that still has some resolution: the last
block of the small CNN before pooling (16×16 at 64×64 input), and the
last stride-16 block of MobileNetV2 (4×4 at 64×64, 8×8 at 128×128).

`attention_shift` measures, over many test images, how far the heatmap
for the true class moves when the image is degraded, and how much of it
lies on the inside of the sign, where the digits and pictograms are.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from signs.data.dataset import SignDataset
from signs.data.degradations import DEGRADATIONS, check, degrade
from signs.data.transforms import eval_transform
from signs.runs import load_trained_model, pick_device

# Share of the image side: the sign interior, inside the ring, in a GTSRB crop.
CENTRE_RADIUS = 0.3
# Classes 0-5, 7 and 8: speed limits, where the digits are the whole answer.
SPEED_LIMITS = (0, 1, 2, 3, 4, 5, 7, 8)


def target_layer(network, model_name: str):
    """The late convolutional layer Grad-CAM reads."""
    if model_name == "small_cnn":
        # The last block's final ReLU, before its max-pool halves the map.
        return network.features[-1][5]
    if model_name == "mobilenet_v2":
        return network.features[13]
    raise ValueError(f"no Grad-CAM layer for model {model_name!r}")


class GradCAM:
    """Heatmaps for a batch of images, for given classes or the predicted ones."""

    def __init__(self, network, layer):
        self.network = network
        self._activation = None
        self._gradient = None
        layer.register_forward_hook(self._keep)

    def _keep(self, module, inputs, output):
        self._activation = output
        output.register_hook(self._keep_gradient)

    def _keep_gradient(self, gradient):
        self._gradient = gradient

    def __call__(self, images: torch.Tensor, classes=None):
        """Returns (heatmaps B×H×W in [0, 1], softmax probabilities B×C), as NumPy."""
        # A frozen trunk does not track gradients; the input must, for the hook to fire.
        images = images.clone().requires_grad_(True)
        self.network.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.network(images)
            if classes is None:
                classes = logits.argmax(dim=1)
            classes = torch.as_tensor(classes, device=logits.device).long()
            logits.gather(1, classes[:, None]).sum().backward()
        weights = self._gradient.mean(dim=(2, 3), keepdim=True)
        cams = F.relu((weights * self._activation).sum(dim=1, keepdim=True))
        cams = F.interpolate(cams, size=images.shape[-2:], mode="bilinear", align_corners=False)
        cams = cams[:, 0]
        peak = cams.flatten(1).max(dim=1).values.clamp_min(1e-12)
        cams = cams / peak[:, None, None]
        probabilities = torch.softmax(logits, dim=1)
        return cams.detach().cpu().numpy(), probabilities.detach().cpu().numpy()


def load_gradcam(run_dir: Path):
    """(GradCAM, the run's config, its eval transform) for a trained network run."""
    device = pick_device()
    network, config = load_trained_model(run_dir, device)
    if config.model.name == "hog_svm":
        raise ValueError("Grad-CAM needs a network; HOG + SVM has no gradients")
    cam = GradCAM(network, target_layer(network, config.model.name))
    return cam, config, eval_transform(config.data), device


def centre_share(cam: np.ndarray, radius: float = CENTRE_RADIUS) -> float:
    """Share of the heatmap's mass inside a central disc of `radius` × side."""
    height, width = cam.shape
    y, x = np.mgrid[:height, :width]
    inside = np.hypot((y + 0.5) / height - 0.5, (x + 0.5) / width - 0.5) <= radius
    total = cam.sum()
    return float(cam[inside].sum() / total) if total > 0 else 0.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two heatmaps: 1 when they point at the same place.

    Two empty heatmaps (no positive evidence anywhere) are alike; an empty
    one and a non-empty one are not.
    """
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 1.0 if norm_a == norm_b else 0.0
    return float((a * b).sum() / (norm_a * norm_b))


def evenly_spaced(n_total: int, n: int) -> list[int]:
    return sorted({int(i) for i in np.linspace(0, n_total - 1, min(n, n_total))})


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def attention_shift(
    run_dir: Path, names=None, severity: int = 3, images: int = 500, seed: int = 0
) -> list[dict]:
    """Per degradation: how the true-class heatmap moves, on evenly spaced test images.

    Each row: accuracy on these images, mean centre share of the heatmap,
    and the mean cosine similarity between each image's degraded and
    clean heatmaps (1 for the clean row). Images are degraded with the
    same (seed, row) seeds as `signs benchmark`.
    """
    names = list(DEGRADATIONS) if names is None else list(names)
    for name in names:
        check(name, severity)
    cam, config, transform, device = load_gradcam(run_dir)
    test = SignDataset(config.data.data_dir, "test", transform=None)
    rows_index = evenly_spaced(len(test), images)
    pictures = [test[i] for i in rows_index]
    batch_size = config.data.batch_size

    def heatmaps(images_list, labels):
        cams, predictions = [], []
        for chunk in _batches(list(zip(images_list, labels, strict=True)), batch_size):
            tensor = torch.stack([transform(image) for image, _ in chunk]).to(device)
            maps, probabilities = cam(tensor, [label for _, label in chunk])
            cams.extend(maps)
            predictions.extend(probabilities.argmax(axis=1).tolist())
        return cams, np.array(predictions)

    labels = [label for _, label in pictures]
    truths = np.array(labels)
    clean_cams, clean_predictions = heatmaps([image for image, _ in pictures], labels)
    speed = np.isin(truths, SPEED_LIMITS)

    def row(name, level, cams, predictions):
        shares = np.array([centre_share(c) for c in cams])
        return {
            "run_name": config.run_name,
            "degradation": name,
            "severity": level,
            "images": len(cams),
            "accuracy": round(float((predictions == truths).mean()), 6),
            "centre_share": round(float(shares.mean()), 6),
            "centre_share_speed_limits": round(float(shares[speed].mean()), 6)
            if speed.any()
            else "",
            "similarity_to_clean": round(
                float(np.mean([cosine(a, b) for a, b in zip(cams, clean_cams, strict=True)])), 6
            ),
        }

    rows = [row("clean", 0, clean_cams, clean_predictions)]
    for name in names:
        damaged = [
            degrade(image, name, severity, seed=(seed, index))
            for (image, _), index in zip(pictures, rows_index, strict=True)
        ]
        cams, predictions = heatmaps(damaged, labels)
        rows.append(row(name, severity, cams, predictions))
        print(
            f"{name:>14} {severity}  accuracy {rows[-1]['accuracy']:.3f}  "
            f"similarity {rows[-1]['similarity_to_clean']:.3f}  "
            f"centre {rows[-1]['centre_share']:.3f}"
        )
    return rows


def _explain(cam, transform, device, images, classes=None):
    """Heatmaps and predictions for a list of PIL images, in one batch."""
    tensor = torch.stack([transform(image) for image in images]).to(device)
    maps, probabilities = cam(tensor, classes)
    return maps, probabilities


def gallery_examples(run_dir: Path, per_row: int = 6, classes=SPEED_LIMITS, seed: int = 0) -> dict:
    """Right and wrong answers on test signs of `classes`, with the heatmap of the answer.

    Test images of those classes are read in a shuffled order until
    `per_row` right and `per_row` wrong answers are found. Each example:
    the image at the model's input size, its heatmap for the predicted
    class, the true and predicted class, and the confidence.
    """
    cam, config, transform, device = load_gradcam(run_dir)
    test = SignDataset(config.data.data_dir, "test", transform=None)
    candidates = [i for i, label in enumerate(test.labels) if label in classes]
    # A fixed shuffle, so the examples come from the whole test set, not its first rows.
    order = [int(i) for i in np.random.default_rng(seed).permutation(candidates)]
    size = config.data.image_size
    found = {"right": [], "wrong": []}
    for chunk in _batches(order, config.data.batch_size):
        pictures = [test[i] for i in chunk]
        maps, probabilities = _explain(cam, transform, device, [p for p, _ in pictures])
        for (image, label), heatmap, probability in zip(pictures, maps, probabilities, strict=True):
            predicted = int(probability.argmax())
            kind = "right" if predicted == label else "wrong"
            if len(found[kind]) < per_row:
                found[kind].append(
                    {
                        "image": image.convert("RGB").resize((size, size)),
                        "cam": heatmap,
                        "truth": label,
                        "prediction": predicted,
                        "confidence": float(probability[predicted]),
                    }
                )
        if all(len(v) == per_row for v in found.values()):
            break
    return found


def degraded_examples(
    run_dir: Path, class_ids=(1, 14, 25, 38), severity: int = 3, seed: int = 0
) -> list[list[dict]]:
    """One test sign per class, clean then under every degradation, with its heatmap.

    Returns one list per sign; each entry has the condition's title, the
    image at the model's input size, the heatmap of the predicted class,
    and whether the prediction is right.
    """
    cam, config, transform, device = load_gradcam(run_dir)
    test = SignDataset(config.data.data_dir, "test", transform=None)
    size = config.data.image_size
    grid = []
    for class_id in class_ids:
        index = next((i for i, label in enumerate(test.labels) if label == class_id), None)
        if index is None:
            raise ValueError(f"the test set has no image of class {class_id}")
        image, label = test[index]
        conditions = [("clean", image)] + [
            (DEGRADATIONS[name].title, degrade(image, name, severity, seed=(seed, index)))
            for name in DEGRADATIONS
        ]
        maps, probabilities = _explain(cam, transform, device, [p for _, p in conditions])
        grid.append(
            [
                {
                    "title": title,
                    "image": picture.convert("RGB").resize((size, size)),
                    "cam": heatmap,
                    "truth": label,
                    "prediction": int(probability.argmax()),
                    "confidence": float(probability.max()),
                }
                for (title, picture), heatmap, probability in zip(
                    conditions, maps, probabilities, strict=True
                )
            ]
        )
    return grid
