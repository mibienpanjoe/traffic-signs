"""What the web demo does, without the web: every step is a plain function.

Two tabs share these functions (see app.py):

- Sign crop: damage a cropped sign with one of the Phase 4 degradations,
  optionally undo it with the Phase 5 classical restoration, then let the
  clean-trained and the damage-trained small CNN name it, each with its
  Grad-CAM heatmap.
- Street photo: damage a whole photo, then run the Phase 7 detector on it
  and draw what it finds.

A `Models` folder holds everything the demo loads: the two networks with
their fitted temperatures, the verifier and the proposer thresholds. It
is the layout `signs demo-bundle` writes and the Hugging Face model repo
holds.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from signs.class_names import CLASS_NAMES
from signs.data.degradations import DEGRADATIONS, degrade
from signs.data.restoration import restore
from signs.detection import proposal_eval as pe
from signs.detection import verify
from signs.detection.scene_degrade import degrade_scene

NETWORKS = {"clean": "cnn_scratch-seed0", "adapted": "cnn_degrade-seed0"}
NETWORK_TITLES = {"clean": "Small CNN, clean training", "adapted": "Small CNN, damage training"}
RUN_FILES = ("config.yaml", "model.pt", "temperature.json")
CATEGORY_RGB = {
    "prohibitory": (214, 39, 40),
    "danger": (255, 127, 14),
    "mandatory": (31, 119, 180),
    "other": (127, 127, 127),
}
NONE = "none"
DISPLAY = 192


def bundle(
    out: Path,
    runs_dir: Path = Path("runs"),
    proposal_config: Path = Path("results/phase7/proposals/config.json"),
    verifier: Path = Path("runs/phase7/verifier.pkl"),
    detection_scores: Path = Path("results/phase7/detection/scores_val.json"),
) -> Path:
    """Copy what the demo needs into one folder (a few hundred KB)."""
    out = Path(out)
    for key, run in NETWORKS.items():
        (out / key).mkdir(parents=True, exist_ok=True)
        for name in RUN_FILES:
            shutil.copy2(Path(runs_dir) / run / name, out / key / name)
    shutil.copy2(proposal_config, out / "proposals.json")
    shutil.copy2(verifier, out / "verifier.pkl")
    cut = json.loads(Path(detection_scores).read_text())["score_cut"]
    (out / "detector.json").write_text(json.dumps({"score_cut": cut}, indent=2) + "\n")
    return out


def export_examples(
    out: Path,
    gtsrb_dir: Path = Path("data/hf"),
    gtsdb_dir: Path = Path("data/gtsdb"),
    classes=(1, 14, 13, 17, 25, 38),
    scenes=("00615.png", "00698.png", "00846.png", "00655.png"),
) -> list[Path]:
    """A few GTSRB test crops and GTSDB test photos for the demo's example lists."""
    import io

    from signs.data.dataset import _table

    out = Path(out) / "examples"
    out.mkdir(parents=True, exist_ok=True)
    table = _table(str(gtsrb_dir), "test")
    labels = table.column("label").to_pylist()
    written = []
    for class_id in classes:
        row = labels.index(class_id)
        raw = table.column("image")[row].as_py()["bytes"]
        path = out / f"crop_{class_id:02d}.png"
        Image.open(io.BytesIO(raw)).convert("RGB").save(path)
        written.append(path)
    for name in scenes:
        path = out / f"scene_{name}"
        shutil.copy2(Path(gtsdb_dir) / "images" / name, path)
        written.append(path)
    return written


@dataclass
class Models:
    networks: dict
    verifier: verify.Verifier
    proposals: object
    score_cut: float

    @staticmethod
    def load(folder: Path) -> Models:
        from signs.analysis.gradcam import load_gradcam

        folder = Path(folder)
        networks = {}
        for key in NETWORKS:
            cam, config, transform, device = load_gradcam(folder / key)
            classifier = verify.Classifier(folder / key)
            networks[key] = (cam, transform, device, classifier)
        return Models(
            networks=networks,
            verifier=verify.Verifier.load(folder / "verifier.pkl"),
            proposals=pe.load_config(folder / "proposals.json"),
            score_cut=json.loads((folder / "detector.json").read_text())["score_cut"],
        )


def degradation_choices() -> list[tuple[str, str]]:
    """(label, value) pairs for a dropdown, "none" first."""
    return [("None", NONE)] + [(d.title, name) for name, d in DEGRADATIONS.items()]


def damage_crop(image: Image.Image, name: str, severity: int, repair: bool, seed: int = 0):
    """(damaged crop, restored crop or None)."""
    image = image.convert("RGB")
    if name == NONE or severity == 0:
        return image, None
    damaged = degrade(image, name, severity, seed)
    return damaged, restore(damaged, name, severity, seed) if repair else None


def heat_overlay(image: Image.Image, cam: np.ndarray, size: int = DISPLAY) -> Image.Image:
    """The crop with its Grad-CAM heatmap on top (jet colours: red is where the evidence is)."""
    from matplotlib import colormaps

    base = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float64) / 255
    heat = (
        np.asarray(
            Image.fromarray(np.uint8(cam * 255)).resize((size, size), Image.BILINEAR),
            dtype=np.float64,
        )
        / 255
    )
    colour = colormaps["jet"](heat)[..., :3]
    mixed = 0.5 * base + 0.5 * colour
    return Image.fromarray(np.uint8(np.clip(mixed, 0, 1) * 255))


def enlarge(image: Image.Image | None, size: int = DISPLAY) -> Image.Image | None:
    """A small crop scaled up with square pixels, so the damage stays visible on screen."""
    if image is None:
        return None
    scale = max(1, size // max(image.size))
    return image.resize((image.width * scale, image.height * scale), Image.NEAREST)


def explain(models: Models, image: Image.Image, top_k: int = 3) -> dict:
    """Per network: top classes with calibrated probabilities, and a heatmap overlay."""
    out = {}
    for key, (cam, transform, device, classifier) in models.networks.items():
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
        maps, _ = cam(tensor)
        with torch.no_grad():
            logits = classifier.network(tensor.to(classifier.device)) / classifier.temperature
            probabilities = torch.softmax(logits, dim=1)[0].numpy()
        order = np.argsort(probabilities)[::-1][:top_k]
        out[key] = {
            "top": {CLASS_NAMES[i]: float(probabilities[i]) for i in order},
            "heatmap": heat_overlay(image, np.asarray(maps[0])),
        }
    return out


def damage_scene(image: Image.Image, name: str, severity: int, seed: int = 0) -> np.ndarray:
    pixels = np.asarray(image.convert("RGB"))
    if name == NONE or severity == 0:
        return pixels
    return degrade_scene(pixels, name, severity, seed)


def detect_scene(models: Models, pixels: np.ndarray, network: str = "clean"):
    """(annotated photo, rows of [class, category, score, probability]) at the demo cut."""
    proposals = verify.propose(pixels, models.proposals)
    classifier = models.networks[network][3]
    found = [
        d
        for d in verify.detect(pixels, "photo", proposals, models.verifier, classifier)
        if d.score >= models.score_cut
    ]
    picture = Image.fromarray(pixels)
    draw = ImageDraw.Draw(picture)
    font = ImageFont.load_default(size=18)
    rows = []
    for d in sorted(found, key=lambda d: -d.score):
        colour = CATEGORY_RGB[d.category]
        draw.rectangle((d.x1 - 2, d.y1 - 2, d.x2 + 2, d.y2 + 2), outline=colour, width=3)
        label = f"{CLASS_NAMES[d.class_id]} {d.probability:.0%}"
        left, top, right, bottom = draw.textbbox((d.x1, d.y2 + 5), label, font=font)
        draw.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill=colour)
        draw.text((d.x1, d.y2 + 5), label, fill=(255, 255, 255), font=font)
        rows.append(
            [CLASS_NAMES[d.class_id], d.category, round(d.score, 2), round(d.probability, 3)]
        )
    return picture, rows, len(proposals)
