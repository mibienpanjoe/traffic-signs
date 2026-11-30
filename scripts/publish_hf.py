"""Publish the demo to Hugging Face: weights to a model repo, the app to a Space.

    uv run --extra demo signs demo-bundle
    uv run --extra demo python scripts/publish_hf.py --owner YOUR_HF_NAME [--model-only]

Needs a write token (`hf auth login`, or HF_TOKEN in the environment).
The model repo gets the bundle without the example photos (weights,
temperatures, verifier, proposer thresholds, a model card). The Space
gets app.py, the `signs` package, the examples and a requirements file,
and reads the weights from the model repo through SIGNS_MODEL_REPO.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "demo_bundle"
GRADIO_VERSION = "6.32.0"

REQUIREMENTS = """\
--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2.4,<3
torchvision>=0.19,<1
numpy>=1.26,<3
pillow>=10,<12
pyarrow>=15,<22
pyyaml>=6,<7
scikit-image>=0.22,<1
scikit-learn>=1.4,<2
scipy>=1.11,<2
matplotlib>=3.8,<4
huggingface_hub
"""

SPACE_CARD = """\
---
title: Traffic signs under degradation
emoji: 🚸
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: {gradio}
app_file: app.py
pinned: false
license: apache-2.0
models:
  - {model}
---

Damage a German traffic sign, or a whole street photo, with blur, noise, low
light, overexposure, low resolution, JPEG or dust haze; then see what a
small CNN trained on clean signs and one trained on damaged signs make of it,
with Grad-CAM, and what a classical detector (colour and shape proposals,
HOG + linear SVM verifier) finds in the street.

Code and results: {code}

Example images come from the German Traffic Sign Recognition and Detection
Benchmarks (GTSRB, GTSDB; Stallkamp et al. 2012, Houben et al. 2013).
"""

MODEL_CARD = """\
---
license: apache-2.0
library_name: pytorch
tags:
  - image-classification
  - traffic-signs
  - gtsrb
  - gtsdb
---

# Traffic signs under degradation: demo weights

By Mibienpan Joseph PARE. Files the demo app (`app.py` in the code
repository, run locally) loads:

- `clean/`: small CNN (75k parameters) trained on GTSRB crops at 64 px,
  with its validation temperature (`temperature.json`).
- `adapted/`: the same network trained with random damage on half the crops.
  Over 3 seeds this recipe scores 94.5% clean and 76.7% under damage, against 60.6%
  for `clean/`, on the eight damage types and five severities it was trained
  on. With one family left out of training, blur and noise keep part of the
  gain and dust haze keeps none.
- `verifier.pkl`: HOG + linear SVM, sign against background, trained on
  GTSDB training photos. A pickle: load only if you trust this repo.
- `proposals.json`: colour and shape thresholds of the proposer.
- `detector.json`: verifier score cut, best F1 on GTSDB validation photos.

Technical report: {code}/blob/main/report/report.pdf

Training, evaluation and the numbers behind every choice: {code}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--owner", required=True, help="Hugging Face user or organisation")
    parser.add_argument("--model", default="traffic-signs-under-damage")
    parser.add_argument("--space", default="traffic-signs-under-damage")
    parser.add_argument(
        "--code", default="https://github.com/mibienpanjoe/traffic-signs-under-degradation"
    )
    parser.add_argument(
        "--model-only",
        action="store_true",
        help="update the model repo only; do not create or upload the Space",
    )
    parser.add_argument(
        "--dry-run",
        type=Path,
        default=None,
        metavar="DIR",
        help="write the model and Space folders into DIR instead of uploading",
    )
    args = parser.parse_args()
    if not (BUNDLE / "detector.json").is_file():
        raise SystemExit("no demo_bundle/: run `signs demo-bundle` first")

    model_id, space_id = f"{args.owner}/{args.model}", f"{args.owner}/{args.space}"
    if args.dry_run is not None:
        build_model(args.dry_run / "model", space_id, args.code)
        build_space(args.dry_run / "space", model_id, args.code)
        print(f"wrote {args.dry_run / 'model'} and {args.dry_run / 'space'}; nothing uploaded")
        return

    api = HfApi()
    api.create_repo(model_id, repo_type="model", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = build_model(Path(tmp) / "model", space_id, args.code)
        api.upload_folder(
            repo_id=model_id, folder_path=folder, repo_type="model", commit_message="Demo weights"
        )
    print(f"model: https://huggingface.co/{model_id}")
    if args.model_only:
        return

    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.add_space_variable(space_id, "SIGNS_MODEL_REPO", model_id)
    with tempfile.TemporaryDirectory() as tmp:
        folder = build_space(Path(tmp) / "space", model_id, args.code)
        api.upload_folder(
            repo_id=space_id, folder_path=folder, repo_type="space", commit_message="Demo app"
        )
    print(f"space: https://huggingface.co/spaces/{space_id}")


def build_model(folder: Path, space_id: str, code: str) -> Path:
    """The model repo: the bundle without its example images, plus a card."""
    shutil.copytree(BUNDLE, folder, ignore=shutil.ignore_patterns("examples"))
    (folder / "README.md").write_text(MODEL_CARD.format(space=space_id, code=code))
    return folder


def build_space(folder: Path, model_id: str, code: str) -> Path:
    """The Space: app, the signs package, examples, requirements and a card."""
    folder.mkdir(parents=True)
    shutil.copy2(ROOT / "app.py", folder / "app.py")
    shutil.copytree(
        ROOT / "src" / "signs", folder / "signs", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(BUNDLE / "examples", folder / "demo_bundle" / "examples")
    (folder / "requirements.txt").write_text(REQUIREMENTS)
    (folder / "README.md").write_text(
        SPACE_CARD.format(gradio=GRADIO_VERSION, model=model_id, code=code)
    )
    return folder


if __name__ == "__main__":
    main()
