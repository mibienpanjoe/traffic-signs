"""Web demo: damage a sign or a street photo, then see what the models make of it.

Run locally after `signs demo-bundle`:

    uv run --extra demo python app.py

On a Hugging Face Space the bundle is fetched from the model repo named in
SIGNS_MODEL_REPO (see `scripts/publish_hf.py`).
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

from signs import demo

BUNDLE = Path(os.environ.get("SIGNS_BUNDLE", "demo_bundle"))
MODEL_REPO = os.environ.get("SIGNS_MODEL_REPO")


def _bundle() -> Path:
    if (BUNDLE / "detector.json").is_file() or not MODEL_REPO:
        return BUNDLE
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_REPO))


FOLDER = _bundle()
MODELS = demo.Models.load(FOLDER)
# The Space ships its examples beside the app; the model repo holds only weights.
EXAMPLES = BUNDLE / "examples" if (BUNDLE / "examples").is_dir() else FOLDER / "examples"


def run_crop(image, name, severity, repair):
    if image is None:
        raise gr.Error("Upload a sign crop or pick an example.")
    damaged, restored = demo.damage_crop(image, name, int(severity), repair)
    shown = restored if restored is not None else damaged
    result = demo.explain(MODELS, shown)
    return (
        demo.enlarge(damaged),
        demo.enlarge(restored),
        result["clean"]["top"],
        result["clean"]["heatmap"],
        result["adapted"]["top"],
        result["adapted"]["heatmap"],
    )


def run_scene(image, name, severity, network):
    if image is None:
        raise gr.Error("Upload a street photo or pick an example.")
    pixels = demo.damage_scene(image, name, int(severity))
    picture, rows, n_proposals = demo.detect_scene(MODELS, pixels, network)
    note = (
        f"{n_proposals} colour-and-shape proposals, {len(rows)} kept by the "
        f"HOG + SVM verifier (score >= {MODELS.score_cut:+.2f})."
    )
    return picture, rows, note


def _examples(pattern: str) -> list[str]:
    return sorted(str(p) for p in EXAMPLES.glob(pattern)) if EXAMPLES.is_dir() else []


with gr.Blocks(title="Traffic signs under damage") as app:
    gr.Markdown(
        "# Traffic signs under damage\n"
        "German traffic signs (GTSRB, GTSDB) under blur, noise, low light, "
        "overexposure, low resolution, JPEG and dust haze. Severity 1 is mild, 5 severe."
    )
    with gr.Tab("Sign crop"):
        with gr.Row():
            with gr.Column(scale=1):
                crop_in = gr.Image(type="pil", label="Sign crop", height=220)
                crop_damage = gr.Dropdown(
                    demo.degradation_choices(), value="motion_blur", label="Degradation"
                )
                crop_severity = gr.Slider(0, 5, value=3, step=1, label="Severity")
                crop_repair = gr.Checkbox(label="Restore with the classical method first")
                crop_go = gr.Button("Classify", variant="primary")
                gr.Examples(_examples("crop_*.png"), inputs=crop_in)
            with gr.Column(scale=2):
                with gr.Row():
                    damaged_out = gr.Image(label="Damaged", height=200)
                    restored_out = gr.Image(label="Restored", height=200)
                with gr.Row():
                    clean_top = gr.Label(label=demo.NETWORK_TITLES["clean"], num_top_classes=3)
                    clean_cam = gr.Image(label="Where it looks (Grad-CAM)", height=200)
                with gr.Row():
                    adapted_top = gr.Label(label=demo.NETWORK_TITLES["adapted"], num_top_classes=3)
                    adapted_cam = gr.Image(label="Where it looks (Grad-CAM)", height=200)
        crop_go.click(
            run_crop,
            [crop_in, crop_damage, crop_severity, crop_repair],
            [damaged_out, restored_out, clean_top, clean_cam, adapted_top, adapted_cam],
        )
    with gr.Tab("Street photo"):
        with gr.Row():
            with gr.Column(scale=1):
                scene_in = gr.Image(type="pil", label="Street photo")
                scene_damage = gr.Dropdown(
                    demo.degradation_choices(), value=demo.NONE, label="Degradation"
                )
                scene_severity = gr.Slider(0, 5, value=0, step=1, label="Severity")
                scene_net = gr.Radio(
                    [(demo.NETWORK_TITLES[k], k) for k in demo.NETWORKS],
                    value="clean",
                    label="Classifier",
                )
                scene_go = gr.Button("Find signs", variant="primary")
                gr.Examples(_examples("scene_*.png"), inputs=scene_in)
            with gr.Column(scale=2):
                scene_out = gr.Image(label="Detections")
                scene_note = gr.Markdown()
                scene_rows = gr.Dataframe(
                    headers=["sign", "category", "verifier score", "probability"],
                    label="Signs found",
                )
        scene_go.click(
            run_scene,
            [scene_in, scene_damage, scene_severity, scene_net],
            [scene_out, scene_rows, scene_note],
        )


if __name__ == "__main__":
    app.launch()
