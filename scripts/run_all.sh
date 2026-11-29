#!/usr/bin/env bash
# Every result in README.md and report/, from an empty checkout.
# About 30 hours on a laptop CPU, and about 2 GB of downloads (GTSRB, GTSDB,
# ImageNet weights). Each step skips work already done, so a rerun after a
# stop picks up where it left off.
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync --extra demo
uv run signs download

# Validation split: GTSRB tracks, and how much a random frame split misleads.
uv run signs tracks --out results/track_structure.json
uv run signs experiment --config configs/mobilenet_frozen.yaml --seeds 0 1 2
uv run signs experiment --config configs/mobilenet_frozen_random_split.yaml --seeds 0 1 2
uv run signs table results/mobilenet_frozen.json results/mobilenet_frozen_random_split.json \
    --out results/split_comparison

bash scripts/phase3.sh   # models compared, input sizes        (~8 h)
uv run signs hog-figure  # results/figures/hog_examples.png
bash scripts/phase4.sh   # every model under damage            (~4 h)
bash scripts/phase5.sh   # restore or adapt                    (~8 h)
bash scripts/phase6.sh   # frequencies, Grad-CAM, calibration  (~4 h)
bash scripts/phase7.sh   # street photos, clean and damaged    (~3 h, 1.7 GB)

# What the local web demo loads.
uv run signs demo-bundle
