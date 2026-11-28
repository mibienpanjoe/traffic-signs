#!/usr/bin/env bash
# Phase 5: restore or adapt? Needs the small CNN runs of scripts/phase3.sh.
# About 6 hours on a laptop CPU.
set -euo pipefail

R=results/phase5
WORKERS=${WORKERS:-4}

# Adapt: the small CNN trained on damaged images, 3 seeds, and one run per held-out family.
uv run signs experiment --config configs/cnn_degrade.yaml --seeds 0 1 2 --results "$R"
for config in cnn_degrade_no_blur cnn_degrade_no_noise cnn_degrade_no_haze; do
    uv run signs experiment --config "configs/$config.yaml" --seeds 0 --results "$R"
done

plain=(runs/cnn_scratch-seed{0,1,2})
adapted=(runs/cnn_degrade-seed{0,1,2})
held_out=(runs/cnn_degrade_no_blur-seed0 runs/cnn_degrade_no_noise-seed0 runs/cnn_degrade_no_haze-seed0)

# Score every run on degraded images, then the plain and adapted ones on restored images.
uv run signs benchmark "${plain[@]}" "${adapted[@]}" "${held_out[@]}" --workers "$WORKERS"
uv run signs benchmark "${plain[@]}" "${adapted[@]}" --restore --workers "$WORKERS"

# How close restoration brings the images to the clean ones, without any model.
uv run signs restoration-quality --images 500 --out "$R/restoration_quality.csv"

join() { local IFS=,; echo "$*"; }
restored() { local out=(); for run in "$@"; do out+=("$run/robustness_restored.csv"); done; join "${out[@]}"; }

# The four strategies.
uv run signs robustness \
    "nothing=$(join "${plain[@]}")" \
    "restore=$(restored "${plain[@]}")" \
    "adapt=$(join "${adapted[@]}")" \
    "adapt + restore=$(restored "${adapted[@]}")" \
    --out "$R/strategies"

# Generalization: trained without a family, tested on it.
uv run signs robustness \
    "not trained on damage=$(join "${plain[@]}")" \
    "trained on all damage=$(join "${adapted[@]}")" \
    "trained without blur=runs/cnn_degrade_no_blur-seed0" \
    "trained without noise=runs/cnn_degrade_no_noise-seed0" \
    "trained without haze=runs/cnn_degrade_no_haze-seed0" \
    --out "$R/held_out"

uv run signs degrade --restore

# Does a higher PSNR after restoration mean a better answer?
uv run signs restoration-gain \
    --quality "$R/restoration_quality.csv" \
    --strategies "$R/strategies/robustness.csv" \
    --out "$R/restoration_gain"
