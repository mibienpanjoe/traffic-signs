#!/usr/bin/env bash
# Phase 6: what the models see, and when to trust them.
# Needs the runs of scripts/phase3.sh and scripts/phase5.sh. About 4 hours on a laptop CPU.
set -euo pipefail

R=results/phase6
WORKERS=${WORKERS:-2}

cnn=(runs/cnn_scratch-seed{0,1,2})
adapted=(runs/cnn_degrade-seed{0,1,2})
finetuned=(runs/mobilenet_finetune-seed{0,1,2})
finetuned_128=(runs/mobilenet_finetune_128-seed0)
hog=(runs/hog_svm-seed0)
join() { local IFS=,; echo "$*"; }

# Which frequencies each model relies on.
uv run signs frequency "${cnn[@]}" "${adapted[@]}" "${finetuned[@]}" "${finetuned_128[@]}" "${hog[@]}" \
    --workers "$WORKERS"
uv run signs frequency-summary \
    "Small CNN=$(join "${cnn[@]}")" \
    "Small CNN, trained on damage=$(join "${adapted[@]}")" \
    "MobileNetV2 fine-tuned=$(join "${finetuned[@]}")" \
    "MobileNetV2 fine-tuned, 128 px=$(join "${finetuned_128[@]}")" \
    "HOG + linear SVM=$(join "${hog[@]}")" \
    --out "$R/frequency"

# Where the networks look, clean and degraded (one seed each).
uv run signs gradcam runs/cnn_scratch-seed0 runs/cnn_degrade-seed0 \
    runs/mobilenet_finetune-seed0 runs/mobilenet_finetune_128-seed0 --out "$R/gradcam"

# Temperature scaling and selective prediction.
uv run signs calibrate "${cnn[@]}" "${adapted[@]}" "${finetuned[@]}" "${finetuned_128[@]}" \
    --workers "$WORKERS"
uv run signs calibration-summary \
    "Small CNN=$(join "${cnn[@]}")" \
    "Small CNN, trained on damage=$(join "${adapted[@]}")" \
    "MobileNetV2 fine-tuned=$(join "${finetuned[@]}")" \
    "MobileNetV2 fine-tuned, 128 px=$(join "${finetuned_128[@]}")" \
    --out "$R/calibration"

# The same, with T and the threshold fitted on damaged validation images too.
uv run signs calibrate "${cnn[@]}" "${adapted[@]}" "${finetuned[@]}" "${finetuned_128[@]}" \
    --fit-on clean damaged mixed held_out --workers "$WORKERS"
uv run signs calibration-summary \
    "Small CNN=$(join "${cnn[@]}")" \
    "Small CNN, trained on damage=$(join "${adapted[@]}")" \
    "MobileNetV2 fine-tuned=$(join "${finetuned[@]}")" \
    "MobileNetV2 fine-tuned, 128 px=$(join "${finetuned_128[@]}")" \
    --fit-on clean damaged mixed held_out --out "$R/calibration_fits"
