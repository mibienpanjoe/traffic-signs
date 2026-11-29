#!/usr/bin/env bash
# Phase 7: find signs in full street photos (GTSDB), then name them.
set -euo pipefail

R=results/phase7

# Street photos and their boxes: 900 photos, about 1.2 GB once extracted.
uv run signs gtsdb-download
uv run signs gtsdb-explore --out "$R/gtsdb"

# Colour-and-shape proposals: tune on training photos, then recall on train and val.
uv run signs proposals --tune --splits train val --out "$R/proposals"

# Verify proposals with HOG + linear SVM (fit on training photos, C chosen on
# validation), name them with the small CNN, score AP per category.
uv run signs verify --out "$R/detection"
uv run signs detect --classifier runs/cnn_scratch-seed0 --out "$R/detection"

# The detector on damaged test photos, 8 degradations at severities 1, 3 and 5.
# About 2 hours; resumes from the CSV if stopped. Fewer workers need less memory.
uv run signs detect-degraded --out "$R/robustness" --workers 4
