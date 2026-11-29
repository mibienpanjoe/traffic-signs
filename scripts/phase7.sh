#!/usr/bin/env bash
# Phase 7: find signs in full street photos (GTSDB), then name them.
set -euo pipefail

R=results/phase7

# Street photos and their boxes: 900 photos, about 1.2 GB once extracted.
uv run signs gtsdb-download
uv run signs gtsdb-explore --out "$R/gtsdb"

# Colour-and-shape proposals: tune on training photos, then recall on train and val.
uv run signs proposals --tune --splits train val --out "$R/proposals"
