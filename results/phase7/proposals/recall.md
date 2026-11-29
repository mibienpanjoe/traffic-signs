# Sign proposals: colour, morphology, shape

A sign is found when a proposal overlaps it with IoU >= 0.5. Thresholds grid-searched on one training photo in every 4, best recall at most 80 proposals per photo (`tuning.csv`).

| | train | val |
|---|---|---|
| proposals per photo | 72.0 | 72.5 |
| seconds per photo | 1.67 | 1.68 |
| recall, all | 66.2% (450/680) | 71.5% (123/172) |
| recall, prohibitory | 73.8% (231/313) | 75.9% (63/83) |
| recall, danger | 67.5% (83/123) | 69.7% (23/33) |
| recall, mandatory | 77.7% (73/94) | 95.0% (19/20) |
| recall, other | 42.0% (63/150) | 50.0% (18/36) |
| recall, size <24 | 50.0% (38/76) | 88.9% (8/9) |
| recall, size 24-31 | 53.3% (80/150) | 65.8% (27/41) |
| recall, size 32-47 | 71.0% (171/241) | 66.7% (34/51) |
| recall, size 48-63 | 77.0% (87/113) | 71.9% (23/32) |
| recall, size 64+ | 74.0% (74/100) | 79.5% (31/39) |
