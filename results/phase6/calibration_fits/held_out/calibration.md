| Model | T | ECE clean (before → after) | ECE degraded (before → after) | AURC clean | AURC degraded | Clean: answered / error at threshold | Degraded: answered / error at threshold |
|---|---|---|---|---|---|---|---|
| Small CNN | 1.31 | 0.045 → 0.094 | 0.113 → 0.109 | 0.003 | 0.214 | 80.1% / 0.3% | 42.5% / 8.2% |
| Small CNN, trained on damage | 0.63 | 0.094 → 0.026 | 0.096 → 0.038 | 0.004 | 0.078 | 82.1% / 0.5% | 56.9% / 2.2% |
| MobileNetV2 fine-tuned | 1.79 | 0.052 → 0.054 | 0.208 → 0.073 | 0.025 | 0.239 | 34.8% / 0.3% | 15.0% / 2.8% |
| MobileNetV2 fine-tuned, 128 px | 1.59 | 0.017 → 0.020 | 0.134 → 0.054 | 0.004 | 0.169 | 85.4% / 0.6% | 46.3% / 4.3% |
