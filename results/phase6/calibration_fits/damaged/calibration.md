| Model | T | ECE clean (before → after) | ECE degraded (before → after) | AURC clean | AURC degraded | Clean: answered / error at threshold | Degraded: answered / error at threshold |
|---|---|---|---|---|---|---|---|
| Small CNN | 1.57 | 0.045 → 0.144 | 0.113 → 0.123 | 0.003 | 0.213 | 68.2% / 0.1% | 32.6% / 3.8% |
| Small CNN, trained on damage | 0.69 | 0.094 → 0.035 | 0.096 → 0.038 | 0.004 | 0.078 | 79.0% / 0.3% | 53.1% / 1.5% |
| MobileNetV2 fine-tuned | 2.00 | 0.052 → 0.092 | 0.208 → 0.071 | 0.026 | 0.240 | 22.9% / 0.2% | 9.1% / 1.9% |
| MobileNetV2 fine-tuned, 128 px | 1.74 | 0.017 → 0.034 | 0.134 → 0.046 | 0.004 | 0.169 | 77.7% / 0.3% | 38.1% / 2.2% |
