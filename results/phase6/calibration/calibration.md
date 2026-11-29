| Model | T | ECE clean (before → after) | ECE degraded (before → after) | AURC clean | AURC degraded | Clean: answered / error at threshold | Degraded: answered / error at threshold |
|---|---|---|---|---|---|---|---|
| Small CNN | 0.54 | 0.045 → 0.009 | 0.113 → 0.222 | 0.003 | 0.220 | 93.3% / 1.7% | 67.3% / 25.9% |
| Small CNN, trained on damage | 0.49 | 0.094 → 0.006 | 0.096 → 0.056 | 0.004 | 0.078 | 86.5% / 1.0% | 63.0% / 4.2% |
| MobileNetV2 fine-tuned | 1.45 | 0.052 → 0.010 | 0.208 → 0.110 | 0.025 | 0.239 | 47.7% / 0.5% | 21.5% / 3.9% |
| MobileNetV2 fine-tuned, 128 px | 1.09 | 0.017 → 0.014 | 0.134 → 0.118 | 0.004 | 0.169 | 92.2% / 1.8% | 58.7% / 11.5% |
