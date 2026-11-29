| Model | Fitted on | T | ECE clean | ECE degraded | Clean: answered / error | Degraded: answered / error | Severity 5: answered / error |
|---|---|---|---|---|---|---|---|
| Small CNN | clean validation | 0.54 | 0.009 | 0.222 | 93.3% / 1.7% | 67.3% / 25.9% | 51.0% / 50.6% |
| Small CNN | damaged validation | 1.57 | 0.144 | 0.123 | 68.2% / 0.1% | 32.6% / 3.8% | 13.9% / 8.8% |
| Small CNN | clean + damaged validation | 1.31 | 0.094 | 0.106 | 80.1% / 0.3% | 41.8% / 7.5% | 20.2% / 17.2% |
| Small CNN | clean + damaged validation, tested family left out | 1.28 | 0.094 | 0.109 | 80.1% / 0.3% | 42.5% / 8.2% | 20.8% / 18.5% |
| Small CNN, trained on damage | clean validation | 0.49 | 0.006 | 0.056 | 86.5% / 1.0% | 63.0% / 4.2% | 43.2% / 8.1% |
| Small CNN, trained on damage | damaged validation | 0.69 | 0.035 | 0.038 | 79.0% / 0.3% | 53.1% / 1.5% | 32.9% / 3.0% |
| Small CNN, trained on damage | clean + damaged validation | 0.63 | 0.026 | 0.037 | 82.1% / 0.5% | 56.5% / 2.1% | 36.2% / 4.3% |
| Small CNN, trained on damage | clean + damaged validation, tested family left out | 0.63 | 0.026 | 0.038 | 82.1% / 0.5% | 56.9% / 2.2% | 36.5% / 4.5% |
| MobileNetV2 fine-tuned | clean validation | 1.45 | 0.010 | 0.110 | 47.7% / 0.5% | 21.5% / 3.9% | 9.8% / 7.4% |
| MobileNetV2 fine-tuned | damaged validation | 2.00 | 0.092 | 0.071 | 22.9% / 0.2% | 9.1% / 1.9% | 3.7% / 2.9% |
| MobileNetV2 fine-tuned | clean + damaged validation | 1.79 | 0.054 | 0.071 | 34.8% / 0.3% | 14.7% / 2.8% | 6.3% / 5.0% |
| MobileNetV2 fine-tuned | clean + damaged validation, tested family left out | 1.77 | 0.054 | 0.073 | 34.8% / 0.3% | 15.0% / 2.8% | 6.4% / 5.2% |
| MobileNetV2 fine-tuned, 128 px | clean validation | 1.09 | 0.014 | 0.118 | 92.2% / 1.8% | 58.7% / 11.5% | 35.5% / 20.8% |
| MobileNetV2 fine-tuned, 128 px | damaged validation | 1.74 | 0.034 | 0.046 | 77.7% / 0.3% | 38.1% / 2.2% | 16.8% / 4.3% |
| MobileNetV2 fine-tuned, 128 px | clean + damaged validation | 1.59 | 0.020 | 0.050 | 85.4% / 0.6% | 45.8% / 4.1% | 22.5% / 7.6% |
| MobileNetV2 fine-tuned, 128 px | clean + damaged validation, tested family left out | 1.58 | 0.020 | 0.054 | 85.4% / 0.6% | 46.3% / 4.3% | 22.9% / 8.0% |
