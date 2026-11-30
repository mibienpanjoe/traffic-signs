# Model card: traffic signs under degradation

The models the web demo loads, published as weights in the Hugging Face model repo [`mjoez26/traffic-signs-under-damage`](https://huggingface.co/mjoez26/traffic-signs-under-damage) and rebuilt by `uv run signs demo-bundle`. The numbers behind every statement are in the [README](README.md) and the [technical report](report/report.pdf).

## What they are

| File | Model | Trained on |
|---|---|---|
| `clean/model.pt` | Small CNN: three blocks of two 3 × 3 convolutions with batch normalisation, global average pooling, dropout 0.3, 43 outputs. 75,099 parameters, 0.31 MB | GTSRB training crops at 64 × 64, rotation ±15° and colour jitter (run `cnn_scratch-seed0`) |
| `adapted/model.pt` | The same network | The same crops, each with probability 0.5 put under one random degradation of the eight at a random severity 1 to 5 (run `cnn_degrade-seed0`) |
| `*/temperature.json` | One temperature per network and a confidence threshold for a 1% error target, both fitted on clean validation crops | — |
| `verifier.pkl` | HOG on 32 px crops + class-balanced linear SVM (C = 1), sign against background | Proposals on GTSDB training photos (0–599, without the validation blocks) |
| `proposals.json` | Colour and shape proposer thresholds (HSV value ≥ 0.06, saturation ≥ 0.30, shape score ≥ 0.70) | Grid-searched on GTSDB training photos, at most 80 boxes per photo |
| `detector.json` | Verifier score cut +0.85: best F1 on GTSDB validation photos | — |

## Intended use

Teaching and research on how image damage affects sign recognition: the demo, and as a baseline for robustness, calibration and restoration experiments. **Not for driving.** Nothing here has been tested on real driving footage, outside Germany, at night, in rain or snow, or for latency on a vehicle.

## Results (official test sets)

| | Clean network | Damage-trained network |
|---|---|---|
| GTSRB test accuracy, this seed | 95.1% | 95.0% |
| Test macro-F1, this seed | 91.0% | 90.3% |
| Mean accuracy over 8 degradations × 5 severities, this seed | 60.5% | 77.5% |
| Temperature *T* (clean fit) | 0.56 | 0.50 |

Over 3 seeds the clean network scores 95.3 ± 0.4% and the damage-trained one 94.5% clean and 76.7% under damage. The detector, with the clean network naming the boxes, reaches AP 0.614 for any sign on the 300 GTSDB test photos (prohibitory 0.746, danger 0.700, mandatory 0.579, other 0.315); 59.3% of the 361 test signs are found and named right.

## Limitations and risks

- **Damage breaks the detector first.** At the mildest sensor noise, JPEG or haze the share of signs named right falls from 59% to 25–34%, because the colour proposer misses them. White signs (end of restrictions) are rarely proposed at all.
- **The clean temperature is unsafe under damage.** With it, the clean network at its 1% threshold is wrong on about a quarter of the damaged images it answers. Fitting on mixed clean and damaged images brings this to 7.5%, still far above 1%.
- **Speed limits are the weak classes**: 30 ↔ 50, 80 → 50 and 20 → 70 are the most frequent mistakes, since the signs differ only by their digits.
- **76.7% under damage is in-distribution**: the damage-trained network is trained on the same eight degradation types and five severities it is tested on. With one family left out of training, blur and noise keep part of the gain and haze keeps none.
- **Damage is synthetic**: eight degradations applied one at a time, modelled on image formation. Real images mix them.
- **Data**: GTSRB and GTSDB come from German roads, mostly in daylight, from one camera setup. Other countries' signs and other cameras are out of distribution.
- `verifier.pkl` is a Python pickle: load it only from a source you trust.

## Data and licence

GTSRB (Stallkamp et al., 2012) and GTSDB (Houben et al., 2013), German Traffic Sign Recognition and Detection Benchmarks. Code and weights: Apache License 2.0.
