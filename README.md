<h1 align="center">Traffic signs under degradation</h1>

<p align="center"><strong>Find and name traffic signs in street photos, then measure what blur, noise, low light, JPEG and haze break.</strong></p>

<p align="center">Classical detection and small CNNs on GTSDB and GTSRB, with restoration, damage training, calibration and Grad-CAM. CPU only.</p>

<p align="center">
  <a href="report/report.pdf">Report (PDF)</a> · <a href="#web-demo">Demo</a> · <a href="#setup">Setup</a> · <a href="MODEL_CARD.md">Model card</a> · <a href="GUIDE.md">Study notes</a>
</p>

<p align="center">
  <a href="https://github.com/mibienpanjoe/traffic-signs-under-degradation/actions/workflows/ci.yml"><img alt="CI status on main" src="https://img.shields.io/github/actions/workflow/status/mibienpanjoe/traffic-signs-under-degradation/ci.yml?branch=main&style=flat-square&label=CI"></a>
</p>

<p align="center">
  <img alt="The local web demo finds and names two 50 km/h signs in a GTSDB street photo" src="docs/screenshots/demo_street_photo.png" width="820">
</p>

A camera on a car or a small robot sees a street. This project finds the traffic signs in the photo, names each one, and says how sure it is: the label a driver-assist demo turns into an action (stop, yield, a speed limit). Then it asks what happens when the picture is bad: blurred, noisy, dark, overexposed, low-resolution, JPEG-compressed or hazy.

## Key findings

All on the official test sets; three seeds where a ± or a mean is given. Each links to its section below.

- **A 75k-parameter CNN beats MobileNetV2 at 64 px**: 95.3% against 86.6% fine-tuned, 30 times smaller and twice as fast on a CPU ([comparing models](#comparing-models)).
- **Clean accuracy does not rank robustness.** Two networks tied at 95% clean differ by 32 points under dust haze; HOG + linear SVM, weaker clean (91.2%), is on par with the best under damage: 65.6% against 64.6% for MobileNetV2 at 128 px, single runs ([under degradation](#under-degradation)).
- **Training on damage beats restoring the image** on the damage types it was trained on: 76.7% against 60.6% (63.8% with classical restoration given the exact damage), for 0.8 points clean. Left out of training, blur and noise keep part of the gain and haze keeps none. Restoration only pays where it inverts the physics, and PSNR gain barely predicts accuracy gain (Spearman ρ = 0.16) ([restore or adapt](#restore-or-adapt)).
- **Confidence fitted on clean images is unsafe under damage**: at a 1% risk target the small CNN is wrong on 25.9% of the damaged images it answers. Fitting on mixed clean and damaged images cuts that to 7.5%, even for damage left out of the fit ([when to trust them](#what-the-models-see-and-when-to-trust-them)).
- **In street photos, finding the sign fails first.** The classical detector reaches AP 0.614 on GTSDB; the classifier loses 4 of 218 boxes it gets, while at the mildest noise, JPEG or haze the share of signs named right falls from 59% to 25–34%, mostly because the colour proposer no longer finds them ([finding signs](#finding-signs-in-street-photos)).
- **Random frame splits lie by 18 points**: GTSRB frames come in tracks of 30, so validation must hold out whole tracks ([validation split](#validation-split)).

The full write-up is the 7-page [technical report](report/report.pdf), built from [report/report.tex](report/report.tex); CI compiles the source on every change and keeps the PDF as a run artifact, and the committed copy is refreshed by hand.

## What is in it

- **Naming a sign** (GTSRB, 43 classes, signs already cropped): MobileNetV2 pretrained on ImageNet, frozen or fine-tuned; a small network trained from scratch; and HOG features with a linear SVM. Then their accuracy and calibration under eight kinds of damage, whether classical restoration or training on damage helps more, what the networks look at, and when to trust them.
- **Finding signs in a street photo** (GTSDB, 900 photos of 1360 × 800 px): a classical detector (colour and shape proposals, a HOG + SVM verifier) feeding the best classifier, scored by average precision per sign category, clean and damaged, stage by stage.
- **A local web demo** puts both together: damage a sign or a street photo and watch each model answer. Its weights are on Hugging Face, so it runs without training ([web demo](#web-demo)).

Every result reruns with one script, [`scripts/run_all.sh`](scripts/run_all.sh) (about 30 hours on a laptop CPU). The study notes, with the libraries and the training concepts, are in [GUIDE.md](GUIDE.md).

## Results

### Validation split

Frozen MobileNetV2 (only the last layer trained), 64×64 input, 5 epochs on CPU, 3 seeds. Mean ± standard deviation over seeds, in percent:

| Configuration | Split | Seeds | Val accuracy | Test accuracy | Test macro-F1 | Val − test |
|---|---|---|---|---|---|---|
| mobilenet_frozen | track | 3 | 44.0 ± 0.7 | 45.5 ± 1.1 | 35.4 ± 1.1 | -1.5 ± 0.8 |
| mobilenet_frozen_random_split | random | 3 | 64.3 ± 0.6 | 46.3 ± 0.7 | 36.5 ± 0.8 | 17.9 ± 0.3 |

**Validation must hold out whole tracks.** Each physical sign is a track of 30 near-identical video frames. With the old random frame split, validation accuracy is 18 points above test accuracy. Validation then scores signs the model already trained on, from a frame further along the road. With whole tracks held out, validation is within 2 points of test. Test accuracy barely moves (45.5 vs 46.3), so the random split did not train a different model, it misreported it. Track structure evidence: [`results/track_structure.json`](results/track_structure.json).

**This baseline is weak, and accuracy hides how weak.** Test accuracy is 45.5%, but macro-F1 is 35.4%: many of the rare classes do much worse than the common ones. Pedestrians is never recognized (recall 0 in all 3 seeds), and End of no passing, Ice or snow and Curve right stay under 5%. Yield, No entry and Priority road, which have distinctive shapes, reach 80–85%.

**The mistakes are the expected ones.** The most frequent confusions, averaged over seeds, are Speed limit 120 → 80 (30% of 120 signs), 30 → 50 (29%), Ahead only → Keep right (24%) and 50 → 70 (18%). Speed limits share a red ring and differ only in their digits, which at 64×64 through a frozen ImageNet trunk is little detail.

### Comparing models

Four models at 64×64, all on the track split, scored on the official test set. Latency is the median time to classify one image, end to end, on one CPU thread.

| Model | Seeds | Test accuracy | Test macro-F1 | Parameters | File (MB) | CPU latency (ms/image) | Training (min) |
|---|---|---|---|---|---|---|---|
| MobileNetV2, frozen (cosine schedule) | 3 | 46.5 ± 0.3 | 36.6 ± 0.1 | 2,278,955 | 9.34 | 5.1 | 8 |
| MobileNetV2, fine-tuned | 3 | 86.6 ± 0.3 | 81.1 ± 0.9 | 2,278,955 | 9.34 | 4.8 | 23 |
| Small CNN from scratch | 3 | 95.3 ± 0.4 | 92.1 ± 1.1 | 75,099 | 0.31 | 2.0 | 20 |
| HOG + linear SVM | 1 | 91.2 | 90.1 | 75,895 | 0.61 | 1.0 | 5 |

**At 64×64, a small network trained from scratch wins.** It is 30 times smaller than MobileNetV2, more than twice as fast on a CPU, and 9 points more accurate than the fine-tuned MobileNetV2. Pedestrians, never recognized by the frozen model, is still the weakest class of the fine-tuned one (recall 15% on seed 0).

**Hand-made features are a strong baseline.** HOG, the histogram of edge directions in 8×8 cells, with a linear SVM reaches 91.2% in 5 minutes of CPU, with no network at all. What HOG sees: [`results/figures/hog_examples.png`](results/figures/hog_examples.png).

**Training the pretrained layers is what matters, not the schedule.** A cosine learning-rate schedule moves the frozen model from 45.5% to 46.5%. Training the convolutional layers as well, at a tenth of the learning rate, takes it to 86.6%. The validation curves: [`results/phase3/validation_curves.png`](results/phase3/validation_curves.png).

**MobileNetV2 wants larger images; the small CNN, with the same 15 epochs, does not get there.** Test accuracy in percent; 64×64 is the mean of 3 seeds, 96×96 and 128×128 are one seed each:

| Model | 64×64 | 96×96 | 128×128 |
|---|---|---|---|
| MobileNetV2, frozen | 46.5 | 58.7 | 64.7 |
| MobileNetV2, fine-tuned | 86.6 | 94.2 | 95.1 |
| Small CNN from scratch | 95.3 | 86.9 | 69.3 |

Fine-tuned at 128×128, MobileNetV2 matches the small CNN at 64×64 (95.1%), for four times the pixels, 30 times the parameters and four times the training time. The small CNN's drop at larger sizes is undertraining, not a limit of the size: at 96×96 it was still improving at epoch 15, with training accuracy at 87% against 96% at 64×64. Full table: [`results/phase3/input_size.md`](results/phase3/input_size.md).

**The hard classes are still the speed limits.** Most of the frequent mistakes are between speed limits (30 ↔ 50 and 80 → 50 for MobileNetV2 and HOG, 20 → 70 for the small CNN), which share a red ring and differ by their digits.

### Under degradation

Each model, unchanged, scored on the test set after eight kinds of damage modelled on image formation, at 5 severities: [`results/figures/degradations.png`](results/figures/degradations.png) shows one sign under all of them. Test accuracy in percent, clean and averaged over severities 1 to 5. The three 64×64 networks are the mean of 3 seeds; MobileNetV2 at 128×128 and HOG + SVM are one run each:

| Model | Clean | Motion blur | Defocus blur | Sensor noise | Low light | Overexposure | Low resolution | JPEG | Dust haze | Mean degraded |
|---|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 frozen | 46.5 | 28.5 | 28.5 | 24.5 | 16.0 | 44.8 | 28.0 | 26.6 | 22.7 | 27.4 |
| MobileNetV2 fine-tuned | 86.6 | 60.7 | 60.7 | 49.3 | 31.5 | 82.2 | 58.7 | 50.8 | 51.1 | 55.6 |
| MobileNetV2 fine-tuned, 128×128 | 95.1 | 73.2 | 70.7 | 53.1 | 33.1 | 91.2 | 66.5 | 58.7 | 70.3 | 64.6 |
| Small CNN | 95.3 | 66.5 | 64.1 | 60.5 | 36.9 | 90.7 | 63.7 | 63.8 | 38.7 | 60.6 |
| HOG + linear SVM | 91.2 | 64.3 | 67.0 | 56.3 | 37.7 | 87.3 | 63.1 | 68.4 | 80.8 | 65.6 |

Figures: [heatmap](results/phase4/robustness_heatmap.png), [accuracy against severity](results/phase4/robustness_accuracy.png), [calibration error against severity](results/phase4/robustness_ece.png). Every number: [`results/phase4/robustness.csv`](results/phase4/robustness.csv).

**Clean accuracy does not rank robustness.** The small CNN and MobileNetV2 at 128×128 tie on clean images (95%), yet differ by 32 points under dust haze. HOG + SVM, the weakest of the three on clean images, is on par with the best under damage: 65.6% against 64.6% for MobileNetV2 at 128×128, best by a point in single runs.

**Dust haze separates the models by design, not by chance.** Haze multiplies the sign's contrast by the transmission t and adds a uniform airlight. HOG normalizes each block of gradient histograms, so a lower contrast and a constant offset change its features very little: it keeps 71% at the strongest haze. The small CNN has no such normalization, and its training only varied contrast by ±30%: it falls to 36% at medium haze and 12% at the strongest.

**Low light is the hardest for every model** (31–38% on average for the trained ones), and **overexposure the easiest** (at most 5 points lost). A likely reason: many GTSRB photos are already dark, so less light leaves few, noisy photons on the sign, while more light first restores contrast before anything clips.

**Mild noise already costs a lot.** At the lightest sensor noise, 400 photons at full white, accuracy drops by 14 to 25 points. The small CNN holds up best (78%).

**More pixels help MobileNetV2 under damage too.** At 128×128 it beats its 64×64 version on every degradation, by 9 points on average and 19 under haze.

**Accuracy falls faster than confidence.** The fine-tuned MobileNetV2 is the most overconfident: at medium low light it is right 30% of the time while its mean confidence is 60% (ECE 0.30). The small CNN stays calibrated under blur, JPEG and moderate noise (ECE ≤ 0.07 up to severity 3), but not under haze, where it is 62% confident and 36% right. The frozen MobileNetV2 keeps a low ECE only because it was never confident.

### Restore or adapt

Two answers to damage, tried on the small CNN: repair each image with a classical method before classifying it (*restore*: Wiener deconvolution, non-local means, CLAHE, inverse exposure, unsharp masking, a bilateral filter, dark channel dehazing; [`results/figures/restorations.png`](results/figures/restorations.png)), or train on images where half are randomly damaged (*adapt*). The restoration is told the exact degradation, severity and blur kernel, so it is the best case for restoring. Test accuracy in percent, mean of 3 seeds, averaged over severities 1 to 5:

| Strategy | Clean | Motion blur | Defocus blur | Sensor noise | Low light | Overexposure | Low resolution | JPEG | Dust haze | Mean degraded |
|---|---|---|---|---|---|---|---|---|---|---|
| Nothing | 95.3 | 66.5 | 64.1 | 60.5 | 36.9 | 90.7 | 63.7 | 63.8 | 38.7 | 60.6 |
| Restore | 95.3 | 80.9 | 76.1 | 70.8 | 37.3 | 89.9 | 68.7 | 59.7 | 26.6 | 63.8 |
| Adapt | 94.5 | 76.5 | 80.7 | 79.2 | 58.5 | 90.7 | 74.4 | 74.9 | 78.7 | 76.7 |
| Adapt + restore | 94.5 | 84.4 | 84.0 | 76.0 | 44.9 | 90.3 | 75.6 | 71.2 | 55.7 | 72.7 |

Figures: [accuracy against severity](results/phase5/strategies/robustness_accuracy.png), [calibration error](results/phase5/strategies/robustness_ece.png), [PSNR gain against accuracy gain](results/phase5/restoration_gain.png). Every number: [`results/phase5/strategies/robustness.csv`](results/phase5/strategies/robustness.csv), [`results/phase5/restoration_gain.csv`](results/phase5/restoration_gain.csv).

**Training on damage wins overall** on the damage types it was trained on: 76.7% against 60.6%, for 0.8 points lost on clean images. It gains most where the plain model was weakest: +40 points under haze and +22 in low light.

**Restoration helps only where it inverts the physics.** With the exact kernel, Wiener deconvolution adds 12 to 14 points under blur, and non-local means 10 under noise. Restore and adapt then add up: under blur, *adapt + restore* is the best of the four (84%).

**Elsewhere restoration hurts.** For the plain model it costs points under haze and JPEG; for the model trained on damage it costs points under every degradation except blur and low resolution, including 3 points under noise and 14 in low light. Dark channel dehazing raises PSNR by about 2 dB yet costs the plain model 12 points, and makes it more overconfident (ECE 0.22 → 0.45). On a sign crop the brightest pixels belong to the sign, not to the haze, so the airlight estimate is wrong and the dehazed sign turns orange: the red ring, a cue the classifier relies on, is lost. The bilateral filter smooths away detail along with block edges (−4 points), and CLAHE on dark images amplifies the noise left behind.

**A cleaner image is not a better answer.** Over the 40 degradation × severity pairs, PSNR gain and accuracy gain barely rank together (Spearman ρ = 0.16; 0.34 for SSIM). Inverse exposure gains 16 to 19 dB and no accuracy, because overexposure barely hurt the model in the first place.

**Training on damage carries over, partly, to families it never saw.** The last three rows each left one family out of training (one seed each); the first two are the 3-seed results from the table above:

| Trained on | Blur (motion / defocus) | Sensor noise / low light | Dust haze | Mean degraded |
|---|---|---|---|---|
| No damage | 66.5 / 64.1 | 60.5 / 36.9 | 38.7 | 60.6 |
| All damage | 76.5 / 80.7 | 79.2 / 58.5 | 78.7 | 76.7 |
| All but blur | 70.6 / 77.4 | 79.8 / 59.4 | 81.1 | 75.8 |
| All but noise | 76.9 / 80.6 | 66.4 / 42.9 | 79.4 | 73.0 |
| All but haze | 76.1 / 80.0 | 79.1 / 58.8 | 35.1 | 70.8 |

Left out of training, defocus keeps 80% of its gain, motion blur 40% and the noise family about 30%: the other damage, such as low resolution for defocus, teaches part of the same invariance. Haze keeps none of it: nothing else in training lowers contrast and lifts the black level the way haze does. Every number: [`results/phase5/held_out/robustness.csv`](results/phase5/held_out/robustness.csv).

**Training on damage makes the model underconfident on clean images**: 94.5% right with a mean confidence of 85% (ECE 0.09, against 0.05 for the plain model).

### What the models see, and when to trust them

**Frequencies.** Each test image is resized to the model's input size and filtered in the Fourier domain: a low-pass keeps only the coarse shape and colour below a cutoff, a high-pass only the edges and fine detail above it. Cutoffs are fractions of the Nyquist frequency. Test accuracy in percent (mean of 3 seeds; 1 seed for the 128 px model and HOG):

| Model | Unfiltered | Low 0.1 | Low 0.2 | Low 0.3 | High 0.1 | High 0.2 | High 0.3 | High 0.5 |
|---|---|---|---|---|---|---|---|---|
| Small CNN | 95.3 | 25.6 | 81.8 | 91.6 | 77.5 | 44.0 | 32.0 | 20.2 |
| Small CNN, trained on damage | 94.5 | 61.0 | 88.7 | 92.8 | 77.9 | 50.5 | 38.2 | 22.8 |
| MobileNetV2 fine-tuned | 86.6 | 34.8 | 69.1 | 80.3 | 66.2 | 39.9 | 31.7 | 23.9 |
| MobileNetV2 fine-tuned, 128 px | 95.1 | 83.2 | 93.7 | 94.5 | 68.3 | 48.9 | 34.8 | 22.2 |
| HOG + linear SVM | 91.2 | 38.4 | 79.9 | 88.8 | 87.4 | 82.2 | 77.7 | 64.2 |

Every network reads signs from the lower third of the spectrum: with only frequencies below 0.3 of Nyquist they keep most of their accuracy, and with only those above 0.2 they lose half of it. HOG is the opposite: it describes gradient directions, normalised per cell, so it still reads 64% of signs from the top half of the spectrum alone. Training on damage moves the small CNN further towards coarse shape (61% against 26% with only frequencies below 0.1), which is why blur, low resolution and JPEG, which remove fine detail first, hurt it less. At 128 px MobileNetV2 keeps 83% with only frequencies below 0.1 of its Nyquist; its input holds twice the detail, so that is the same picture the 64 px models see at 0.2, where they score 69 to 89%. Figures: [curves](results/phase6/frequency/frequency.png), [filtered examples](results/phase6/frequency/frequency_examples.png).

**Where the networks look.** Grad-CAM heatmaps of the true class on 500 test images, clean and at severity 3 (seed 0 of each model). *Similarity* is the cosine between each image's degraded and clean heatmaps, averaged over the eight degradations; *centre* is the share of the heatmap inside the sign's interior, where the digits and pictograms are (28% for a uniform map):

| Model | Accuracy, degraded | Similarity to clean | Centre, clean → degraded |
|---|---|---|---|
| Small CNN | 62.1 | 0.78 | 80% → 69% |
| Small CNN, trained on damage | 81.0 | 0.91 | 82% → 79% |
| MobileNetV2 fine-tuned | 55.6 | 0.57 | 42% → 41% |
| MobileNetV2 fine-tuned, 128 px | 66.4 | 0.53 | 35% → 37% |

The small CNN looks at the inside of the sign and, on speed limits, mostly at the first digit: in its typical mistakes, 20 → 70 and 70 → 30, the heatmap sits on that digit ([gallery](results/phase6/gradcam/cnn_scratch-seed0/gradcam_gallery.png)). Damage pulls its attention off the sign, most under haze (similarity 0.54, centre 80% → 50%) and in low light (0.60), the two conditions where it fails most. The model trained on damage keeps looking at the same place (0.91), and its accuracy follows. MobileNetV2's heatmaps come from a 4×4 map at 64 px (8×8 at 128 px), so they are coarse and spread over the ring and the background; their similarity drops to about 0.45–0.56 under every degradation except overexposure (0.74–0.76), the one the model survives, so it ranks the damage only roughly ([damaged examples](results/phase6/gradcam/mobilenet_finetune_128-seed0/gradcam_degraded.png)). Every number: `results/phase6/gradcam/<run>/attention.csv`.

**Calibration and abstaining.** One temperature *T* per network is fitted on clean validation images; it rescales the confidence and keeps every answer. A confidence threshold is then chosen on clean validation so that at most 1% of the answers given are wrong, and the model abstains below it. Test results, mean of 3 seeds (1 for 128 px); *degraded* pools the eight degradations at severities 1, 3 and 5:

| Model | T | ECE clean (before → after) | ECE degraded (before → after) | Clean: answered / error | Degraded: answered / error |
|---|---|---|---|---|---|
| Small CNN | 0.54 | 0.045 → 0.009 | 0.113 → 0.222 | 93.3% / 1.7% | 67.3% / 25.9% |
| Small CNN, trained on damage | 0.49 | 0.094 → 0.006 | 0.096 → 0.056 | 86.5% / 1.0% | 63.0% / 4.2% |
| MobileNetV2 fine-tuned | 1.45 | 0.052 → 0.010 | 0.208 → 0.110 | 47.7% / 0.5% | 21.5% / 3.9% |
| MobileNetV2 fine-tuned, 128 px | 1.09 | 0.017 → 0.014 | 0.134 → 0.118 | 92.2% / 1.8% | 58.7% / 11.5% |

**A temperature fitted on clean images is not safe under damage.** The small CNN is underconfident on clean images (*T* < 1 sharpens it), and that same sharpening doubles its calibration error on damaged ones (0.11 → 0.22). Its 1% threshold, applied to damaged images, still answers two thirds of them and is wrong on a quarter of those. MobileNetV2 is overconfident (*T* > 1), so softening it helps everywhere. The threshold, chosen on clean validation, already misses 1% on the clean test set for the small CNN (1.7%) and the 128 px MobileNetV2 (1.8%); only the model trained on damage (1.0%) and the 64 px MobileNetV2 (0.5%) stay within it. Under damage no model keeps it. Fine-tuned MobileNetV2 at 64 px comes closest, wrong on 3.9% of the damaged images it answers, but it answers only 21.5% of them. The model trained on damage has a similar risk (4.2%) at about three times that coverage (63%, against 67% for the plain small CNN) ([reliability diagrams](results/phase6/calibration/reliability.png), [risk against coverage](results/phase6/calibration/risk_coverage.png), [ECE by severity](results/phase6/calibration/ece_by_severity.png)). Every number: [`results/phase6/calibration/conditions.csv`](results/phase6/calibration/conditions.csv).

**Fitting on damaged images instead.** The same temperature and 1% threshold, fitted on other validation images (`signs calibrate --fit-on`): *damaged* puts each validation image under one random degradation at severity 1 to 5; *mixed* uses the clean and damaged sets together; *held out* is mixed without the validation images of the family being tested, so the fit has never seen that damage. Same test images as above, mean of 3 seeds (1 for 128 px):

| Model | Fitted on | T | ECE degraded | Clean: answered / error | Degraded: answered / error | Severity 5: answered / error |
|---|---|---|---|---|---|---|
| Small CNN | clean | 0.54 | 0.222 | 93.3% / 1.7% | 67.3% / 25.9% | 51.0% / 50.6% |
| | damaged | 1.57 | 0.123 | 68.2% / 0.1% | 32.6% / 3.8% | 13.9% / 8.8% |
| | mixed | 1.31 | 0.106 | 80.1% / 0.3% | 41.8% / 7.5% | 20.2% / 17.2% |
| | held out | 1.28 | 0.109 | 80.1% / 0.3% | 42.5% / 8.2% | 20.8% / 18.5% |
| Small CNN, trained on damage | clean | 0.49 | 0.056 | 86.5% / 1.0% | 63.0% / 4.2% | 43.2% / 8.1% |
| | damaged | 0.69 | 0.038 | 79.0% / 0.3% | 53.1% / 1.5% | 32.9% / 3.0% |
| | mixed | 0.63 | 0.037 | 82.1% / 0.5% | 56.5% / 2.1% | 36.2% / 4.3% |
| | held out | 0.63 | 0.038 | 82.1% / 0.5% | 56.9% / 2.2% | 36.5% / 4.5% |
| MobileNetV2 fine-tuned | clean | 1.45 | 0.110 | 47.7% / 0.5% | 21.5% / 3.9% | 9.8% / 7.4% |
| | damaged | 2.00 | 0.071 | 22.9% / 0.2% | 9.1% / 1.9% | 3.7% / 2.9% |
| | mixed | 1.79 | 0.071 | 34.8% / 0.3% | 14.7% / 2.8% | 6.3% / 5.0% |
| | held out | 1.77 | 0.073 | 34.8% / 0.3% | 15.0% / 2.8% | 6.4% / 5.2% |
| MobileNetV2 fine-tuned, 128 px | clean | 1.09 | 0.118 | 92.2% / 1.8% | 58.7% / 11.5% | 35.5% / 20.8% |
| | damaged | 1.74 | 0.046 | 77.7% / 0.3% | 38.1% / 2.2% | 16.8% / 4.3% |
| | mixed | 1.59 | 0.050 | 85.4% / 0.6% | 45.8% / 4.1% | 22.5% / 7.6% |
| | held out | 1.58 | 0.054 | 85.4% / 0.6% | 46.3% / 4.3% | 22.9% / 8.0% |

**Fitting on damage makes abstaining far safer, at a price in coverage.** For the plain small CNN, the error among answered damaged images falls from 25.9% to 7.5% with the mixed fit, and to 3.8% fitted on damage alone, but it then answers a third of the damaged images and 68% of the clean ones instead of 93%. The mixed fit is the middle ground: on clean images it stays within the 1% target for every model, and it costs 4 to 13 points of clean coverage.

**The fit carries over to damage it never saw.** Leaving the tested family out of the fit changes almost nothing (7.5% → 8.2% error for the small CNN, 2.1% → 2.2% for the model trained on damage). What the fit learns is that damaged images make the model less reliable in general, not something about one family. The exception is haze, the family least like the others: for the small CNN its error goes from 21.2% to 25.0% when haze is left out.

**Still, no fit keeps 1% under damage**, and none comes close at severity 5. A single temperature cannot tell a clean image from a damaged one, so it must trade one for the other. The best trade is the model trained on damage with the mixed fit: wrong on 2.1% of the damaged images it answers while answering 56.5% of them, and 82% of clean images at 0.5% error ([comparison figure](results/phase6/calibration_fits/fit_comparison.png); every number: [`results/phase6/calibration_fits/`](results/phase6/calibration_fits/)).

### Finding signs in street photos

Everything above starts from a crop with the sign already found. Phase 7 finds it first, in the 900 street photos of the German Traffic Sign Detection Benchmark (GTSDB, 1360 × 800 px, signs 17 to 129 px). Photos 0–599 train and 600–899 test, as in the benchmark; validation takes whole blocks of 20 consecutive training photos, since 7% of neighbouring photos show nearly the same place, and draws blocks so validation has its share of photos without signs ([split and sizes](results/phase7/gtsdb/summary.md)).

The detector is classical up to the last step:

1. **Proposals** from colour, morphology and shape: HSV masks for sign red, blue and yellow, closing and hole filling, then each blob's convex hull compared with a disc, triangles, an octagon and a diamond. Thresholds grid-searched on training photos: 72 boxes per photo, and 66% of training signs (72% of validation) overlapped by one at IoU ≥ 0.5 ([recall by category and size](results/phase7/proposals/recall.md)).
2. **Verifier**: HOG + linear SVM on 32 px crops, sign against background, trained on training photos; C chosen by validation AP.
3. **Name**: the kept box, cut with the GTSRB border, goes to the small CNN.

| GTSDB test, 300 photos | signs | AP | best F1 |
|---|---|---|---|
| any sign | 361 | 0.614 | 0.691 |
| prohibitory | 161 | 0.746 | 0.816 |
| danger | 63 | 0.700 | 0.735 |
| mandatory | 49 | 0.579 | 0.626 |
| other | 88 | 0.315 | 0.437 |

**The proposer is the bottleneck.** Of the 361 test signs, 68.7% are proposed, 60.4% survive the verifier at the cut chosen on validation, and 59.3% are named right: the classifier loses only 4 of 218 boxes it is given. "Other" (priority road, yield, stop, white end-of signs) scores lowest because white end-of signs have no colour for the proposer to find ([precision–recall](results/phase7/detection/pr_test.png), [detections on test photos](results/phase7/detection/scenes_test.png), [stage table](results/phase7/detection/detection_test.md)).

**Under damage, the detector breaks long before the classifier would.** Whole test photos get the Phase 4 degradations, with blur sized to a 49 px reference crop so a median sign gets the same damage as a GTSRB crop at that severity. At severity 1, sensor noise, JPEG and dust haze already cut the signs named right from 59% to 33%, 34% and 25%, keeping 42–57% of the clean count, while the same damage on crops keeps 75–89% of the small CNN's accuracy. Noise and JPEG's colour subsampling scatter the colour masks; haze washes out the saturation the masks rely on. Overexposure is the exception: 48% are still named right at severity 5. The classifier trained on damage, given the same boxes, adds at most 4 points (defocus severity 3, 28.5% → 32.7%), since few of the lost signs ever reach it ([stages under each degradation](results/phase7/robustness/detection_degraded.png); every number: [`results/phase7/robustness/detection_degraded.md`](results/phase7/robustness/detection_degraded.md)).

Reproduce (or run everything at once with `bash scripts/run_all.sh`):

```bash
bash scripts/phase3.sh   # about 8 hours on a laptop CPU
bash scripts/phase4.sh   # about 4 hours
bash scripts/phase5.sh   # about 8 hours
bash scripts/phase6.sh   # about 4 hours
bash scripts/phase7.sh   # about 3 hours, downloads 1.7 GB
uv run signs tracks --out results/track_structure.json
uv run signs experiment --config configs/mobilenet_frozen.yaml --seeds 0 1 2
uv run signs experiment --config configs/mobilenet_frozen_random_split.yaml --seeds 0 1 2
uv run signs table results/mobilenet_frozen.json results/mobilenet_frozen_random_split.json \
    --out results/split_comparison
```

## Layout

| Path | Role |
|---|---|
| `src/signs/cli.py` | The `signs` command: `download`, `explore`, `tracks`, `train`, `eval`, `predict`, `experiment`, `table`, `hog-figure`, `profile`, `curves`, `degrade`, `benchmark`, `robustness`, `restoration-quality`, `restoration-gain`, `frequency`, `frequency-summary`, `gradcam`, `calibrate`, `calibration-summary`, `gtsdb-download`, `gtsdb-explore`, `proposals`, `verify`, `detect`, `detect-degraded`, `demo-bundle` |
| `src/signs/config.py` | One config object, read from YAML, with `--set key=value` overrides |
| `src/signs/data/` | Download, load, split, augment, degrade, restore, and batch the photos |
| `src/signs/models/` | MobileNetV2, a small CNN, and HOG features with a linear SVM, built from their config name |
| `src/signs/training/` | Training loop and seeding |
| `src/signs/evaluate.py` | Validation and test scores, per-class report, confused pairs, confusion matrix |
| `src/signs/analysis/metrics.py` | Accuracy, macro-F1, calibration error, per-class scores, most-confused pairs |
| `src/signs/analysis/robustness.py` | Scores under every degradation and severity, and their summary across models |
| `src/signs/analysis/frequency.py` | Scores on low- and high-pass filtered images: which frequencies a model relies on |
| `src/signs/analysis/gradcam.py` | Grad-CAM heatmaps, and how far they move when the image is degraded |
| `src/signs/analysis/calibration.py` | Temperature scaling, reliability bins, risk–coverage curves and an abstention threshold |
| `src/signs/detection/` | GTSDB street photos: split, colour-and-shape proposals, HOG + SVM verifier, AP per category, damaged photos |
| `src/signs/demo.py`, `app.py` | The web demo: its steps as plain functions, and the Gradio page around them |
| `src/signs/predict.py` | Classify one image |
| `src/signs/runs.py` | Where a run writes its files, and how a trained run is loaded back |
| `src/signs/class_names.py` | The 43 names, in official id order |
| `configs/` | `base.yaml` defaults and one file per experiment |
| `scripts/` | `run_all.sh` for every result, one script per phase, and `publish_hf.py` for the demo weights |
| `report/` | The technical report: LaTeX source and PDF |
| `MODEL_CARD.md` | What the demo models are, how well they do, and where they fail |

`data/` and `runs/` are created on your machine and are listed in `.gitignore`. The dataset is a few hundred megabytes. Checkpoints, histories and plots are produced by the commands.

## Setup

Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `uv.lock`, and PyTorch comes from the CPU wheel index.

```bash
uv sync
uv run signs download
```

`signs download` skips a file that is already downloaded. This copy has 26,640 training photos and 12,630 test photos, 43 classes.

Without uv, `python3 -m pip install -e .` installs the same package and the `signs` command, with unpinned versions.

## Run

```bash
uv run signs explore
uv run signs train --config configs/mobilenet_frozen.yaml
uv run signs eval --run runs/mobilenet_frozen
uv run signs predict path/to/a_sign.jpg --run runs/mobilenet_frozen
```

Each training run gets its own folder, `runs/<run_name>/`:

| File | Written by | Content |
|---|---|---|
| `config.yaml` | `train` | The full resolved config the run used |
| `history.csv` | `train` | Loss, accuracy, learning rate and time per epoch |
| `model.pt` | `train` | Weights with the best validation accuracy |
| `train_summary.json` | `train` | Best epoch, its validation scores, epochs run, trainable parameters, training time |
| `training_curves.png` | `train` | Loss, accuracy and learning rate per epoch |
| `metrics.json` | `eval` | Accuracy and macro precision, recall and F1, on validation and on test |
| `per_class.csv` | `eval` | Test precision, recall, F1 and image count for every class |
| `confused_pairs.csv` | `eval` | The most frequent test mistakes, true class → predicted class, with names |
| `confusion_matrix.png` | `eval` | Test confusion matrix with class names, each row as shares of the true class |
| `classification_report.txt` | `eval` | The per-class test scores, for reading |
| `profile.json` | `profile` | Parameters, file size and CPU latency per image |
| `robustness.csv` | `benchmark` | Test accuracy, macro-F1 and calibration under each degradation and severity |
| `robustness_restored.csv` | `benchmark --restore` | The same, with each degraded image restored first |
| `frequency.csv` | `frequency` | Test accuracy and calibration on low- and high-pass filtered images |
| `temperature.json` | `calibrate` | Temperature fitted on validation, the abstention threshold and validation scores |
| `calibration.csv` | `calibrate` | NLL and ECE before and after scaling, AURC, coverage and error at the threshold, clean and degraded |
| `reliability.csv`, `risk_coverage.csv` | `calibrate` | Reliability bins and risk–coverage curves, clean and per severity |
| `*_damaged`, `*_mixed`, `*_held_out` | `calibrate --fit-on` | The same four files, with T and the threshold fitted on other validation images |

The test images are not used to choose the checkpoint. `eval` and `predict` rebuild the model from the run's own `config.yaml`.

Change one value without a new file, or repeat a run with another seed:

```bash
uv run signs train --set train.epochs=10 --run-name frozen-10ep
uv run signs train --seed 1 --run-name mobilenet_frozen-seed1
```

On a CPU, the same seed gives the same weights and the same numbers. On a GPU, repeats are close but not guaranteed to be exact. The validation split has its own `data.split_seed`, so changing the training seed does not change which images are held out. `train` refuses to replace a finished run unless you pass `--overwrite`.

There is no GPU requirement. Five epochs on a CPU is the intended first run.

### Web demo

```bash
uv sync --extra demo
uv run signs demo-bundle            # copies the two small CNNs, the verifier and examples
uv run --extra demo python app.py   # http://127.0.0.1:7860
```

Two tabs. **Sign crop**: damage a sign, optionally restore it with the classical method, and see what the clean-trained and the damage-trained small CNN answer, with calibrated probabilities and Grad-CAM. **Street photo**: damage a whole photo and run the Phase 7 detector on it. `signs demo-bundle` needs the runs of `scripts/phase3.sh`, `phase5.sh`, `phase6.sh` and `phase7.sh`.

![Sign crop tab: a stop sign under motion blur at severity 3, restored, then named by both small CNNs with Grad-CAM](docs/screenshots/demo_sign_crop.png)

![Street photo tab: the detector finds and names two 50 km/h signs in a GTSDB test photo](docs/screenshots/demo_street_photo.png)

Without training anything, take the weights from the Hugging Face model repo [`mjoez26/traffic-signs-under-damage`](https://huggingface.co/mjoez26/traffic-signs-under-damage):

```bash
uv sync --extra demo
SIGNS_MODEL_REPO=mjoez26/traffic-signs-under-damage uv run --extra demo python app.py
```

The example lists stay empty that way; upload your own crop or street photo. There is no hosted copy; the demo runs on your machine.

### Several seeds

One run is one draw. Results are reported as mean ± standard deviation over seeds:

```bash
uv run signs experiment --config configs/mobilenet_frozen.yaml --seeds 0 1 2
uv run signs table results/mobilenet_frozen.json results/mobilenet_frozen_random_split.json \
    --out results/split_comparison
```

`experiment` trains and evaluates `runs/<run_name>-seed<N>/` for each seed, skips seeds that are already done, and writes `results/<run_name>.json`. `table` collects several of those into one CSV and Markdown table. `results/` is committed and holds only these small files.

## Development

```bash
uv sync
uv run pre-commit install   # ruff lint and format on every commit
uv run pytest               # runs on a tiny fake dataset, no download
```

CI runs the same lint and tests on pushes to `main` and on every pull request, on Python 3.10 and 3.12.

## Next steps

- Train the small CNN longer at 96×96 and 128×128, to see whether larger images help it once it converges.
- Restore without being told the damage: estimate the blur kernel and the noise level from the image, as a camera would have to.
- Dehaze with an airlight estimated from the scene around the sign, not from the crop.
- Pick the temperature and threshold per detected condition (estimate the damage first, then calibrate for it), since one temperature cannot keep a 1% risk on clean and damaged images at once.
- Replace the colour proposer with a small learned detector trained on damaged photos, since proposals, not naming, lose most signs under damage.
- Read Grad-CAM from an earlier MobileNetV2 layer, or at 128 px and above only, so its heatmaps are fine enough to compare.

## License

Apache License 2.0. See [LICENSE](LICENSE).
