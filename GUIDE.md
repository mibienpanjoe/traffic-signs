# Traffic signs under degradation

A camera sees a street. The program finds the traffic signs in it and answers, for each, the sign's name plus how sure it is. That answer is what a small robot or a driver-assist demo would use to decide "stop", "yield", or "speed limit 50". These notes cover the second half, naming a sign once it is cropped, because that is where the models are trained and compared. Finding the signs in the whole photo first is Phase 7, described in the README.

The repository root is the project. This file is the study notes. [README.md](README.md) is the short public overview. Read a section here, then run the matching command.

## What you will have at the end

- A dataset of real German traffic signs (GTSRB), 43 classes.
- A convolutional neural network trained on those photos.
- A test accuracy, a per-class report, and a confusion matrix.
- A command that classifies one new image.
- Scores for every model under eight kinds of image damage, with and without restoration.
- A detector that finds and names signs in full street photos (GTSDB), with average precision per sign category.
- A web demo of both.

Finding the sign inside a full street photo (object detection) and naming a sign that is already cropped (classification) are different problems. The project solves the second first, on GTSRB crops, then builds the first on top of it, on GTSDB street photos (`src/signs/detection/`, Phase 7 in the README).

## Map of the files

| File | Role |
|---|---|
| `src/signs/data/download.py` | Fetch the two Parquet tables into `data/hf/` |
| `src/signs/class_names.py` | The 43 names, in the official id order (0 = Speed limit 20, 14 = Stop, …) |
| `src/signs/data/transforms.py` | Resize and augment the images |
| `src/signs/data/dataset.py`, `splits.py` | Read the tables, hold out whole tracks for validation, batch |
| `src/signs/data/tracks.py` | Check that training rows form 30-frame tracks (`signs tracks`) |
| `src/signs/data/degradations.py` | Blur, noise, exposure, low resolution, JPEG and haze, each at 5 severities (`signs degrade`) |
| `src/signs/data/restoration.py` | The classical restoration for each degradation |
| `src/signs/analysis/frequency.py` | Which spatial frequencies a model relies on (`signs frequency`) |
| `src/signs/analysis/gradcam.py` | Where in the image a network's answer comes from (`signs gradcam`) |
| `src/signs/analysis/calibration.py` | Whether a confidence can be trusted, and when to abstain (`signs calibrate`) |
| `src/signs/models/` | The neural network |
| `src/signs/explore.py` | Look at the data before training |
| `src/signs/training/trainer.py` | Fit the network and save the best weights |
| `src/signs/evaluate.py` | Score those weights on images the network never trained on |
| `src/signs/predict.py` | Classify one photo |
| `src/signs/config.py`, `configs/` | Every setting (image size, learning rate, seed…) in one place |
| `src/signs/cli.py` | The `signs` command that runs each step |

`data/` holds the downloaded images. `runs/<run_name>/` holds the saved weights, the training history, and the test report of one run. Both are listed in `.gitignore`, so they stay on this machine when the code is published. The plots and the accuracy numbers belong in a write-up. The raw files do not.

## 1. The learning problem

Each example is a pair `(image, class id)`. The class id is an integer from 0 to 42. The network does not output the name directly. It outputs 43 numbers, called **logits**. The largest logit is the predicted class. A **softmax** turns those logits into probabilities that add up to 1, which is what `signs predict` prints.

This is **supervised classification**: every training photo already has the correct label. The dataset authors labeled them. We do not invent labels.

## 2. Libraries, and why each one is here

**PyTorch** (`torch`) is the framework that trains the network.

- A **tensor** is a multi-dimensional array that can live on CPU or GPU and can remember how it was computed.
- **Autograd** records those computations so `loss.backward()` can compute a gradient for every trainable weight.
- `torch.nn` holds layers (a linear layer, a convolution) and losses.
- `torch.optim` holds optimizers such as Adam, which apply those gradients to the weights.

**torchvision** sits on top of PyTorch for images.

- `datasets.GTSRB` downloads the benchmark and returns `(image, label)` pairs.
- `transforms` resizes, augments, and converts a PIL image into a tensor.
- `models.mobilenet_v2` is a published convolutional architecture with weights already trained on ImageNet.

**Pillow** reads image files. You rarely call it yourself; torchvision opens each file with it.

**matplotlib** draws the sample grid and the confusion matrix.

**scikit-learn** is not the trainer. We use only its metrics: precision, recall, and the confusion matrix. Training stays in PyTorch.

## 3. The dataset

GTSRB (German Traffic Sign Recognition Benchmark) is a public dataset from Ruhr University Bochum, published for driver-assistance research. The usual PyTorch path is `torchvision.datasets.GTSRB`, which downloads a zip of `.ppm` photos from `sid.erda.dk`. That server did not accept a connection from this machine, so the project uses the same benchmark as published on Hugging Face (`tanganke/gtsrb`).

The files in `data/hf/` are **Parquet** tables, a columnar file format. **PyArrow** reads them. Each row is an image (raw bytes) and an integer label. Pillow turns those bytes back into a photo inside `SignDataset`.

Counts in this copy:

- 26,640 training photos
- 12,630 test photos
- 43 classes, ids 0 through 42

The classic zip has about 39,000 training photos. This release is smaller and is the one we actually train on. The test set size matches the official test set.

The classes are unbalanced. In this training table, Speed limit 30 and Speed limit 50 have 1,500 photos each. Speed limit 20, Curve left, and Straight or left have 150. A single accuracy number can look strong while a rare class is weak, which is why the evaluation report lists every class.

Images are `.ppm` files of different sizes, often small (around 30 to 100 pixels). The network needs one fixed size, so every photo is resized to 64×64 (`data.image_size` in the config).

The official **test split stays untouched** until `signs eval`. During training we hold out 20% of the training tracks as a **validation set**. Validation tells us when to keep a checkpoint. The test set is the number you report, because the network never used it to update weights or to pick a checkpoint.

### Tracks, and why validation holds out whole tracks

GTSRB was cut from video. Each physical sign was filmed as a **track** of 30 consecutive frames while the car drove towards it. The training table keeps those frames in order, so rows 0–29 are one sign, rows 30–59 the next, and so on: 888 tracks. The table does not say so, and `signs tracks` checks it from the pixels:

- every block of 30 rows has a single class,
- neighbouring frames inside a block correlate at 0.85 on average, against 0.13 across a block boundary,
- inside a block the sign grows in 93% of steps, and it shrinks back at 99% of boundaries,
- shifting the blocks by 5, 10, 15, 20 or 25 rows puts the boundaries where the frames still look alike (0.82–0.88), so 30-row blocks starting at row 0 are the tracks.

A random split of single frames leaves 886 of the 888 tracks with frames on both sides. Validation then asks the model to recognise a sign it has already trained on, from a frame a few centimetres further along the road. That makes validation accuracy look better than accuracy on new signs, and it can pick the wrong checkpoint.

The default split (`data.split: track`) sends whole tracks to validation, 20% of the tracks of each class and at least one, so every class appears on both sides. `data.split: random` keeps the old behaviour, only to measure how much it inflates the numbers.

The official test set comes from different tracks than the training table, so it is not affected.

## 4. From a photo to a tensor

A color photo is height × width × 3 (red, green, blue), values 0–255. The network wants a tensor of shape `3 × 64 × 64`, values roughly centered around 0.

`eval_transform` does three things, in order:

1. **Resize** to 64×64.
2. **ToTensor** turns the PIL image into a float tensor and scales pixels from 0–255 to 0–1. It also moves channels from the last dimension to the first, which is PyTorch's image layout.
3. **Normalize** subtracts the ImageNet mean and divides by the ImageNet standard deviation, separately per channel. MobileNetV2's pretrained filters expect that scale. Skipping it makes the pretrained trunk much less useful.

`train_transform` adds two random changes before that, so each epoch shows a slightly different version of the same sign:

- **RandomRotation(15)** tilts the sign up to 15 degrees. Real cameras are rarely perfectly level.
- **ColorJitter** changes brightness, contrast, and saturation. Signs are photographed in sun, shade, and dusk.

There is no horizontal flip. A mirrored "turn right" is a different sign. Augmentation has to preserve the label.

A **DataLoader** stacks images into a batch. With `data.batch_size: 64`, each training step sees a tensor of shape `64 × 3 × 64 × 64` and a label vector of length 64. Shuffle is on for training, off for validation and test, so the score does not depend on order.

## 5. The network

A **convolutional neural network** slides small filters over the image. Early filters respond to edges and color blobs. Later filters respond to corners, digits, and the triangular or circular outline of a sign.

We do not train those filters from random weights. **Transfer learning** starts from MobileNetV2, which was trained on ImageNet (about 1.2 million everyday photos, 1000 classes). The early filters are already useful for any photograph. We **freeze** them (`requires_grad = False`), so Adam does not change them.

The original last layer predicts 1000 ImageNet classes. We throw that layer away and put in a new `Linear` layer with 43 outputs, one per sign. Only this new layer, and the small dropout layer in front of it, is trained. That is why a few epochs on a CPU are enough.

**A network from scratch** (`configs/cnn_scratch.yaml`, `src/signs/models/small_cnn.py`) asks whether ImageNet is needed at all. Three blocks of two 3×3 convolutions with 16, 32 and 64 channels, each block followed by a 2×2 max-pool that halves the image, then a global average and one linear layer: 75 thousand parameters against 2.3 million for MobileNetV2. Every weight starts random, so it trains for more epochs and with weight decay.

**Classical computer vision** (`configs/hog_svm.yaml`, `src/signs/models/hog_svm.py`) learns nothing from pixels. It describes each sign by its edges, with a **histogram of oriented gradients** (HOG):

1. Resize to 64×64 and convert to grayscale.
2. Take the gradient at every pixel: which way brightness changes fastest, and how strongly.
3. Cut the image into 8×8-pixel **cells**. Each cell keeps a histogram of its gradient directions, 9 bins over 0–180°, weighted by gradient strength.
4. Group 2×2 neighbouring cells into a **block** and normalize the block's histograms together. A brighter or darker photo then gives the same numbers.
5. Concatenate the blocks: 7×7 blocks × 4 cells × 9 bins = 1,764 numbers per sign.

A **linear SVM** then fits one hyperplane per class in that 1,764-dimensional space (one-vs-rest). Its only setting is `C`, which trades a wide margin against training errors. `C` is chosen on the validation tracks, like a checkpoint. `signs hog-figure` draws what HOG sees, in `results/figures/hog_examples.png`.

For HOG + SVM, `signs predict` prints SVM scores (signed distances to each class's hyperplane), not probabilities.

MobileNetV2 is the small member of the MobileNet family, built for phones and robots. ResNet18 would also work; it is heavier and slower on this CPU.

Forward pass, in one sentence: the frozen trunk turns a 64×64 photo into a feature vector, and the linear layer turns that vector into 43 logits.

**Fine-tuning** (`configs/mobilenet_finetune.yaml`) trains the trunk too. ImageNet filters were never shown the digits of a speed-limit sign, so adapting them should help. The trunk gets a learning rate ten times smaller than the new layer (`train.backbone_lr_scale: 0.1`): the new layer starts from random weights and needs big steps, while the trunk is already good and big steps would wreck it. Training every layer costs about three times more per epoch on a CPU.

## 6. Training

**Loss.** `CrossEntropyLoss` compares the 43 logits to the true class id. It is low when the true class has the largest logit, and high when a wrong class does. Inside the loss, log-softmax is applied for you. You do not softmax before this loss.

**Optimizer.** Adam updates only the weights with `requires_grad = True`. The learning rate `1e-3` is a standard first choice for a new classifier head.

**Epoch.** One epoch means every training image has been seen once. Each batch produces a loss, `backward()` fills gradients, and `step()` changes the weights.

**Learning-rate schedule.** With `train.schedule: cosine` the learning rate starts at `lr` and falls along half a cosine towards 0 by the last epoch. Early epochs take big steps, and late epochs take small ones that settle the weights instead of bouncing around a minimum.

**Weight decay.** `train.weight_decay` adds a small L2 penalty on every weight, so the network prefers small weights and memorizes less. The pretrained models leave it at 0. It is for a network trained from random weights.

**Early stopping.** With `train.early_stopping_patience: 3`, training stops once validation accuracy has not improved for 3 epochs. The checkpoint kept is still the best epoch, so stopping only saves time.

**Training curves.** Every run saves `training_curves.png`: train and validation loss and accuracy, and the learning rate, per epoch. The kept checkpoint is marked with a dashed line. A widening gap between train and validation accuracy is overfitting.

**What we print.**

- Train loss should fall.
- Validation accuracy should rise, then flatten.
- If train accuracy keeps climbing while validation accuracy falls, the model is memorizing. Five epochs with a frozen trunk usually does not do that.

`signs train` writes `runs/<run_name>/model.pt` whenever validation accuracy improves, and one line per epoch to `history.csv`. The file contains the weights (`state_dict`) and the validation accuracy at that moment. Later scripts load those weights. They do not keep training.

## 7. Evaluation

`signs eval` loads the checkpoint, runs the official test set with no gradient and no augmentation, and compares predicted ids with true ids.

**Accuracy** is the fraction of test images where the predicted id equals the true id. It is the headline number.

**Precision** for one class: of the images we called "Stop", how many really were Stop.

**Recall** for one class: of the real Stop images, how many we called Stop.

**Macro average** in the report is the unweighted mean across the 43 classes. It drops if rare classes fail, even when overall accuracy stays high. That is the number to report next to accuracy.

The **confusion matrix** is a 43×43 grid. Row is the true class, column is the predicted class. `confusion_matrix.png` shows each row as shares of that true class, so a rare class is as visible as a common one. A clean model is bright on the diagonal. Off-diagonal spots are the mistakes worth looking at first (speed limits confused with each other is the usual one, because they share a shape and differ by digits).

`confused_pairs.csv` lists the largest off-diagonal cells: true class, predicted class, how many images, and what share of the true class that is. `signs eval` prints the five worst pairs and the five classes with the lowest recall.

`metrics.json` has the same scores for the validation tracks and for the test set. With the track split they should be close. A validation score far above the test score means validation is leaking.

## 8. One image

`signs predict` opens a file, applies `eval_transform` (never the random training transform), adds a batch dimension with `unsqueeze(0)`, and runs the network. Softmax turns logits into probabilities. The top three are printed so a near-tie is visible, not only the winner.

## 9. Degraded images

A camera on a robot does not get the clean GTSRB crops. `src/signs/data/degradations.py` builds eight kinds of damage, each from the step of image formation where it happens, at 5 severities:

| Degradation | Model | Parameter, severities 1 to 5 |
|---|---|---|
| Motion blur | `I = J ∗ line(length, angle)`, random angle per image | length, 0.05 to 0.25 of the shorter side |
| Defocus blur | `I = J ∗ disk(radius)` | radius, 0.02 to 0.10 of the shorter side |
| Sensor noise | `I = Poisson(J·N)/N + 𝒩(0, σ²)` | photons at full white N, 400 down to 10 |
| Low light | exposure `e`, the same noise with 1000 photons, then gain `e^(-1/2)` | exposure, 0.4 down to 0.025 |
| Overexposure | `I = min(e·J, 1)` | exposure, 1.5 to 7 |
| Low resolution | average `f`×`f` blocks, enlarge back bilinearly | shrink factor f, 1.5 to 6 |
| JPEG | real JPEG encoding | quality, 40 down to 5 |
| Dust haze | `I = J·t + A·(1 − t)`, A a dusty yellow-brown | transmission t, 0.9 down to 0.3 |

Some details matter:

- **Light is linear, pixels are not.** Pixel values are gamma-encoded: a pixel of 0.5 holds about a fifth of the light of 1.0. Blur, haze and exposure act on light, so the image is turned into light (`x^2.2`), changed, and encoded back.
- **Shot noise grows with the light.** A pixel that should collect λ photons collects a Poisson count, whose spread is √λ. Relative to the signal, dark pixels are noisier. Read noise, from the electronics, is the same everywhere (σ = 0.01).
- **Low light is more than a darker image.** The camera raises its gain to make up for part of the missing light, and amplifies the noise with it.
- **Blur is relative to the crop.** Crops are 26 to 266 pixels across. A fixed 5-pixel blur would wipe out a far sign and barely touch a near one, so blur sizes are a share of the crop's shorter side.
- **Each image has its own seed**, `(seed, row index)`. The noise and the blur direction of an image do not depend on the batch or the worker that reads it, so a benchmark repeats exactly.

`signs degrade` draws one test sign under every degradation and severity: [`results/figures/degradations.png`](results/figures/degradations.png).

### Scoring a model on degraded images

`signs benchmark RUN...` reads the test set once clean, then once per degradation × severity (41 passes), and writes `runs/<run>/robustness.csv`. The model is never retrained: it meets the damage for the first time at test time.

Each row has accuracy and macro-F1, and for a network two more numbers:

- **Mean confidence**: the average top softmax probability.
- **Expected calibration error (ECE)**: predictions are grouped by confidence into 15 bins (0–6.7%, 6.7–13.3%, …). In each bin, the gap between mean confidence and accuracy is weighted by the bin's share of predictions, then summed. A model that says "90%" and is right 90% of the time has ECE 0. On damaged images, a model can lose accuracy while staying just as sure, and that is the failure a robot cannot see.

HOG + SVM gives scores, not probabilities, so it has no ECE here.

`signs robustness "LABEL=RUN1,RUN2,RUN3" ...` puts several models together, each as the mean ± standard deviation over its seeds:

- `robustness.csv` and `robustness.md`, per model × degradation × severity, with a one-line-per-model summary;
- `robustness_heatmap.png`: clean accuracy and mean degraded accuracy, models × degradations;
- `robustness_accuracy.png` and `robustness_ece.png`: each metric against severity, one panel per degradation.

### Restoring before classifying

`src/signs/data/restoration.py` gives each degradation the classical method made for it:

| Degradation | Restoration | Idea |
|---|---|---|
| Motion and defocus blur | Wiener deconvolution | Divide the blur back out in the frequency domain, `Ĵ = H*·I / (|H|² + K)`, except where it erased a frequency |
| Sensor noise | Non-local means | Average each pixel with pixels whose neighbourhood looks alike |
| Low light | Non-local means, then CLAHE | Remove the noise, then stretch each tile's brightness histogram |
| Overexposure | Inverse exposure | Divide the light by the exposure; what clipped to white stays lost |
| Low resolution | Unsharp mask | Add back the difference with a blurred copy, steepening edges |
| JPEG | Bilateral filter | Smooth, but not across strong edges, to soften the 8×8 block borders |
| Dust haze | Dark channel prior | In clear photos most patches have a near-black pixel; haze lifts it, which measures the transmission |

The restoration is told which degradation was applied, how strong it was, and for blur the exact kernel. That is more than a real camera knows, so these are best-case numbers for restoration.

The Wiener balance K was chosen on 150 training images (best mean PSNR), never on test images. The noise level for non-local means is estimated from each image itself (Immerkær's method).

`signs benchmark --restore` scores a model on restored images (`robustness_restored.csv`). `signs restoration-quality` measures, without any model, how close restoration brings an image to the clean one in PSNR and SSIM. `signs degrade --restore` draws each degradation next to its restoration: [`results/figures/restorations.png`](results/figures/restorations.png).

### Training on damaged images

The other answer to damage is to show it during training. With `data.augment.degrade_probability: 0.5`, each training photo has an even chance of getting one of the degradations, picked at random, at a random severity from 1 to `degrade_max_severity`. The degradation is applied to the photo at its own size, before resizing and the usual rotation and colour jitter, exactly as in the benchmark. The checkpoint is still chosen on clean validation images.

`configs/cnn_degrade.yaml` trains the small CNN this way. Three more configs each leave one family out of `degrade_names`, to see whether what the network learns carries over to damage it never saw:

- `cnn_degrade_no_blur.yaml`: no motion or defocus blur
- `cnn_degrade_no_noise.yaml`: no sensor noise or low light
- `cnn_degrade_no_haze.yaml`: no haze

The random choices come from NumPy's generator. `seed_everything` seeds it in the main process and `worker_init_fn` in each loader worker, so a run repeats.

## 10. What the models see

### Which frequencies a model relies on

A picture can be split, with the Fourier transform, into waves of different fineness. Slow waves carry the coarse shape and colour of a sign: a red disc on grey. Fast waves carry edges, the strokes of the digits and texture. A low-pass filter keeps only the waves slower than a cutoff, a high-pass filter only the faster ones. The cutoff is a fraction of the Nyquist frequency, the finest wave a pixel grid can hold (one cycle every two pixels).

`signs frequency RUN...` resizes each test image to the model's input size, filters it at 6 cutoffs each way (`--cutoffs`), and writes `runs/<run>/frequency.csv`. The filter is a smooth Gaussian with gain one half at the cutoff, because a sharp cut would add ripples that are not in the photo. A high-pass also removes the mean colour, which is added back so the picture stays in range. `signs frequency-summary [LABEL=]RUN[,RUN...]` averages seeds and draws the accuracy curves and one sign at every cutoff.

A model that still recognises high-passed signs reads fine detail. That is the detail blur, low resolution and strong JPEG remove first, so such a model should suffer most from them.

### Where a network looks: Grad-CAM

Late in a network, each channel of a feature map lights up where it found some pattern. Grad-CAM weighs each channel by how much the class score rises when that channel rises (the mean of its gradient), adds them up, and keeps the positive part. The result is a coarse heatmap of where the evidence for a class lies, upsampled to the image. It is read from the last layer that still has some resolution: the small CNN's last block before pooling (16×16 at 64×64 input), MobileNetV2's last stride-16 block (4×4 at 64×64).

`signs gradcam RUN...` writes, per run, in `results/gradcam/<run>/`:

- `gradcam_gallery.png`: speed-limit signs the network got right and wrong, with the heatmap of its answer. On a speed limit the digits are the whole answer, so a network that looks at the ring is guessing.
- `gradcam_degraded.png`: four signs, clean and under each degradation at severity 3.
- `attention.csv`: on 500 test images, the heatmap of the true class clean and degraded. `similarity_to_clean` is the cosine between the two heatmaps (1 = same place). `centre_share` is the share of the heatmap inside the central disc of radius 0.3 × side, the sign's interior; a heatmap spread evenly would put 28% there.

A heatmap shows where the evidence is, not why. It is coarse, and it is one explanation method among several, which do not always agree.

### When to trust an answer: calibration and abstaining

A model that says 90% should be right 9 times in 10. The expected calibration error (ECE, section 9) measures how far it is from that. A reliability diagram shows it directly: accuracy against confidence, bin by bin, with the diagonal as the ideal. Below the diagonal the model is overconfident, above it underconfident.

Temperature scaling is the simplest repair. The logits are divided by one number T before the softmax: T > 1 softens every confidence, T < 1 sharpens it. The largest logit stays the largest, so no prediction changes and accuracy is untouched. T is fitted on the clean validation images by minimizing the negative log likelihood (NLL), the loss the network was trained with.

A model can also be allowed to abstain: it answers only when its confidence reaches a threshold. Sort the test images from most to least confident. For each share of images answered (the coverage), the error rate among them is the risk. That curve is the risk–coverage curve, and its area (AURC) is small when the mistakes are the least confident answers. `signs calibrate` picks the lowest threshold that keeps the risk on clean validation images at 1% (`--target-risk`), then applies it unchanged to the test images.

`signs calibrate RUN...` scores the clean test set and every degradation at severities 1, 3 and 5 (`--severities`). The temperature and threshold come from clean images only, as they would in a deployed model. The question is whether they still hold under damage. `signs calibration-summary [LABEL=]RUN[,RUN...]` averages seeds into `calibration.md`, reliability diagrams, risk–coverage curves, and ECE against severity.

By default the temperature and threshold come from clean validation images. `--fit-on` chooses other validation images, one or several fits in the same run (the test images are scored once and each fit is applied to the same answers):

- `clean`: the clean validation images, as above.
- `damaged`: each validation image under one degradation drawn for it, at a severity from 1 to 5.
- `mixed`: both sets together.
- `held_out`: both sets, minus the validation images under the family being tested. It answers whether fitting on damage helps with damage the fit never saw.

Fits other than `clean` write `calibration_damaged.csv`, `temperature_mixed.json` and so on. `signs calibration-summary ... --fit-on clean damaged mixed held_out --out DIR` writes one folder per fit and a comparison in `DIR/fit_comparison.md` and `.png`.

## Commands

From the repository root:

```bash
uv sync
uv run signs download
uv run signs explore
uv run signs train --config configs/mobilenet_frozen.yaml
uv run signs eval --run runs/mobilenet_frozen
uv run signs predict path/to/a_sign.jpg --run runs/mobilenet_frozen
```

`signs download` writes `data/hf/train.parquet` and `data/hf/test.parquet`. If those files are already present, it leaves them alone.

## Glossary

| Word | Meaning in this project |
|---|---|
| Class | One sign type, an integer 0–42 |
| Logit | Raw score for one class, before probabilities |
| Softmax | Turns logits into probabilities that sum to 1 |
| Epoch | One full pass over the training set |
| Batch | The 64 images used for one weight update |
| Loss | Cross-entropy; how wrong the logits are |
| Track | 30 consecutive video frames of one physical sign |
| Validation set | 20% of the training tracks, used only to pick the checkpoint |
| Test set | Official GTSRB test images, used once at the end |
| Transfer learning | Reuse a network trained on a different image task |
| Frozen weights | Filters we do not update |
| Confusion matrix | Counts of true class versus predicted class |
