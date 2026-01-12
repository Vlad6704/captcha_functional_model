# CAPTCHA OCR (CNN + BiLSTM + CTC) — Keras

This project trains an OCR model to recognize fixed-length CAPTCHA strings rendered on synthetic images with noise/lines.
The core approach is a **CNN feature extractor** + **BiLSTM sequence model** trained with **CTC loss** (Connectionist Temporal Classification), so the model learns alignment between image features and characters without needing per-character bounding boxes.

## What’s inside

* Synthetic CAPTCHA generator (text + random line noise)
* Dataset utilities (save/load `.npz`)
* OCR model:

  * **CNN → sequence projection → BiLSTM → Softmax**
  * **CTC loss** for training
* Simple decoding + evaluation utilities (exact match / edit distance)

## Environment

### Python

TensorFlow availability depends on Python version. If you want to match typical Colab setups, use:

* **Python 3.10 / 3.11 recommended**
* (Python 3.13 may not have wheels for some TensorFlow versions)

### Install (local)

If you use pip-tools:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
# source venv/bin/activate

python -m pip install -U pip setuptools wheel
pip install pip-tools
pip-sync requirements.txt
```

## Data generation

The notebook generates training samples by rendering random strings onto a black background and adding random line noise.

Key settings (from the notebook):

* Image size: `width = 120`, `height = 100`
* Text length: `randStrLen = 8`
* Character set: letters (a–z, A–Z), digits, underscore

### Important functions

* **`createImgWithLines(imgCuantity, lineCuantity=5, isSimple=True)`**
  Generates synthetic CAPTCHA samples. Each sample contains:

  * an image (converted to an array representation)
  * the ground-truth text string

* **`getRandomStr(length)` / `getRandomChar()`**
  Random string generation from the configured character set.

* **`imgToIntArr(img)`**
  Converts a PIL image to the array format used for training.

* **`save_dataset_npz(path, data, height, width)`**
  Saves dataset as a compressed `.npz` with:

  * `X`: `(N, H, W)` image array (uint8)
  * `texts`: `(N,)` array of strings

* **`load_dataset_npz(path)`**
  Loads `X` and `texts` back from `.npz`.

## Preparing training arrays (CTC)

To train with CTC, labels are stored as **integer indices** (one per character), and padded to a fixed max length.

* **`build_ctc_arrays(data, height, width, max_label_len)`**
  Builds:

  * `X`: `(N, H, W, 1)` float32 images
  * `labels`: `(N, max_label_len)` int32 (padded with `-1`)
  * `label_length`: `(N, 1)` int32

Additionally, the notebook prepares:

* `input_length`: `(N, 1)` time-steps count after CNN downsampling (used by CTC)
* `dummy_y`: dummy target array because the model outputs a computed loss

## Model architecture

### Base model: `ocr_ctc_base`

Input: grayscale image `(height, width, 1)`.

**CNN feature extractor**

* Conv2D(32, 3×3) + BN + ReLU
* MaxPool(2×2)  → reduces resolution
* Conv2D(64, 3×3) + BN + ReLU
* MaxPool(2×2)
* Conv2D(128, 3×3) + BN + ReLU
* Dropout

**Image → sequence conversion**

* A Lambda layer reduces across height (mean over the height axis), producing:

  * sequence length = downsampled width (time steps)
  * feature vector per time step

**Sequence model**

* Dense(256) + Dropout
* BiLSTM(128, return_sequences=True)
* BiLSTM(128, return_sequences=True)

**Classifier**

* Dense(num_classes, softmax)
  where `num_classes = len(charset) + 1` (extra class is the CTC “blank”).

Output: per-timestep character probabilities `(batch, time, classes)`.

### Training model: `ocr_ctc_train`

A separate training graph wraps the base model with **CTC loss**:

Inputs:

* `image`
* `labels`
* `input_length`
* `label_length`

Output:

* computed CTC loss (via a Lambda layer calling `ctc_batch_cost`)

Compiled with an Adam optimizer and a passthrough loss:

```python
loss=lambda y_true, y_pred: y_pred
```

## Training

Training uses:

* generated data (or loaded `.npz`)
* a train/test split
* `batch_size=64`, `epochs=5` (as in the notebook)

The notebook computes `time_steps` as:

* `time_steps = width // 4`
  (based on the pooling/downsampling used before the sequence stage)

## Inference & evaluation

The notebook includes utilities for decoding predictions and evaluating on freshly generated samples.

Key utilities:

* **`levenshtein(a, b)`**
  Edit distance between predicted and ground truth strings.
* **`decode_batch_ctc(...)` / `decode_one_ctc(...)`**
  Decodes model outputs using CTC decoding.
* **`evaluate_ctc_on_generated(...)`**
  Generates a batch of samples, predicts, decodes, and reports metrics.
* **`generate_one_and_predict(...)`**
  Generates one sample and prints/returns the prediction result.

## Saving the model

The notebook saves the base model to a `.keras` file:

```python
base_model.save(".../base_model.keras")
```

You can load it later with:

```python
from tensorflow import keras
model = keras.models.load_model("base_model.keras", compile=False)
```