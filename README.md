# Image Captioning with CNN-LSTM & Bahdanau Attention

A production-ready PyTorch implementation of an **Encoder-Decoder Image Captioning system** using a pretrained **ResNet-50** spatial encoder and an **LSTM** decoder with **Bahdanau (Additive) Soft Attention** (*Show, Attend and Tell*), trained and evaluated on the **Flickr8k** dataset.

---

## Architecture Overview

1. **CNN Encoder (`src/encoder.py`)**
   - Uses `torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)` with `avgpool` and `fc` removed.
   - Applies `AdaptiveAvgPool2d((14, 14))` to produce spatial feature maps of shape `(B, 196, 2048)`.
   - Keeps weights frozen initially and optionally unfreezes `layer4` for fine-tuning.

2. **Bahdanau Attention (`src/attention.py`)**
   - Computes additive alignment scores between the 196 spatial regions and the previous LSTM hidden state $h_{t-1}$:
     $$e_{t,i} = v_a^\top \text{ReLU}(W_e a_i + W_d h_{t-1}), \quad \alpha_t = \text{softmax}(e_t)$$
   - Produces the context vector $z_t = \sum_{i=1}^{196} \alpha_{t,i} a_i$.

3. **LSTM Decoder with Context Gating (`src/decoder.py`)**
   - Initializes `(h_0, c_0)` from the mean spatial features.
   - Applies a learned sigmoid gate $\beta_t = \sigma(W_\beta h_{t-1})$ to the attention context before stepping `nn.LSTMCell`.
   - Trained with packed `CrossEntropyLoss(ignore_index=0)` plus doubly stochastic attention regularization:
     $$\mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha_c \cdot \mathbb{E}\left[\left(1 - \sum_t \alpha_{t,i}\right)^2\right]$$

4. **Inference & Visualization (`src/model.py`, `src/visualize.py`, `app/app.py`)**
   - Supports **Greedy Decoding** and length-normalized **Beam Search** ($\text{score} = \frac{\log P(y)}{|y|^\alpha}$).
   - Upsamples `(14, 14)` attention weights to `(224, 224)` with bicubic interpolation and Gaussian smoothing for word-by-word visual grounding.

---

## Project Structure

```text
image-captioning-cnn-lstm/
├── configs/
│   └── config.yaml
├── src/
│   ├── __init__.py
│   ├── vocab.py
│   ├── dataset.py
│   ├── encoder.py
│   ├── attention.py
│   ├── decoder.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
├── app/
│   └── app.py
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Flickr8k Dataset
Place the Flickr8k dataset under `data/flickr8k/`. Both standard directory layouts are supported automatically:

- **Kaggle format:**
  - `data/flickr8k/Images/*.jpg`
  - `data/flickr8k/captions.txt` (`image,caption` CSV)
- **Classic format:**
  - `data/flickr8k/Flicker8k_Dataset/*.jpg`
  - `data/flickr8k/Flickr8k.token.txt`
  - Optional split files: `Flickr_8k.trainImages.txt`, `Flickr_8k.devImages.txt`, `Flickr_8k.testImages.txt` (if absent, a deterministic 6,000 / 1,000 / 1,000 split is generated using `seed: 42`).

---

## Usage

### Train
```bash
python -m src.train --config configs/config.yaml
```
Optional flags:
- `--resume checkpoints/latest_checkpoint.pth`: Resume training from a saved checkpoint.
- `--fine_tune`: Unfreeze ResNet `layer4` from epoch 1.

Checkpoints (`best_model.pth`, `latest_checkpoint.pth`, `vocab.json`) are saved to `checkpoints/`, and training metrics are logged to `outputs/training_history.json`.

### Evaluate on Test Set
```bash
python -m src.evaluate --config configs/config.yaml --checkpoint checkpoints/best_model.pth --beam_size 3
```
Computes Corpus **BLEU-1, BLEU-2, BLEU-3, BLEU-4** and **METEOR** across the 1,000 test images, saves qualitative samples to `outputs/test_evaluation.json`, and exports attention grids to `outputs/sample_attentions/`.

### Launch Streamlit Demo
```bash
streamlit run app/app.py
```
Upload any image to generate captions with Greedy or Beam Search decoding and inspect word-by-word Bahdanau attention heatmaps.
