# Image Captioning with CNN-LSTM & Bahdanau Spatial Attention

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TorchVision](https://img.shields.io/badge/TorchVision-ResNet--50-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/vision/stable/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Flickr8k-0F766E)](https://forms.illinois.edu/sec/1713398)

A clean, modular PyTorch implementation of an **Encoder–Decoder Image Captioning** system using a **ResNet-50** spatial feature extractor and an **LSTM** decoder with **Bahdanau (Additive) Soft Attention** (*Show, Attend and Tell*, Xu et al., 2015), trained and evaluated on the **Flickr8k** benchmark.

---

## Overview

Traditional CNN–LSTM captioning baselines compress an image into a single global feature vector via average pooling before decoding, discarding spatial layout and forcing the language model to rely on a static representation. This repository implements **spatial soft attention** over a $14 \times 14$ convolutional feature grid so the decoder can dynamically attend to relevant image regions at every generated word.

### Key Features
- **Spatial $14 \times 14$ ResNet-50 Encoder:** Preserves localized visual features (`196 × 2048`) rather than collapsing them via global pooling.
- **Context-Gated Bahdanau Attention Decoder:** Computes additive alignment scores at each timestep and modulates the visual context vector with a learned sigmoid gate before stepping the `LSTMCell`.
- **Doubly Stochastic Attention Regularization:** Encourages the model to distribute attention across the full spatial grid over the course of a caption ($\alpha_c = 1.0$).
- **Two-Phase Fine-Tuning:** Supports frozen-backbone training followed by optional unfreezing of ResNet `layer4` (`--fine_tune` or `fine_tune_from_epoch`).
- **Length-Normalized Beam Search:** Decodes fluent captions with tunable beam width $k$ and length penalty $\alpha$, alongside Greedy decoding.
- **Interactive Streamlit Attention Visualizer:** Upload any image to generate captions and inspect word-by-word spatial attention heatmaps overlaid on the source image.

---

## Architecture & Pipeline Breakdown

```mermaid
flowchart TD
    A["<b>Input Image</b><br/>3 × 224 × 224"] --> B["<b>CNNEncoder (ResNet-50)</b><br/>Truncated conv5_x + AdaptiveAvgPool2d(14×14)<br/><i>Spatial Feature Grid: A ∈ ℝ^(196 × 2048)</i>"]
    B -->|Mean Pool across 196 regions| C["<b>Initial Decoder State</b><br/>(h₀, c₀) via Linear Projections"]
    B -->|196 Spatial Vectors| D["<b>Bahdanau Additive Attention</b><br/>Alignment αₜ ∈ ℝ^196 &amp; Context zₜ ∈ ℝ^2048"]
    C --> E["<b>LSTMDecoderWithAttention</b><br/>512-d Word Embedding + Sigmoid Gate βₜ + 512-d LSTMCell"]
    D -->|Gated Context βₜ ⊙ zₜ| E
    E -->|Hidden State hₜ₋₁| D
    E --> F["<b>Decoding Strategy</b><br/>Greedy Search / Length-Normalized Beam Search (k = 3)"]
    F --> G["<b>Output</b><br/>Natural-Language Caption + Word-Level (T × 14 × 14) Attention Maps"]

    style A fill:#f1f5f9,stroke:#64748b,color:#0f172a
    style B fill:#eff6ff,stroke:#3b82f6,color:#0f172a
    style C fill:#f8fafc,stroke:#94a3b8,color:#0f172a
    style D fill:#fef3c7,stroke:#f59e0b,color:#0f172a
    style E fill:#ecfdf5,stroke:#10b981,color:#0f172a
    style F fill:#f3e8ff,stroke:#8b5cf6,color:#0f172a
    style G fill:#f1f5f9,stroke:#0f172a,color:#0f172a
```

1. **Encoder (`src/encoder.py` — `CNNEncoder`):**
   - Uses `torchvision.models.resnet50` truncated before `avgpool` and `fc`, followed by `AdaptiveAvgPool2d((14, 14))` to produce a $196 \times 2048$ spatial feature grid per image.
   - Keeps backbone weights frozen by default; optionally unfreezes `layer4` for fine-tuning (`fine_tune=True`).
   - Supports `pretrained=False` during inference/evaluation so loading `best_model.pth` does not trigger redundant ImageNet weight downloads.

2. **Attention (`src/attention.py` — `BahdanauAttention`):**
   - Computes additive alignment scores between the 196 spatial locations $a_i$ and the previous decoder hidden state $h_{t-1}$:

      ```math
      e_{t,i} = v_a^\top \text{ReLU}(W_e a_i + W_d h_{t-1}), \quad \alpha_t = \text{softmax}(e_t)
      ```

   - Produces the weighted spatial context vector $z_t = \sum_{i=1}^{196} \alpha_{t,i} a_i$ and attention weights $\alpha_t \in \mathbb{R}^{196}$.

3. **Decoder (`src/decoder.py` — `LSTMDecoderWithAttention`):**
   - Initializes $(h_0, c_0)$ via linear projections of the mean spatial features $\frac{1}{196}\sum_i a_i$.
   - Embeds input tokens into $512$-dimensional vectors, computes a learned sigmoid context gate $\beta_t = \sigma(W_\beta h_{t-1})$ applied to $z_t$, and steps a $512$-dimensional `nn.LSTMCell` with dropout ($0.5$) before projecting to vocabulary logits.
   - Trained with packed `CrossEntropyLoss(ignore_index=0)` plus doubly stochastic attention regularization ($\alpha_c = 1.0$):

      ```math
      \mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha_c \cdot \mathbb{E}\left[\left(1 - \sum_{t} \alpha_{t,i}\right)^2\right]
      ```

4. **Inference (`src/model.py`):**
   - **Greedy Decoding:** Selects the highest-probability token at each step up to `max_len`.
   - **Length-Normalized Beam Search:** Maintains $k$ active hypotheses (default $k=3$) ranked by $\text{score} = \frac{\log P(y)}{\vert{}y\vert{}^\alpha}$ and returns both the winning caption and aligned $(T, 14, 14)$ attention maps.

---

## Experimental Results (Flickr8k Test Split — 1,000 Images, Beam Size = 3)

### Training Summary
- **Vocabulary:** `3,513` tokens (`min_word_freq=3`, including `<pad>`, `<start>`, `<end>`, `<unk>`)
- **Dataset Splits:** `6,000` training images (`30,000` caption pairs), `1,000` validation images, `1,000` test images
- **Best Checkpoint:** **Epoch 13** with Validation BLEU-4 = **`0.2590`** (`outputs/training_history.json`)

### Test Set Metrics (`outputs/test_evaluation.json`)

| Metric | Test Score (`beam_size = 3`) |
| :--- | :---: |
| **BLEU-1** | **0.6514** |
| **BLEU-2** | **0.4838** |
| **BLEU-3** | **0.3457** |
| **BLEU-4** | **0.2403** |
| **METEOR** | **0.4552** |

### Artifacts & Qualitative Attention Visualizations
- **`outputs/training_history.json`**: Per-epoch training loss, validation loss, validation BLEU-4, and decoder learning rate across all 20 epochs.
- **`outputs/test_evaluation.json`**: Corpus BLEU-1–4 and METEOR scores along with ground-truth vs. predicted captions for sample test images.
- **`outputs/sample_attentions/`**: Word-by-word spatial attention grids generated during evaluation (`zoom` bicubic upsampling + Gaussian smoothing):

| Predicted Caption | Spatial Attention Grid |
| :--- | :--- |
| *"a brown dog running through the grass"* | ![Attention Grid 0](outputs/sample_attentions/attention_0_2509824208_247aca3ea3.png) |
| *"a man in a red helmet is riding a bike on a ledge"* | ![Attention Grid 1](outputs/sample_attentions/attention_1_3613424631_3ae537624f.png) |
| *"a black dog is laying on the ground"* | ![Attention Grid 2](outputs/sample_attentions/attention_2_2774362575_7543b8bf19.png) |
| *"a tan dog running on the sand"* | ![Attention Grid 3](outputs/sample_attentions/attention_3_240583223_e26e17ee96.png) |
| *"a man and a woman are standing in front of a store"* | ![Attention Grid 4](outputs/sample_attentions/attention_4_309238565_2d5d8dc8bf.png) |

---

## Repository Structure

```text
image-captioning-cnn-lstm/
├── app/
│   └── app.py                        # Interactive Streamlit demo & attention visualizer
├── checkpoints/                      # Saved model weights (best_model.pth) & vocab.json
├── configs/
│   └── config.yaml                   # Paths, data, model, and training hyperparameters
├── outputs/
│   ├── sample_attentions/            # Word-by-word attention heatmap PNGs
│   ├── test_evaluation.json          # Test metrics (BLEU-1..4, METEOR) & sample predictions
│   └── training_history.json         # Epoch-by-epoch training & validation metrics
├── src/
│   ├── __init__.py
│   ├── attention.py                  # Bahdanau additive soft attention module
│   ├── dataset.py                    # Flickr8k loader, transforms, and collate_fn
│   ├── decoder.py                    # Context-gated LSTM decoder with attention
│   ├── encoder.py                    # ResNet-50 spatial feature extractor (14×14×2048)
│   ├── evaluate.py                   # Test-set evaluation (BLEU-1..4, METEOR) & plotting
│   ├── model.py                      # End-to-end model + Greedy & Beam Search decoding
│   ├── train.py                      # Training loop, LR scheduling, checkpointing
│   ├── visualize.py                  # Attention overlay rendering with Matplotlib/SciPy
│   └── vocab.py                      # Tokenizer, Vocabulary builder, JSON save/load
├── requirements.txt                  # Python dependencies
└── README.md
```

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/Pulak5/Image_captioning_using_CNN-LSTM.git](https://github.com/Pulak5/Image_captioning_using_CNN-LSTM.git)
cd Image_captioning_using_CNN-LSTM
```

### 2. Create a Python 3.10+ Environment
Using `venv`:
```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```
Or using Conda:
```bash
conda create -n image-captioning python=3.10 -y
conda activate image-captioning
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK WordNet Resources (Required for METEOR)
```bash
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## Dataset Preparation (Flickr8k)

Place the Flickr8k dataset under `data/flickr8k/`. The data loader in `src/dataset.py` automatically detects both standard directory layouts:

1. **Kaggle Format (default in `configs/config.yaml`):**
   - Images: `data/flickr8k/Images/*.jpg`
   - Captions: `data/flickr8k/captions.txt` (CSV with `image,caption` header)
2. **Classic Format:**
   - Images: `data/flickr8k/Flicker8k_Dataset/*.jpg`
   - Captions: `data/flickr8k/Flickr8k.token.txt`
   - Optional official split files: `Flickr_8k.trainImages.txt`, `Flickr_8k.devImages.txt`, `Flickr_8k.testImages.txt`

If the official split files are not present, `load_flickr8k_splits()` generates a deterministic **6,000 / 1,000 / 1,000** (train / val / test) split using `seed: 42`.

---

## Pretrained Model Weights

Pretrained Flickr8k weights (`best_model.pth`) and the corresponding vocabulary (`vocab.json`) are hosted on Hugging Face Hub:

- **Model Repository:** [Pulak15/flickr8k-cnn-lstm-attention](https://huggingface.co/Pulak15/flickr8k-cnn-lstm-attention)

You do **not** need to download the weights manually. Running either `streamlit run app/app.py` or `python -m src.evaluate` automatically fetches `best_model.pth` and `vocab.json` into `checkpoints/` on first run if they are not already present locally.

---

## Usage Guide

### 1. Training
Train the model from scratch using `configs/config.yaml`:
```bash
python -m src.train --config configs/config.yaml --fine_tune
```

**CLI Flags:**
- `--config`: Path to the YAML configuration file (default: `configs/config.yaml`).
- `--fine_tune`: Unfreeze ResNet-50 `layer4` from Epoch 1 (otherwise `fine_tune_encoder` / `fine_tune_from_epoch` in `configs/config.yaml` governs encoder unfreezing).
- `--resume`: Path to a saved checkpoint (e.g., `--resume checkpoints/latest_checkpoint.pth`) to resume training state, optimizer, and epoch history.

Checkpoints (`best_model.pth`, `latest_checkpoint.pth`, `vocab.json`) are saved to `checkpoints/`, and epoch metrics are written to `outputs/training_history.json`.

### 2. Test-Set Evaluation
Evaluate a trained checkpoint on the 1,000-image Flickr8k test split:
```bash
python -m src.evaluate --config configs/config.yaml --checkpoint checkpoints/best_model.pth
```

**CLI Flags:**
- `--config`: Path to the YAML configuration file (default: `configs/config.yaml`).
- `--checkpoint`: Path to the model checkpoint to evaluate (default: `checkpoints/best_model.pth`).
- `--beam_size`: Optional override for beam width during decoding (defaults to `training.beam_size` in `configs/config.yaml`).

Outputs are saved to `outputs/test_evaluation.json` and `outputs/sample_attentions/`.

### 3. Interactive Streamlit Web App
Launch the Streamlit interface (automatically downloads `checkpoints/best_model.pth` and `checkpoints/vocab.json` from Hugging Face Hub if not already present locally):
```bash
streamlit run app/app.py
```
Upload any `.jpg`, `.jpeg`, or `.png` image to switch between **Beam Search** (adjustable beam width $k$ and length penalty $\alpha$) and **Greedy** decoding, view inference latency, and inspect word-by-word spatial attention maps.

---

## Configuration Reference

Key hyperparameters defined in [`configs/config.yaml`](configs/config.yaml):

| Section | Parameter | Default | Description |
| :--- | :--- | :---: | :--- |
| `data` | `min_word_freq` | `3` | Minimum token frequency to include in vocabulary |
| `data` | `max_caption_len` | `30` | Maximum caption length (tokens) during training/inference |
| `data` | `image_size` | `224` | Input image resolution (`224 × 224`) |
| `data` | `batch_size` | `64` | Mini-batch size for training and validation |
| `data` | `seed` | `42` | Random seed for reproducibility and dataset splitting |
| `model` | `encoder_dim` | `2048` | ResNet-50 spatial feature channel dimension |
| `model` | `attention_dim` | `512` | Hidden dimension of the Bahdanau attention projection |
| `model` | `embed_dim` | `512` | Word embedding dimension |
| `model` | `decoder_dim` | `512` | LSTM decoder hidden state dimension |
| `model` | `dropout` | `0.5` | Dropout probability applied before the output linear layer |
| `training` | `epochs` | `20` | Total training epochs |
| `training` | `encoder_lr` | `1.0e-4` | Adam learning rate for fine-tuned ResNet `layer4` |
| `training` | `decoder_lr` | `4.0e-4` | Adam learning rate for attention and LSTM decoder |
| `training` | `weight_decay` | `1.0e-4` | L2 weight decay coefficient |
| `training` | `grad_clip` | `5.0` | Gradient norm clipping threshold |
| `training` | `alpha_c` | `1.0` | Doubly stochastic attention regularization weight |
| `training` | `fine_tune_from_epoch` | `10` | Epoch at which to unfreeze encoder `layer4` (when enabled) |
| `training` | `beam_size` | `3` | Default beam width for validation and test evaluation |