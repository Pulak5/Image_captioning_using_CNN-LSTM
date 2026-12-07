from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import get_transforms
from src.model import ImageCaptioningModel
from src.visualize import plot_attention_overlay
from src.vocab import Vocabulary


st.set_page_config(
    page_title="Image Captioning — CNN-LSTM + Bahdanau Attention",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(128, 128, 128, 0.2);
        }
        [data-testid="stFileUploaderDropzone"] {
            border-radius: 12px;
        }
        .caption-card {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
        }
        .caption-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-color);
            opacity: 0.68;
            margin-bottom: 0.5rem;
        }
        .caption-text {
            font-size: 1.35rem;
            font-weight: 600;
            line-height: 1.45;
            color: var(--text-color);
            margin-bottom: 1.25rem;
        }
        .metrics-row {
            display: flex;
            gap: 1.5rem;
            border-top: 1px solid rgba(128, 128, 128, 0.2);
            padding-top: 1rem;
        }
        .metric-item {
            font-variant-numeric: tabular-nums;
        }
        .metric-name {
            font-size: 0.75rem;
            color: var(--text-color);
            opacity: 0.68;
        }
        .metric-val {
            font-size: 1.05rem;
            font-weight: 600;
            color: var(--text-color);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


HF_REPO_ID = "Pulak15/flickr8k-cnn-lstm-attention"


def ensure_artifacts_available(
    checkpoint_path: str | Path,
    vocab_path: str | Path,
    repo_id: str = HF_REPO_ID,
) -> None:
    """Download pretrained checkpoint and vocabulary from Hugging Face Hub if missing."""
    ckpt_path = Path(checkpoint_path)
    v_path = Path(vocab_path)

    if not ckpt_path.is_file():
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename="best_model.pth",
            local_dir=str(ckpt_path.parent),
        )

    if not v_path.is_file():
        v_path.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=repo_id,
            filename="vocab.json",
            local_dir=str(v_path.parent),
        )


@st.cache_resource(show_spinner="Loading model checkpoint and vocabulary...")
def load_model_and_vocab(
    checkpoint_path_str: str,
) -> tuple[ImageCaptioningModel, Vocabulary, int, torch.device]:
    checkpoint_path = Path(checkpoint_path_str)
    vocab_path = checkpoint_path.parent / "vocab.json"
    if not vocab_path.is_file():
        fallback_vocab = PROJECT_ROOT / "checkpoints" / "vocab.json"
        if fallback_vocab.is_file():
            vocab_path = fallback_vocab

    ensure_artifacts_available(checkpoint_path, vocab_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocabulary.load(vocab_path)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    model = ImageCaptioningModel(
        vocab_size=len(vocab),
        encoder_dim=int(model_cfg.get("encoder_dim", 2048)),
        attention_dim=int(model_cfg.get("attention_dim", 512)),
        embed_dim=int(model_cfg.get("embed_dim", 512)),
        decoder_dim=int(model_cfg.get("decoder_dim", 512)),
        dropout=float(model_cfg.get("dropout", 0.5)),
        fine_tune_encoder=False,
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    max_caption_len = int(data_cfg.get("max_caption_len", 30))
    return model, vocab, max_caption_len, device


def main() -> None:
    st.title("Image Captioning with Bahdanau Attention")
    st.caption(
        "ResNet-50 spatial encoder + LSTM decoder with additive soft attention trained on Flickr8k."
    )

    with st.sidebar:
        st.header("Inference Controls")
        checkpoint_input = st.text_input(
            "Checkpoint Path",
            value="checkpoints/best_model.pth",
            help="Path to a trained .pth checkpoint file.",
        )
        decoding_strategy = st.radio(
            "Decoding Strategy",
            options=["Beam Search", "Greedy"],
            index=0,
        )
        beam_width = st.slider(
            "Beam Width",
            min_value=1,
            max_value=5,
            value=3,
            disabled=(decoding_strategy == "Greedy"),
        )
        length_penalty = st.slider(
            "Length Penalty (α)",
            min_value=0.0,
            max_value=1.5,
            value=0.7,
            step=0.1,
            disabled=(decoding_strategy == "Greedy"),
        )

    uploaded_file = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("Upload an image above to generate a caption and inspect attention maps.")
        return

    checkpoint_path = Path(checkpoint_input)
    vocab_path = checkpoint_path.parent / "vocab.json"
    if not checkpoint_path.is_file() or not vocab_path.is_file():
        with st.spinner("Downloading pretrained checkpoint from Hugging Face Hub..."):
            ensure_artifacts_available(checkpoint_path, vocab_path)

    try:
        model, vocab, max_len, device = load_model_and_vocab(checkpoint_input)
    except Exception as exc:
        st.error(str(exc))
        return

    pil_image = Image.open(uploaded_file).convert("RGB")
    transform = get_transforms("val", image_size=224)
    image_tensor = transform(pil_image)

    start_time = time.perf_counter()
    if decoding_strategy == "Beam Search":
        words, alphas = model.generate_caption_beam_search(
            image=image_tensor,
            vocab=vocab,
            beam_size=beam_width,
            max_len=max_len,
            length_penalty=length_penalty,
            device=device,
        )
    else:
        words, alphas = model.generate_caption_greedy(
            image=image_tensor,
            vocab=vocab,
            max_len=max_len,
            device=device,
        )
    latency_ms = (time.perf_counter() - start_time) * 1000.0
    caption_text = " ".join(words).capitalize() + ("." if words else "")

    col_img, col_cap = st.columns([1, 1.15], gap="large")
    with col_img:
        st.image(pil_image, caption="Uploaded Image", width="stretch")

    with col_cap:
        strategy_label = (
            f"Beam Search (k={beam_width})"
            if decoding_strategy == "Beam Search"
            else "Greedy"
        )
        st.markdown(
            f"""
            <div class="caption-card">
                <div class="caption-label">Generated Caption</div>
                <div class="caption-text">{caption_text or "No caption generated."}</div>
                <div class="metrics-row">
                    <div class="metric-item">
                        <div class="metric-name">Strategy</div>
                        <div class="metric-val">{strategy_label}</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-name">Tokens</div>
                        <div class="metric-val">{len(words)}</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-name">Latency</div>
                        <div class="metric-val">{latency_ms:.1f} ms</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-name">Device</div>
                        <div class="metric-val">{device.type.upper()}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Word-by-Word Bahdanau Attention Visualization")
    with st.expander("Inspect Spatial Attention Maps", expanded=True):
        fig = plot_attention_overlay(
            image_path_or_pil=pil_image,
            words=words,
            alphas=alphas,
            image_size=224,
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)


if __name__ == "__main__":
    main()
