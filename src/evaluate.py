from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import nltk
import torch
import yaml
from huggingface_hub import hf_hub_download
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from tqdm import tqdm

from src.dataset import Flickr8kDataset, get_transforms, load_flickr8k_splits
from src.model import ImageCaptioningModel
from src.visualize import plot_attention_overlay
from src.vocab import Vocabulary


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
        print(f"Downloading best_model.pth from {repo_id} to {ckpt_path.parent}...")
        hf_hub_download(
            repo_id=repo_id,
            filename="best_model.pth",
            local_dir=str(ckpt_path.parent),
        )

    if not v_path.is_file():
        v_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading vocab.json from {repo_id} to {v_path.parent}...")
        hf_hub_download(
            repo_id=repo_id,
            filename="vocab.json",
            local_dir=str(v_path.parent),
        )


def _ensure_nltk_resources() -> None:
    """Download WordNet resources required for METEOR if missing."""
    for resource, pkg in (
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(pkg, quiet=True)


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate CNN-LSTM Image Captioning model on Flickr8k test set."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--beam_size",
        type=int,
        default=None,
        help="Beam width for decoding (defaults to config value).",
    )
    args = parser.parse_args()

    _ensure_nltk_resources()
    config = load_config(args.config)
    paths_cfg = config["paths"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    beam_size = (
        int(args.beam_size)
        if args.beam_size is not None
        else int(train_cfg["beam_size"])
    )
    max_caption_len = int(data_cfg["max_caption_len"])
    image_size = int(data_cfg["image_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(args.checkpoint)
    vocab_path = checkpoint_path.parent / "vocab.json"
    if not vocab_path.is_file():
        fallback_vocab = Path(paths_cfg["checkpoint_dir"]) / "vocab.json"
        if fallback_vocab.is_file():
            vocab_path = fallback_vocab
    ensure_artifacts_available(checkpoint_path, vocab_path)
    vocab = Vocabulary.load(vocab_path)

    images_dir, captions_map, splits = load_flickr8k_splits(
        data_dir=paths_cfg["data_dir"],
        images_dir=paths_cfg.get("images_dir"),
        captions_file=paths_cfg.get("captions_file"),
        splits_dir=paths_cfg.get("splits_dir"),
        seed=int(data_cfg["seed"]),
    )

    test_dataset = Flickr8kDataset(
        images_dir=images_dir,
        image_filenames=splits["test"],
        captions_map=captions_map,
        vocab=vocab,
        transform=get_transforms("test", image_size=image_size),
        max_caption_len=max_caption_len,
        unique_images_only=True,
    )

    model = ImageCaptioningModel(
        vocab_size=len(vocab),
        encoder_dim=int(model_cfg["encoder_dim"]),
        attention_dim=int(model_cfg["attention_dim"]),
        embed_dim=int(model_cfg["embed_dim"]),
        decoder_dim=int(model_cfg["decoder_dim"]),
        dropout=float(model_cfg["dropout"]),
        fine_tune_encoder=False,
        pretrained=False,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    output_dir = Path(paths_cfg["output_dir"])
    sample_att_dir = output_dir / "sample_attentions"
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_att_dir.mkdir(parents=True, exist_ok=True)

    references: list[list[list[str]]] = []
    hypotheses: list[list[str]] = []
    meteor_scores: list[float] = []
    sample_predictions: list[dict[str, Any]] = []

    for idx in tqdm(range(len(test_dataset)), desc="Evaluating Test Set"):
        image_tensor, _, _, all_refs, img_name = test_dataset[idx]
        pred_words, alphas = model.generate_caption_beam_search(
            image=image_tensor,
            vocab=vocab,
            beam_size=beam_size,
            max_len=max_caption_len,
            device=device,
        )

        cleaned_refs = [Vocabulary.clean_text(ref) for ref in all_refs]
        references.append(cleaned_refs)
        hypotheses.append(pred_words)
        meteor_scores.append(float(meteor_score(cleaned_refs, pred_words)))

        if len(sample_predictions) < 10:
            sample_predictions.append(
                {
                    "image_filename": img_name,
                    "ground_truth_captions": all_refs,
                    "predicted_caption": " ".join(pred_words),
                }
            )

        if idx < 5:
            fig = plot_attention_overlay(
                image_path_or_pil=images_dir / img_name,
                words=pred_words,
                alphas=alphas,
                save_path=sample_att_dir / f"attention_{idx}_{Path(img_name).stem}.png",
                image_size=image_size,
            )
            plt.close(fig)

    smooth_fn = SmoothingFunction().method1
    bleu1 = float(
        corpus_bleu(
            references, hypotheses, weights=(1.0, 0, 0, 0), smoothing_function=smooth_fn
        )
    )
    bleu2 = float(
        corpus_bleu(
            references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth_fn
        )
    )
    bleu3 = float(
        corpus_bleu(
            references,
            hypotheses,
            weights=(1 / 3, 1 / 3, 1 / 3, 0),
            smoothing_function=smooth_fn,
        )
    )
    bleu4 = float(
        corpus_bleu(
            references,
            hypotheses,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smooth_fn,
        )
    )
    avg_meteor = float(sum(meteor_scores) / max(1, len(meteor_scores)))

    metrics = {
        "num_test_images": len(test_dataset),
        "beam_size": beam_size,
        "BLEU-1": round(bleu1, 4),
        "BLEU-2": round(bleu2, 4),
        "BLEU-3": round(bleu3, 4),
        "BLEU-4": round(bleu4, 4),
        "METEOR": round(avg_meteor, 4),
    }

    print("\n=== Test Set Evaluation Results ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    report = {
        "metrics": metrics,
        "sample_predictions": sample_predictions,
    }
    eval_path = output_dir / "test_evaluation.json"
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved evaluation report to {eval_path}")
    print(f"Saved attention visualizations to {sample_att_dir}")


if __name__ == "__main__":
    main()
