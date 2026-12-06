from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    Flickr8kDataset,
    collate_fn,
    get_transforms,
    load_flickr8k_splits,
)
from src.model import ImageCaptioningModel
from src.vocab import Vocabulary


def set_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_loss(
    predictions: torch.Tensor,
    encoded_captions: torch.Tensor,
    decode_lengths: list[int],
    alphas: torch.Tensor,
    criterion: nn.CrossEntropyLoss,
    alpha_c: float,
) -> torch.Tensor:
    """Compute packed CrossEntropyLoss + doubly stochastic attention regularization."""
    targets = encoded_captions[:, 1:]
    packed_preds = pack_padded_sequence(
        predictions, decode_lengths, batch_first=True
    ).data
    packed_targets = pack_padded_sequence(
        targets, decode_lengths, batch_first=True
    ).data

    ce_loss = criterion(packed_preds, packed_targets)
    att_reg = alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()
    return ce_loss + att_reg


def train_epoch(
    model: ImageCaptioningModel,
    train_loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    decoder_optimizer: torch.optim.Optimizer,
    encoder_optimizer: torch.optim.Optimizer | None,
    grad_clip: float,
    alpha_c: float,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> float:
    """Run one training epoch and return average loss."""
    model.train()
    running_loss = 0.0
    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{total_epochs} [Train]",
        leave=False,
    )

    for images, captions, caption_lengths, _, _ in progress:
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        caption_lengths = caption_lengths.to(device, non_blocking=True)

        predictions, caps_sorted, decode_lengths, alphas, _ = model(
            images, captions, caption_lengths
        )
        loss = compute_loss(
            predictions, caps_sorted, decode_lengths, alphas, criterion, alpha_c
        )

        decoder_optimizer.zero_grad()
        if encoder_optimizer is not None:
            encoder_optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), grad_clip)
        if encoder_optimizer is not None:
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.encoder.parameters()),
                grad_clip,
            )

        decoder_optimizer.step()
        if encoder_optimizer is not None:
            encoder_optimizer.step()

        loss_val = float(loss.item())
        running_loss += loss_val
        progress.set_postfix(loss=f"{loss_val:.4f}")

    return running_loss / max(1, len(train_loader))


@torch.no_grad()
def validate_epoch(
    model: ImageCaptioningModel,
    val_loss_loader: DataLoader,
    val_eval_dataset: Flickr8kDataset,
    vocab: Vocabulary,
    criterion: nn.CrossEntropyLoss,
    alpha_c: float,
    beam_size: int,
    max_caption_len: int,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    """Compute validation loss and corpus BLEU-4 using beam search."""
    model.eval()
    running_loss = 0.0

    for images, captions, caption_lengths, _, _ in tqdm(
        val_loss_loader,
        desc=f"Epoch {epoch}/{total_epochs} [Val Loss]",
        leave=False,
    ):
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        caption_lengths = caption_lengths.to(device, non_blocking=True)

        predictions, caps_sorted, decode_lengths, alphas, _ = model(
            images, captions, caption_lengths
        )
        loss = compute_loss(
            predictions, caps_sorted, decode_lengths, alphas, criterion, alpha_c
        )
        running_loss += float(loss.item())

    avg_val_loss = running_loss / max(1, len(val_loss_loader))

    references: list[list[list[str]]] = []
    hypotheses: list[list[str]] = []

    for idx in tqdm(
        range(len(val_eval_dataset)),
        desc=f"Epoch {epoch}/{total_epochs} [Val BLEU]",
        leave=False,
    ):
        image_tensor, _, _, all_refs, _ = val_eval_dataset[idx]
        pred_words, _ = model.generate_caption_beam_search(
            image=image_tensor,
            vocab=vocab,
            beam_size=beam_size,
            max_len=max_caption_len,
            device=device,
        )
        cleaned_refs = [Vocabulary.clean_text(ref) for ref in all_refs]
        references.append(cleaned_refs)
        hypotheses.append(pred_words)

    smooth_fn = SmoothingFunction().method1
    bleu4 = float(
        corpus_bleu(
            references,
            hypotheses,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smooth_fn,
        )
    )
    return avg_val_loss, bleu4


def save_checkpoint(
    path: Path,
    model: ImageCaptioningModel,
    decoder_optimizer: torch.optim.Optimizer,
    encoder_optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    best_bleu4: float,
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_bleu4": best_bleu4,
            "model_state_dict": model.state_dict(),
            "decoder_optimizer_state_dict": decoder_optimizer.state_dict(),
            "encoder_optimizer_state_dict": (
                encoder_optimizer.state_dict()
                if encoder_optimizer is not None
                else None
            ),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CNN-LSTM Image Captioning model on Flickr8k."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional path to checkpoint to resume training from.",
    )
    parser.add_argument(
        "--fine_tune",
        action="store_true",
        help="Enable encoder fine-tuning immediately.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.fine_tune:
        config["training"]["fine_tune_encoder"] = True

    paths_cfg = config["paths"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    set_seed(int(data_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_dir = Path(paths_cfg["checkpoint_dir"])
    output_dir = Path(paths_cfg["output_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    images_dir, captions_map, splits = load_flickr8k_splits(
        data_dir=paths_cfg["data_dir"],
        images_dir=paths_cfg.get("images_dir"),
        captions_file=paths_cfg.get("captions_file"),
        splits_dir=paths_cfg.get("splits_dir"),
        seed=int(data_cfg["seed"]),
    )

    vocab_path = checkpoint_dir / "vocab.json"
    if vocab_path.is_file() and args.resume is not None:
        vocab = Vocabulary.load(vocab_path)
    else:
        train_captions = [
            cap for img in splits["train"] for cap in captions_map[img]
        ]
        vocab = Vocabulary(freq_threshold=int(data_cfg["min_word_freq"]))
        vocab.build_vocabulary(train_captions, min_freq=int(data_cfg["min_word_freq"]))
        vocab.save(vocab_path)

    image_size = int(data_cfg["image_size"])
    max_caption_len = int(data_cfg["max_caption_len"])
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])

    train_dataset = Flickr8kDataset(
        images_dir=images_dir,
        image_filenames=splits["train"],
        captions_map=captions_map,
        vocab=vocab,
        transform=get_transforms("train", image_size=image_size),
        max_caption_len=max_caption_len,
    )
    val_loss_dataset = Flickr8kDataset(
        images_dir=images_dir,
        image_filenames=splits["val"],
        captions_map=captions_map,
        vocab=vocab,
        transform=get_transforms("val", image_size=image_size),
        max_caption_len=max_caption_len,
    )
    val_eval_dataset = Flickr8kDataset(
        images_dir=images_dir,
        image_filenames=splits["val"],
        captions_map=captions_map,
        vocab=vocab,
        transform=get_transforms("val", image_size=image_size),
        max_caption_len=max_caption_len,
        unique_images_only=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loss_loader = DataLoader(
        val_loss_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    fine_tune_encoder = bool(train_cfg["fine_tune_encoder"])
    fine_tune_from_epoch = int(train_cfg["fine_tune_from_epoch"])

    model = ImageCaptioningModel(
        vocab_size=len(vocab),
        encoder_dim=int(model_cfg["encoder_dim"]),
        attention_dim=int(model_cfg["attention_dim"]),
        embed_dim=int(model_cfg["embed_dim"]),
        decoder_dim=int(model_cfg["decoder_dim"]),
        dropout=float(model_cfg["dropout"]),
        fine_tune_encoder=fine_tune_encoder,
    ).to(device)

    decoder_optimizer = torch.optim.Adam(
        model.decoder.parameters(),
        lr=float(train_cfg["decoder_lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    encoder_optimizer: torch.optim.Optimizer | None = None
    if fine_tune_encoder:
        encoder_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.encoder.parameters()),
            lr=float(train_cfg["encoder_lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        decoder_optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=Vocabulary.PAD_IDX).to(device)

    start_epoch = 1
    best_bleu4 = 0.0
    history: list[dict[str, float | int]] = []
    history_path = output_dir / "training_history.json"

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        decoder_optimizer.load_state_dict(ckpt["decoder_optimizer_state_dict"])
        if ckpt.get("encoder_optimizer_state_dict") is not None:
            model.encoder.fine_tune(True)
            encoder_optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.encoder.parameters()),
                lr=float(train_cfg["encoder_lr"]),
                weight_decay=float(train_cfg["weight_decay"]),
            )
            encoder_optimizer.load_state_dict(ckpt["encoder_optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_bleu4 = float(ckpt.get("best_bleu4", 0.0))
        if history_path.is_file():
            with history_path.open("r", encoding="utf-8") as f:
                history = json.load(f)

    total_epochs = int(train_cfg["epochs"])
    grad_clip = float(train_cfg["grad_clip"])
    alpha_c = float(train_cfg["alpha_c"])
    beam_size = int(train_cfg["beam_size"])

    print(
        f"Device: {device} | Vocab size: {len(vocab)} | "
        f"Train samples: {len(train_dataset)} | Val images: {len(val_eval_dataset)}"
    )

    for epoch in range(start_epoch, total_epochs + 1):
        if encoder_optimizer is None and epoch >= fine_tune_from_epoch:
            print(f"Epoch {epoch}: Unfreezing ResNet layer4 for fine-tuning.")
            model.encoder.fine_tune(True)
            encoder_optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.encoder.parameters()),
                lr=float(train_cfg["encoder_lr"]),
                weight_decay=float(train_cfg["weight_decay"]),
            )

        train_loss = train_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            decoder_optimizer=decoder_optimizer,
            encoder_optimizer=encoder_optimizer,
            grad_clip=grad_clip,
            alpha_c=alpha_c,
            device=device,
            epoch=epoch,
            total_epochs=total_epochs,
        )

        val_loss, val_bleu4 = validate_epoch(
            model=model,
            val_loss_loader=val_loss_loader,
            val_eval_dataset=val_eval_dataset,
            vocab=vocab,
            criterion=criterion,
            alpha_c=alpha_c,
            beam_size=beam_size,
            max_caption_len=max_caption_len,
            device=device,
            epoch=epoch,
            total_epochs=total_epochs,
        )

        scheduler.step(val_bleu4)
        current_lr = decoder_optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val BLEU-4: {val_bleu4:.4f} | Decoder LR: {current_lr:.2e}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_bleu4": round(val_bleu4, 6),
                "decoder_lr": current_lr,
            }
        )
        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        save_checkpoint(
            path=checkpoint_dir / "latest_checkpoint.pth",
            model=model,
            decoder_optimizer=decoder_optimizer,
            encoder_optimizer=encoder_optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_bleu4=best_bleu4,
            config=config,
        )

        if val_bleu4 > best_bleu4:
            best_bleu4 = val_bleu4
            save_checkpoint(
                path=checkpoint_dir / "best_model.pth",
                model=model,
                decoder_optimizer=decoder_optimizer,
                encoder_optimizer=encoder_optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_bleu4=best_bleu4,
                config=config,
            )
            print(f"  -> Saved new best_model.pth (BLEU-4: {best_bleu4:.4f})")


if __name__ == "__main__":
    main()
