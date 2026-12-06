from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision import transforms

from src.vocab import Vocabulary


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(split: str = "train", image_size: int = 224) -> transforms.Compose:
    """Return torchvision image transforms for train or val/test splits."""
    if split == "train":
        return transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.RandomCrop((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _resolve_images_dir(data_dir: Path, images_dir: str | Path | None) -> Path:
    """Resolve the Flickr8k images directory across Kaggle and classic layouts."""
    if images_dir is not None:
        candidate = Path(images_dir)
        if candidate.is_dir():
            return candidate
    for name in ("Images", "Flicker8k_Dataset", "images"):
        candidate = data_dir / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find Flickr8k images directory in '{data_dir}' or '{images_dir}'."
    )


def _resolve_captions_file(data_dir: Path, captions_file: str | Path | None) -> Path:
    """Resolve the Flickr8k captions file across Kaggle and classic layouts."""
    if captions_file is not None:
        candidate = Path(captions_file)
        if candidate.is_file():
            return candidate
    for name in ("captions.txt", "Flickr8k.token.txt", "Flickr8k.lemma.token.txt"):
        candidate = data_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find Flickr8k captions file in '{data_dir}' or '{captions_file}'."
    )


def parse_flickr8k_captions(captions_file: str | Path) -> dict[str, list[str]]:
    """Parse either Kaggle `captions.txt` or classic `Flickr8k.token.txt`.

    Returns:
        Mapping from image filename (e.g. '1000268201_693b08cb0e.jpg') to its list
        of raw caption strings.
    """
    path = Path(captions_file)
    captions_map: dict[str, list[str]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        first_line = f.readline()
        f.seek(0)

        # Classic format: `1000268201_693b08cb0e.jpg#0\tA child in a pink dress...`
        if "\t" in first_line and "#" in first_line.split("\t", 1)[0]:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                img_token, caption = parts
                img_name = img_token.split("#", 1)[0].strip()
                caption = caption.strip()
                if img_name and caption:
                    captions_map[img_name].append(caption)
        else:
            # Kaggle CSV format: `image,caption` header followed by rows
            reader = csv.reader(f)
            header = next(reader, None)
            if header is not None and not (
                len(header) >= 2
                and header[0].strip().lower() == "image"
                and header[1].strip().lower() == "caption"
            ):
                # First row was actually data (no header)
                img_name = header[0].strip()
                caption = header[1].strip() if len(header) > 1 else ""
                if img_name and caption:
                    captions_map[img_name].append(caption)

            for row in reader:
                if len(row) < 2:
                    continue
                img_name = row[0].strip()
                caption = ",".join(row[1:]).strip()
                if img_name and caption:
                    captions_map[img_name].append(caption)

    if not captions_map:
        raise ValueError(f"No captions parsed from '{path}'.")
    return dict(captions_map)


def _read_split_file(split_path: Path) -> list[str]:
    """Read image filenames from a Flickr8k split text file."""
    with split_path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_flickr8k_splits(
    data_dir: str | Path,
    images_dir: str | Path | None = None,
    captions_file: str | Path | None = None,
    splits_dir: str | Path | None = None,
    seed: int = 42,
) -> tuple[Path, dict[str, list[str]], dict[str, list[str]]]:
    """Load Flickr8k captions and deterministic train/val/test image splits.

    Uses official `Flickr_8k.{train,dev,test}Images.txt` files when present;
    otherwise deterministically splits unique image filenames into 6,000 train /
    1,000 val / 1,000 test using `seed`.
    """
    data_path = Path(data_dir)
    resolved_images_dir = _resolve_images_dir(data_path, images_dir)
    resolved_captions_file = _resolve_captions_file(data_path, captions_file)
    captions_map = parse_flickr8k_captions(resolved_captions_file)

    # Keep only images that actually exist on disk
    available_captions_map = {
        img: caps
        for img, caps in captions_map.items()
        if (resolved_images_dir / img).is_file()
    }
    if not available_captions_map:
        raise FileNotFoundError(
            f"None of the captioned images were found in '{resolved_images_dir}'."
        )

    splits_root = Path(splits_dir) if splits_dir is not None else data_path
    train_file = splits_root / "Flickr_8k.trainImages.txt"
    val_file = splits_root / "Flickr_8k.devImages.txt"
    test_file = splits_root / "Flickr_8k.testImages.txt"

    if train_file.is_file() and val_file.is_file() and test_file.is_file():
        splits = {
            "train": [
                img for img in _read_split_file(train_file) if img in available_captions_map
            ],
            "val": [
                img for img in _read_split_file(val_file) if img in available_captions_map
            ],
            "test": [
                img for img in _read_split_file(test_file) if img in available_captions_map
            ],
        }
    else:
        unique_images = sorted(available_captions_map.keys())
        rng = random.Random(seed)
        rng.shuffle(unique_images)

        total = len(unique_images)
        if total >= 8000:
            n_train, n_val, n_test = 6000, 1000, 1000
        else:
            n_val = max(1, int(total * 0.125))
            n_test = max(1, int(total * 0.125))
            n_train = max(1, total - n_val - n_test)

        splits = {
            "train": unique_images[:n_train],
            "val": unique_images[n_train : n_train + n_val],
            "test": unique_images[n_train + n_val : n_train + n_val + n_test],
        }

    return resolved_images_dir, available_captions_map, splits


class Flickr8kDataset(Dataset):
    """PyTorch Dataset for Flickr8k image-caption pairs."""

    def __init__(
        self,
        images_dir: str | Path,
        image_filenames: list[str],
        captions_map: dict[str, list[str]],
        vocab: Vocabulary,
        transform: Callable | None = None,
        max_caption_len: int = 30,
        unique_images_only: bool = False,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.captions_map = captions_map
        self.vocab = vocab
        self.transform = transform
        self.max_caption_len = max_caption_len

        self.samples: list[tuple[str, str]] = []
        for img_name in image_filenames:
            img_captions = captions_map.get(img_name, [])
            if not img_captions:
                continue
            if unique_images_only:
                self.samples.append((img_name, img_captions[0]))
            else:
                for caption in img_captions:
                    self.samples.append((img_name, caption))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, list[str], str]:
        img_name, caption = self.samples[index]
        img_path = self.images_dir / img_name

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = transforms.ToTensor()(image)

        numericalized = self.vocab.numericalize(caption, max_len=self.max_caption_len)
        caption_tensor = torch.tensor(numericalized, dtype=torch.long)
        caption_length = len(numericalized)
        all_references = self.captions_map[img_name]

        return image_tensor, caption_tensor, caption_length, all_references, img_name


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, int, list[str], str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[str]], list[str]]:
    """Dynamically pad captions to the longest caption in the batch."""
    images, captions, lengths, all_captions, img_names = zip(*batch)

    images_tensor = torch.stack(images, dim=0)
    padded_captions = pad_sequence(
        list(captions),
        batch_first=True,
        padding_value=Vocabulary.PAD_IDX,
    )
    lengths_tensor = torch.tensor(lengths, dtype=torch.long)

    return (
        images_tensor,
        padded_captions,
        lengths_tensor,
        list(all_captions),
        list(img_names),
    )
