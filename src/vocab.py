from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


class Vocabulary:
    """Word-level vocabulary for image captioning with fixed special tokens."""

    PAD_TOKEN = "<pad>"
    START_TOKEN = "<start>"
    END_TOKEN = "<end>"
    UNK_TOKEN = "<unk>"

    PAD_IDX = 0
    START_IDX = 1
    END_IDX = 2
    UNK_IDX = 3

    def __init__(self, freq_threshold: int = 3) -> None:
        self.freq_threshold = freq_threshold
        self.itos: dict[int, str] = {
            self.PAD_IDX: self.PAD_TOKEN,
            self.START_IDX: self.START_TOKEN,
            self.END_IDX: self.END_TOKEN,
            self.UNK_IDX: self.UNK_TOKEN,
        }
        self.stoi: dict[str, int] = {token: idx for idx, token in self.itos.items()}

    def __len__(self) -> int:
        return len(self.itos)

    @staticmethod
    def clean_text(text: str) -> list[str]:
        """Normalize caption text into cleaned alphabetic word tokens.

        Steps:
        - Lowercase
        - Remove punctuation and non-alphabetic characters (keep spaces)
        - Collapse extra whitespace and split
        - Remove single-character tokens except 'a'
        """
        text = text.lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        tokens = text.strip().split()
        return [tok for tok in tokens if len(tok) > 1 or tok == "a"]

    def build_vocabulary(
        self,
        captions: Iterable[str],
        min_freq: int | None = None,
    ) -> None:
        """Build vocabulary strictly from training captions using frequency threshold."""
        threshold = self.freq_threshold if min_freq is None else min_freq
        self.freq_threshold = threshold

        frequencies: Counter[str] = Counter()
        for caption in captions:
            tokens = self.clean_text(caption)
            frequencies.update(tokens)

        idx = len(self.itos)
        for word in sorted(frequencies.keys()):
            if frequencies[word] >= threshold and word not in self.stoi:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

    def numericalize(self, text: str, max_len: int | None = None) -> list[int]:
        """Convert raw text to token IDs wrapped with <start> and <end>."""
        tokens = self.clean_text(text)
        if max_len is not None:
            # Reserve 2 positions for <start> and <end>
            tokens = tokens[: max(0, max_len - 2)]
        indices = [self.START_IDX]
        indices.extend(self.stoi.get(tok, self.UNK_IDX) for tok in tokens)
        indices.append(self.END_IDX)
        return indices

    def denumericalize(
        self,
        indices: Iterable[int],
        strip_special: bool = True,
    ) -> list[str]:
        """Convert token IDs back into word tokens."""
        special_indices = {self.PAD_IDX, self.START_IDX, self.END_IDX}
        words: list[str] = []
        for idx in indices:
            idx_int = int(idx)
            if idx_int == self.END_IDX and strip_special:
                break
            if strip_special and idx_int in special_indices:
                continue
            words.append(self.itos.get(idx_int, self.UNK_TOKEN))
        return words

    def save(self, path: str | Path) -> None:
        """Persist vocabulary to a JSON file."""
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "freq_threshold": self.freq_threshold,
            "itos": {str(k): v for k, v in self.itos.items()},
        }
        with path_obj.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        """Load vocabulary from a JSON file."""
        path_obj = Path(path)
        with path_obj.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        vocab = cls(freq_threshold=int(payload.get("freq_threshold", 3)))
        itos_raw: dict[str, str] = payload["itos"]
        vocab.itos = {int(k): v for k, v in itos_raw.items()}
        vocab.stoi = {v: k for k, v in vocab.itos.items()}
        return vocab
