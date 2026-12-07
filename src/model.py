from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.decoder import LSTMDecoderWithAttention
from src.encoder import CNNEncoder
from src.vocab import Vocabulary


class ImageCaptioningModel(nn.Module):
    """End-to-end CNN-LSTM Encoder-Decoder with Bahdanau Attention."""

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = 2048,
        attention_dim: int = 512,
        embed_dim: int = 512,
        decoder_dim: int = 512,
        dropout: float = 0.5,
        fine_tune_encoder: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = CNNEncoder(
            encoded_image_size=14,
            fine_tune=fine_tune_encoder,
            pretrained=pretrained,
        )
        self.decoder = LSTMDecoderWithAttention(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            decoder_dim=decoder_dim,
            encoder_dim=encoder_dim,
            attention_dim=attention_dim,
            dropout=dropout,
        )

    def forward(
        self,
        images: torch.Tensor,
        captions: torch.Tensor,
        caption_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor, torch.Tensor]:
        encoder_out = self.encoder(images)
        return self.decoder(encoder_out, captions, caption_lengths)

    @torch.no_grad()
    def generate_caption_greedy(
        self,
        image: torch.Tensor,
        vocab: Vocabulary,
        max_len: int = 30,
        device: str | torch.device = "cpu",
    ) -> tuple[list[str], np.ndarray]:
        """Generate a caption for a single image using greedy decoding."""
        self.eval()
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(device)

        encoder_out = self.encoder(image)  # (1, 196, encoder_dim)
        h, c = self.decoder.init_hidden_state(encoder_out)

        current_word = torch.tensor([vocab.START_IDX], dtype=torch.long, device=device)
        words: list[str] = []
        alphas_list: list[np.ndarray] = []

        for _ in range(max_len):
            embeddings = self.decoder.embedding(current_word)  # (1, embed_dim)
            context, alpha = self.decoder.attention(encoder_out, h)
            gate = self.decoder.sigmoid(self.decoder.f_beta(h))
            context = gate * context

            h, c = self.decoder.decode_step(
                torch.cat([embeddings, context], dim=1), (h, c)
            )
            logits = self.decoder.fc(h)  # (1, vocab_size)
            logits[:, vocab.PAD_IDX] = -1e9
            logits[:, vocab.START_IDX] = -1e9

            next_word_idx = int(logits.argmax(dim=1).item())
            if next_word_idx == vocab.END_IDX:
                break

            words.append(vocab.itos.get(next_word_idx, vocab.UNK_TOKEN))
            alphas_list.append(alpha.squeeze(0).view(14, 14).cpu().numpy())
            current_word = torch.tensor([next_word_idx], dtype=torch.long, device=device)

        if alphas_list:
            alphas = np.stack(alphas_list, axis=0)
        else:
            alphas = np.empty((0, 14, 14), dtype=np.float32)
        return words, alphas

    @torch.no_grad()
    def generate_caption_beam_search(
        self,
        image: torch.Tensor,
        vocab: Vocabulary,
        beam_size: int = 3,
        max_len: int = 30,
        length_penalty: float = 0.7,
        device: str | torch.device = "cpu",
    ) -> tuple[list[str], np.ndarray]:
        """Generate a caption for a single image using length-normalized Beam Search."""
        self.eval()
        if beam_size <= 1:
            return self.generate_caption_greedy(
                image=image, vocab=vocab, max_len=max_len, device=device
            )

        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(device)

        k = beam_size
        vocab_size = len(vocab)

        encoder_out = self.encoder(image)  # (1, 196, encoder_dim)
        encoder_dim = encoder_out.size(-1)
        num_pixels = encoder_out.size(1)

        # Expand encoder output to k beams
        encoder_out = encoder_out.expand(k, num_pixels, encoder_dim)
        h, c = self.decoder.init_hidden_state(encoder_out)

        k_prev_words = torch.full(
            (k, 1), vocab.START_IDX, dtype=torch.long, device=device
        )
        seqs = k_prev_words
        top_k_scores = torch.zeros(k, 1, device=device)
        seqs_alpha = torch.zeros(k, 0, 14, 14, device=device)

        complete_seqs: list[list[int]] = []
        complete_seqs_alpha: list[torch.Tensor] = []
        complete_seqs_scores: list[float] = []

        for step in range(1, max_len + 1):
            embeddings = self.decoder.embedding(k_prev_words.squeeze(1))  # (k, embed_dim)
            context, alpha = self.decoder.attention(encoder_out, h)
            gate = self.decoder.sigmoid(self.decoder.f_beta(h))
            context = gate * context

            h, c = self.decoder.decode_step(
                torch.cat([embeddings, context], dim=1), (h, c)
            )
            scores = F.log_softmax(self.decoder.fc(h), dim=1)  # (k, vocab_size)
            scores[:, vocab.PAD_IDX] = -1e9
            scores[:, vocab.START_IDX] = -1e9

            scores = top_k_scores.expand_as(scores) + scores  # (k, vocab_size)

            if step == 1:
                top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)

            prev_word_inds = torch.div(top_k_words, vocab_size, rounding_mode="floor")
            next_word_inds = top_k_words % vocab_size

            alpha_reshaped = alpha.view(-1, 1, 14, 14)
            seqs = torch.cat(
                [seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1
            )
            seqs_alpha = torch.cat(
                [seqs_alpha[prev_word_inds], alpha_reshaped[prev_word_inds]], dim=1
            )

            incomplete_inds = [
                ind
                for ind, next_word in enumerate(next_word_inds.tolist())
                if next_word != vocab.END_IDX
            ]
            complete_inds = list(set(range(len(next_word_inds))) - set(incomplete_inds))

            if complete_inds:
                for ind in complete_inds:
                    complete_seqs.append(seqs[ind].tolist())
                    # Exclude attention step for <end> token so len(words) == len(alphas)
                    complete_seqs_alpha.append(seqs_alpha[ind, :-1].cpu())
                    complete_seqs_scores.append(float(top_k_scores[ind].item()))
                k -= len(complete_inds)

            if k == 0:
                break

            seqs = seqs[incomplete_inds]
            seqs_alpha = seqs_alpha[incomplete_inds]
            h = h[prev_word_inds[incomplete_inds]]
            c = c[prev_word_inds[incomplete_inds]]
            encoder_out = encoder_out[prev_word_inds[incomplete_inds]]
            top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
            k_prev_words = next_word_inds[incomplete_inds].unsqueeze(1)

        if complete_seqs:
            # Length-normalized score: log P(y) / (len(y) ** alpha)
            normalized_scores = [
                score / (max(1, len(seq) - 2) ** length_penalty)
                for seq, score in zip(complete_seqs, complete_seqs_scores)
            ]
            best_idx = int(np.argmax(normalized_scores))
            best_seq = complete_seqs[best_idx]
            best_alpha = complete_seqs_alpha[best_idx].numpy()
        else:
            # Fallback to best incomplete beam if none reached <end>
            best_idx = int(top_k_scores.squeeze(1).argmax().item())
            best_seq = seqs[best_idx].tolist()
            best_alpha = seqs_alpha[best_idx].cpu().numpy()

        words = vocab.denumericalize(best_seq, strip_special=True)
        # Ensure exact alignment between generated words and attention maps
        if len(best_alpha) > len(words):
            best_alpha = best_alpha[: len(words)]
        return words, best_alpha
