from __future__ import annotations

import torch
import torch.nn as nn

from src.attention import BahdanauAttention


class LSTMDecoderWithAttention(nn.Module):
    """LSTM caption decoder with Bahdanau attention and soft context gating."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        decoder_dim: int = 512,
        encoder_dim: int = 2048,
        attention_dim: int = 512,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.encoder_dim = encoder_dim
        self.attention_dim = attention_dim

        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(p=dropout)
        self.decode_step = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim, bias=True)

        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim)
        self.sigmoid = nn.Sigmoid()
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_hidden_state(
        self, encoder_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize LSTM (h, c) from mean spatial encoder features."""
        mean_encoder_out = encoder_out.mean(dim=1)  # (B, encoder_dim)
        h = self.init_h(mean_encoder_out)  # (B, decoder_dim)
        c = self.init_c(mean_encoder_out)  # (B, decoder_dim)
        return h, c

    def forward(
        self,
        encoder_out: torch.Tensor,
        encoded_captions: torch.Tensor,
        caption_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor, torch.Tensor]:
        """Teacher-forced forward pass over a batch of padded captions.

        Args:
            encoder_out: Encoded image features of shape (B, 196, encoder_dim).
            encoded_captions: Padded token IDs of shape (B, max_len).
            caption_lengths: Actual lengths of each caption of shape (B,).

        Returns:
            predictions: Logits of shape (B, max(decode_lengths), vocab_size).
            encoded_captions: Captions sorted by descending length.
            decode_lengths: List of active decoding steps per sample.
            alphas: Attention maps of shape (B, max(decode_lengths), 196).
            sort_ind: Permutation indices used to sort the batch.
        """
        batch_size = encoder_out.size(0)
        num_pixels = encoder_out.size(1)

        # Sort batch by decreasing caption length for packed sequence processing
        caption_lengths, sort_ind = caption_lengths.sort(dim=0, descending=True)
        encoder_out = encoder_out[sort_ind]
        encoded_captions = encoded_captions[sort_ind]

        embeddings = self.embedding(encoded_captions)  # (B, max_len, embed_dim)
        h, c = self.init_hidden_state(encoder_out)

        # Exclude <end> token from input steps
        decode_lengths = (caption_lengths - 1).tolist()
        max_decode_len = max(decode_lengths)

        predictions = torch.zeros(
            batch_size,
            max_decode_len,
            self.vocab_size,
            device=encoder_out.device,
        )
        alphas = torch.zeros(
            batch_size,
            max_decode_len,
            num_pixels,
            device=encoder_out.device,
        )

        for t in range(max_decode_len):
            batch_size_t = sum(length > t for length in decode_lengths)
            context, alpha = self.attention(
                encoder_out[:batch_size_t], h[:batch_size_t]
            )
            gate = self.sigmoid(self.f_beta(h[:batch_size_t]))
            context = gate * context

            lstm_input = torch.cat(
                [embeddings[:batch_size_t, t, :], context], dim=1
            )
            h, c = self.decode_step(
                lstm_input, (h[:batch_size_t], c[:batch_size_t])
            )
            preds = self.fc(self.dropout(h))
            predictions[:batch_size_t, t, :] = preds
            alphas[:batch_size_t, t, :] = alpha

        return predictions, encoded_captions, decode_lengths, alphas, sort_ind
