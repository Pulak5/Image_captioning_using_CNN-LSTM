from __future__ import annotations

import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    """Additive (Bahdanau) soft attention over spatial image features."""

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        attention_dim: int,
    ) -> None:
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute attention context vector and spatial weights.

        Args:
            encoder_out: Spatial features of shape (B, 196, encoder_dim).
            decoder_hidden: Previous LSTM hidden state of shape (B, decoder_dim).

        Returns:
            context: Weighted encoder features of shape (B, encoder_dim).
            alpha: Attention weights of shape (B, 196).
        """
        att1 = self.encoder_att(encoder_out)  # (B, 196, attention_dim)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)  # (B, 1, attention_dim)
        att = self.full_att(self.relu(att1 + att2)).squeeze(2)  # (B, 196)
        alpha = self.softmax(att)  # (B, 196)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (B, encoder_dim)
        return context, alpha
