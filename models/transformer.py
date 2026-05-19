from typing import Optional

import torch
from torch import nn, Tensor
from models.base import ArchetypeModel


class AttentionOnlyEncoderLayer(nn.Module):
    """Transformer encoder layer with the FFN removed (Bermeitinger et al., 2024)."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        attn_out = self.self_attn(
            src, src, src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            is_causal=is_causal,
        )[0]
        return self.norm(src + self.dropout(attn_out))


class Transformer(ArchetypeModel):
    """
    Minimal Transformer encoder for binary classification of flat feature vectors.

    Tokenization: reshape (B, input_dim) → (B, n_tokens, token_dim) where
    token_dim = input_dim // n_tokens. Each token is projected to d_model.
    A learned [CLS] token is prepended; after n_layers of self-attention the
    CLS output (position 0) is passed to the linear classifier.

    CLS pooling avoids the mean-pooling dilution problem: on tasks where only 2
    out of n_tokens carry signal, mean pooling averages in (n_tokens-2) noise
    tokens and weakens the gradient signal reaching the classification head.
    """

    def __init__(
        self,
        input_dim: int,
        n_tokens: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dim_feedforward: int,
        learning_rate: float,
        weight_decay: float,
        dropout: float = 0.1,
        use_mlp: bool = True,
    ) -> None:
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay)
        self.save_hyperparameters()

        assert input_dim % n_tokens == 0, "input_dim must be divisible by n_tokens"
        token_dim = input_dim // n_tokens

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.input_proj = nn.Linear(token_dim, d_model)
        if not use_mlp or dim_feedforward == 0:
            encoder_layer = AttentionOnlyEncoderLayer(
                d_model=d_model, nhead=n_heads, dropout=dropout,
            )
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
            )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        B = x.size(0)
        n_tokens = self.hparams.n_tokens
        x = x.float().view(B, n_tokens, -1)              # (B, n_tokens, token_dim)
        x = self.input_proj(x)                            # (B, n_tokens, d_model)
        cls = self.cls_token.expand(B, -1, -1)            # (B, 1, d_model)
        x = torch.cat([cls, x], dim=1)                    # (B, n_tokens+1, d_model)
        x = self.encoder(x)                               # (B, n_tokens+1, d_model)
        return self.classifier(x[:, 0, :])                # (B, 1)  — CLS output
