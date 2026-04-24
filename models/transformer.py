import math
import torch
from torch import nn
from models.base import ArchetypeModel


class Transformer(ArchetypeModel):
    """
    Minimal Transformer encoder for binary classification of flat feature vectors.

    Tokenization: reshape (B, input_dim) → (B, n_tokens, token_dim) where
    token_dim = input_dim // n_tokens. Each token is projected to d_model,
    then processed by n_layers of self-attention. Mean-pool → linear classifier.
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
    ) -> None:
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay)
        self.save_hyperparameters()

        assert input_dim % n_tokens == 0, "input_dim must be divisible by n_tokens"
        token_dim = input_dim // n_tokens

        self.input_proj = nn.Linear(token_dim, d_model)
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
        x = x.float().view(B, n_tokens, -1)   # (B, n_tokens, token_dim)
        x = self.input_proj(x)                 # (B, n_tokens, d_model)
        x = self.encoder(x)                    # (B, n_tokens, d_model)
        x = x.mean(dim=1)                      # (B, d_model)  — mean pool
        return self.classifier(x)              # (B, 1)
