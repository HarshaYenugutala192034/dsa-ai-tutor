import torch
import torch.nn as nn
from .encoder_block import TransformerEncoderBlock


class TransformerEncoder(nn.Module):
    """
    Stack of Transformer Encoder Blocks.
    Uses your existing TransformerEncoderBlock.
    """

    def __init__(
        self,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=4,
        dropout_rate=0.1
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout_rate=dropout_rate
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, padding_mask=None):
        """
        x: (batch, seq_len, d_model)
        padding_mask: (batch, seq_len)  → True means PAD (matches your MultiHeadSelfAttention)
        """
        attention_weights = []

        for layer in self.layers:
            x, attn = layer(x, padding_mask)
            attention_weights.append(attn)

        return x, attention_weights
