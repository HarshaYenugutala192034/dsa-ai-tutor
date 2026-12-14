import torch
import torch.nn as nn
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from decoder.causal_multi_attention import CausalMultiHeadAttention
from attention.feed_forward import FeedForward
from attention.add_norm import AddNorm


class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout_rate=0.1):
        super().__init__()

        self.attention = CausalMultiHeadAttention(d_model, num_heads, dropout_rate)
        self.add_norm1 = AddNorm(d_model, dropout_rate)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.add_norm2 = AddNorm(d_model, dropout_rate)

    def forward(self, x, attention_mask=None):
        # Causal Self-Attention
        attn_output, attention_weights = self.attention(x, attention_mask)
        x = self.add_norm1(x, attn_output)

        # Feed Forward
        ff_output = self.feed_forward(x)
        x = self.add_norm2(x, ff_output)

        return x, attention_weights
