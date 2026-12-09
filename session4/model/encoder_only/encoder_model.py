import sys
from pathlib import Path

import torch
import torch.nn as nn

# Reuse your own multi-head attention and Add & Norm files (session4/model/attention)
ATTENTION_DIR = Path(__file__).resolve().parents[1] / "attention"
sys.path.insert(0, str(ATTENTION_DIR))

from multi_head_attention1 import MultiHeadSelfAttention
from add_norm import AddNorm


# --------------------------------------------------
# 1. Token + Position Embedding (same class as Embedding.py)
# --------------------------------------------------

class TokenAndPositionEmbedding(nn.Module):

    def __init__(self, vocab_size, d_model, max_seq_len):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids):
        seq_len = input_ids.shape[1]

        if seq_len > self.max_seq_len:
            raise ValueError("Sequence exceeds maximum sequence length")

        token_vectors = self.token_embedding(input_ids)

        positions = torch.arange(seq_len, device=input_ids.device)
        position_vectors = self.position_embedding(positions)

        return token_vectors + position_vectors.unsqueeze(0)


# --------------------------------------------------
# 2. Position-wise Feed-Forward Network
# --------------------------------------------------

class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff, dropout_rate):
        super().__init__()

        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)

        return x


# --------------------------------------------------
# 3. One Encoder Block
#    attention -> Add & Norm -> feed-forward -> Add & Norm
# --------------------------------------------------

class EncoderBlock(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout_rate):
        super().__init__()

        self.attention = MultiHeadSelfAttention(d_model, num_heads)
        self.add_norm_1 = AddNorm(d_model)

        self.feed_forward = FeedForward(d_model, d_ff, dropout_rate)
        self.add_norm_2 = AddNorm(d_model)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, padding_mask=None):

        # Multi-head self-attention, then residual connection + LayerNorm
        attention_output, attention_weights = self.attention(x, padding_mask)
        x = self.add_norm_1(x, self.dropout(attention_output))

        # Feed-forward network, then residual connection + LayerNorm
        feed_forward_output = self.feed_forward(x)
        x = self.add_norm_2(x, self.dropout(feed_forward_output))

        return x, attention_weights


# --------------------------------------------------
# 4. Encoder-Only Transformer (stack of encoder blocks)
# --------------------------------------------------

class EncoderOnlyTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        max_seq_len,
        dropout_rate=0.1
    ):
        super().__init__()

        self.embedding = TokenAndPositionEmbedding(
            vocab_size, d_model, max_seq_len
        )
        self.embedding_dropout = nn.Dropout(dropout_rate)

        self.layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout_rate)
            for _ in range(num_layers)
        ])

    def forward(self, input_ids, attention_mask=None):

        # Token IDs -> embedding vectors
        x = self.embedding_dropout(self.embedding(input_ids))

        # Pass through every encoder block
        attention_weights = None

        for layer in self.layers:
            x, attention_weights = layer(x, attention_mask)

        # x is the final context vector for every position
        if attention_weights is not None:
            attention_weights = attention_weights.detach()

        return x, attention_weights


# --------------------------------------------------
# 5. Standalone shape test
# --------------------------------------------------

if __name__ == "__main__":

    model = EncoderOnlyTransformer(
        vocab_size=8000,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=2,
        max_seq_len=1179,
        dropout_rate=0.1
    )

    input_ids = torch.randint(5, 8000, (2, 64))

    attention_mask = torch.ones(2, 64, dtype=torch.long)
    attention_mask[1, 40:] = 0          # second sequence has 24 padding positions

    output, attention_weights = model(input_ids, attention_mask)

    parameters = sum(p.numel() for p in model.parameters())

    print("Input IDs shape:", tuple(input_ids.shape))
    print("Encoder output shape:", tuple(output.shape))
    print("Attention weights shape (last layer):", tuple(attention_weights.shape))
    print("Encoder parameters:", f"{parameters:,}")
    print(
        "Attention to padded positions (sequence 2):",
        attention_weights[1, 0, 0, 40:].sum().item()
    )
    print("\nEncoder Test Completed Successfully!")
