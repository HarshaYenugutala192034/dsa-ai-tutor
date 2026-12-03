import torch
import torch.nn as nn
import math


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention.

    Input:
        x: (batch_size, sequence_length, d_model)
        padding_mask: (batch_size, sequence_length)
                      True means the position is padding.

    Output:
        output: (batch_size, sequence_length, d_model)
        attention_weights: (batch_size, num_heads, sequence_length, sequence_length)
    """

    def __init__(self, d_model=128, num_heads=4, dropout=0.1):
        super().__init__()

        assert d_model % num_heads == 0, (
            "d_model must be divisible by num_heads"
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.output_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        batch_size, seq_len, _ = x.shape

        x = x.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        )

        return x.transpose(1, 2)

    def forward(self, x, padding_mask=None):
        batch_size, seq_len, _ = x.shape

        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))

        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        if padding_mask is not None:
            padding_mask = padding_mask.to(device=x.device, dtype=torch.bool)

            # True indicates padding; mask those key positions.
            mask = padding_mask[:, None, None, :]
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        context = torch.matmul(attention_weights, v)

        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, self.d_model)

        output = self.output_projection(context)

        return output, attention_weights


if __name__ == "__main__":
    torch.manual_seed(42)

    x = torch.randn(1, 507, 128)

    # Example: final 7 positions are padding.
    padding_mask = torch.zeros(1, 507, dtype=torch.bool)
    padding_mask[:, -7:] = True

    attention = MultiHeadSelfAttention(
        d_model=128,
        num_heads=4
    )

    output, weights = attention(x, padding_mask)

    print("Input shape:", x.shape)
    print("Number of heads:", attention.num_heads)
    print("Attention weights shape:", weights.shape)
    print("Output shape:", output.shape)
    print("Multi-Head Self-Attention completed.")
