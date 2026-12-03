import torch
import torch.nn as nn
from pathlib import Path

from multi_head_attention1 import MultiHeadSelfAttention
from add_norm import AddNorm
from feed_forward import PositionWiseFeedForward


class TransformerEncoderBlock(nn.Module):
    """
    Complete Transformer Encoder Block.

    1. Multi-Head Self-Attention
    2. First Add & Norm
    3. Feed-Forward Network
    4. Second Add & Norm
    """

    def __init__(
        self,
        d_model=128,
        num_heads=4,
        d_ff=512,
        dropout=0.1
    ):
        super().__init__()

        self.attention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        self.add_norm1 = AddNorm(
            d_model=d_model,
            dropout=dropout
        )

        self.feed_forward = PositionWiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )

        self.add_norm2 = AddNorm(
            d_model=d_model,
            dropout=dropout
        )

    def forward(self, x, padding_mask=None):
        attention_output, attention_weights = self.attention(
            x,
            padding_mask
        )

        x = self.add_norm1(x, attention_output)

        feed_forward_output = self.feed_forward(x)

        output = self.add_norm2(x, feed_forward_output)

        return output, attention_weights


def find_embedding_tensor(data):
    """
    Extract an embedding tensor from a saved tensor or dictionary.
    """

    if torch.is_tensor(data):
        if data.ndim == 2:
            return data.unsqueeze(0)

        if data.ndim == 3:
            return data

    if isinstance(data, dict):
        preferred_keys = [
            "sample_embeddings",
            "embeddings",
            "embedding",
            "output"
        ]

        for key in preferred_keys:
            if key in data:
                result = find_embedding_tensor(data[key])

                if result is not None:
                    return result

        for value in data.values():
            result = find_embedding_tensor(value)

            if result is not None:
                return result

    if isinstance(data, (list, tuple)):
        for value in data:
            result = find_embedding_tensor(value)

            if result is not None:
                return result

    return None


if __name__ == "__main__":
    torch.manual_seed(42)

    BASE_DIR = Path(__file__).resolve().parent.parent
    EMBEDDING_FILE = (
        BASE_DIR
        / "embeddings"
        / "output"
        / "sample_embeddings.pt"
    )

    if EMBEDDING_FILE.exists():
        saved_data = torch.load(
            EMBEDDING_FILE,
            map_location="cpu"
        )

        embeddings = find_embedding_tensor(saved_data)

        if embeddings is None:
            raise ValueError(
                "Could not find a 2D or 3D embedding tensor "
                "inside sample_embeddings.pt"
            )

        print("Loaded embeddings:", EMBEDDING_FILE)
        print("Embedding input shape:", embeddings.shape)

    else:
        print("Sample embeddings not found.")
        print("Running encoder with demonstration input.")

        embeddings = torch.randn(1, 20, 128)

    encoder = TransformerEncoderBlock(
        d_model=128,
        num_heads=4,
        d_ff=512,
        dropout=0.1
    )

    encoder.eval()

    with torch.no_grad():
        output, attention_weights = encoder(embeddings)

    print("Attention weights shape:", attention_weights.shape)
    print("Encoder output shape:", output.shape)
    print("Transformer Encoder Block completed.")
