import torch
import torch.nn as nn
from pathlib import Path

# Imports for running this file directly from the attention folder
from .multi_head_attention1 import MultiHeadSelfAttention
from .feed_forward import FeedForward
from .add_norm import AddNorm


class TransformerEncoderBlock(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout_rate=0.1):
        super().__init__()

        # Multi-Head Self-Attention
        self.attention = MultiHeadSelfAttention(
            d_model,
            num_heads
        )

        # Feed-Forward Network
        # FeedForward accepts d_model and d_ff only
        self.feed_forward = FeedForward(
            d_model,
            d_ff
        )

        # Residual Connection and Layer Normalization
        self.add_norm1 = AddNorm(d_model)
        self.add_norm2 = AddNorm(d_model)

        # Dropout layers
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, X, padding_mask=None):

        # 1. Multi-Head Self-Attention
        attention_output, attention_weights = self.attention(
            X,
            padding_mask
        )

        # 2. Dropout
        attention_output = self.dropout1(attention_output)

        # 3. Residual Connection and Layer Normalization
        X = self.add_norm1(X, attention_output)

        # 4. Feed-Forward Network
        ff_output = self.feed_forward(X)

        # 5. Dropout
        ff_output = self.dropout2(ff_output)

        # 6. Residual Connection and Layer Normalization
        output = self.add_norm2(X, ff_output)

        return output, attention_weights


def find_embeddings(data):
    """
    Extract a tensor of embeddings from the saved sample file.
    Supports tensor and dictionary formats.
    """

    if torch.is_tensor(data):
        if data.ndim == 2:
            return data.unsqueeze(0)
        if data.ndim == 3:
            return data

    if isinstance(data, dict):

        # Common embedding keys
        for key in (
            "final_embeddings",
            "sample_embeddings",
            "embeddings"
        ):
            if key in data:
                result = find_embeddings(data[key])
                if result is not None:
                    return result

        # Try the first story entry
        if "story_1" in data:
            result = find_embeddings(data["story_1"])
            if result is not None:
                return result

        # Search remaining dictionary values
        for value in data.values():
            result = find_embeddings(value)
            if result is not None:
                return result

    return None


if __name__ == "__main__":

    # Project paths
    BASE_DIR = Path(__file__).resolve().parent.parent

    EMBEDDING_FILE = (
        BASE_DIR
        / "embeddings"
        / "output"
        / "sample_embeddings.pt"
    )

    if not EMBEDDING_FILE.exists():
        raise FileNotFoundError(
            f"Embedding file not found: {EMBEDDING_FILE}"
        )

    # Load saved embeddings
    saved_embeddings = torch.load(
        EMBEDDING_FILE,
        map_location="cpu",
        weights_only=False
    )

    X = find_embeddings(saved_embeddings)

    if X is None:
        raise ValueError(
            "Could not find an embedding tensor "
            "inside sample_embeddings.pt"
        )

    print("Loaded embeddings:", EMBEDDING_FILE)
    print("Embedding input shape:", X.shape)

    # Model configuration
    d_model = X.shape[-1]
    num_heads = 4
    d_ff = 4 * d_model

    # Padding mask: all positions are valid in this sample
    batch_size, seq_len, _ = X.shape
    padding_mask = torch.ones(batch_size, seq_len)

    # Create Transformer Encoder Block
    encoder_block = TransformerEncoderBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        dropout_rate=0.1
    )

    # Evaluation mode disables dropout
    encoder_block.eval()

    # Forward pass
    with torch.no_grad():
        output, attention_weights = encoder_block(
            X,
            padding_mask
        )

    print("Input shape:", tuple(X.shape))
    print("Attention weights shape:", tuple(attention_weights.shape))
    print("Encoder block output shape:", tuple(output.shape))
    print("\nTransformer Encoder Block completed.")
