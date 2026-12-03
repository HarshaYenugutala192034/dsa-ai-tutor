import torch
import torch.nn as nn
from pathlib import Path


# --------------------------------------------------
# 1. Position-wise Feed-Forward Network
# --------------------------------------------------

class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):

        super().__init__()

        # First linear transformation
        self.linear1 = nn.Linear(d_model, d_ff)

        # ReLU activation
        self.relu = nn.ReLU()

        # Second linear transformation
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, X):

        # First linear layer
        hidden = self.linear1(X)

        # Apply ReLU
        hidden = self.relu(hidden)

        # Second linear layer
        output = self.linear2(hidden)

        return output


# --------------------------------------------------
# 2. Load Sample Embeddings
# --------------------------------------------------

def find_embeddings(data):

    if torch.is_tensor(data):
        if data.ndim == 2:
            return data.unsqueeze(0)

        if data.ndim == 3:
            return data

    if isinstance(data, dict):

        # Support the original story-based format
        if "story_1" in data:
            story = data["story_1"]

            if isinstance(story, dict):
                if "final_embeddings" in story:
                    return story["final_embeddings"].unsqueeze(0)

        # Support compact embedding format
        for key in [
            "final_embeddings",
            "sample_embeddings",
            "embeddings",
            "embedding",
            "output"
        ]:
            if key in data:
                result = find_embeddings(data[key])

                if result is not None:
                    return result

        # Search remaining dictionary values
        for value in data.values():
            result = find_embeddings(value)

            if result is not None:
                return result

    if isinstance(data, (list, tuple)):
        for value in data:
            result = find_embeddings(value)

            if result is not None:
                return result

    return None


# --------------------------------------------------
# 3. Test Feed-Forward Network
# --------------------------------------------------

if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    EMBEDDING_FILE = (
        BASE_DIR
        / "embeddings"
        / "output"
        / "sample_embeddings.pt"
    )

    if not EMBEDDING_FILE.exists():
        raise FileNotFoundError(
            f"Embedding file not found: {EMBEDDING_FILE}\n"
            "Run Embedding.py or Embedding_compact.py first."
        )

    saved_data = torch.load(
        EMBEDDING_FILE,
        map_location="cpu",
        weights_only=False
    )

    X = find_embeddings(saved_data)

    if X is None:
        raise ValueError(
            "Could not find embedding tensor in sample_embeddings.pt"
        )

    # Model dimensions
    d_model = X.shape[-1]
    d_ff = 4 * d_model

    # Create Feed-Forward Network
    model = FeedForward(d_model, d_ff)

    # Forward pass
    output = model(X)

    print("Input shape:", X.shape)
    print("Model dimension:", d_model)
    print("Hidden dimension:", d_ff)
    print("Output shape:", output.shape)

    print("\nFeed-Forward Network completed.")
