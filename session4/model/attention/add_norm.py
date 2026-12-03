import torch
import torch.nn as nn


class AddNorm(nn.Module):
    """
    Residual connection followed by Layer Normalization.

    output = LayerNorm(x + sublayer_output)
    """

    def __init__(self, d_model=128, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x, sublayer_output):
        output = x + self.dropout(sublayer_output)
        output = self.layer_norm(output)

        return output


if __name__ == "__main__":
    x = torch.randn(1, 507, 128)
    sublayer_output = torch.randn(1, 507, 128)

    add_norm = AddNorm(d_model=128)
    output = add_norm(x, sublayer_output)

    print("Input shape:", x.shape)
    print("Sublayer output shape:", sublayer_output.shape)
    print("Final output shape:", output.shape)
    print("Residual Connection and Layer Normalization completed.")
