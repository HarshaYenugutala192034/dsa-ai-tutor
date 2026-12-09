import torch
import torch.nn as nn
from pathlib import Path
import sys

# Make sure we can import from attention folder
sys.path.append(str(Path(__file__).resolve().parent.parent))

from attention.transformer_encoder import TransformerEncoder
from mlm.mlm_head import MLMHead


class MLMModel(nn.Module):
    """
    Full Masked Language Model
    Matches your settings:
    - vocab_size ≈ 8000
    - d_model = 128
    - num_heads = 4
    - d_ff = 512
    """

    def __init__(
        self,
        vocab_size=8000,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=4,
        max_seq_len=512,
        dropout_rate=0.1,
        pad_token_id=0
    ):
        super().__init__()

        self.pad_token_id = pad_token_id
        self.d_model = d_model

        # Token + Positional Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout_rate)

        # Your Encoder stack
        self.encoder = TransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_layers,
            dropout_rate=dropout_rate
        )

        # Your MLM Head
        self.mlm_head = MLMHead(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, attention_mask=None):
        """
        input_ids: (batch, seq_len)
        attention_mask: (batch, seq_len)  → 1 = real token, 0 = pad
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Convert attention_mask (1=real) → padding_mask (True=pad)
        if attention_mask is not None:
            padding_mask = (attention_mask == 0)          # True where pad
        else:
            padding_mask = None

        # Embeddings
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        # Encoder
        encoder_output, attention_weights = self.encoder(x, padding_mask)

        # MLM Head
        logits = self.mlm_head(encoder_output)

        return logits, attention_weights
