import torch
import torch.nn as nn


class LMHead(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.decoder = nn.Linear(d_model, vocab_size)

    def forward(self, decoder_output):
        logits = self.decoder(decoder_output)
        return logits
