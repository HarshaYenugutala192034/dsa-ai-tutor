import math

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """Multi-head attention for self-attention and encoder-decoder attention."""

    def __init__(self, d_model, num_heads, dropout_rate=0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def _split_heads(self, x):
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(
        self,
        query_states,
        key_value_states,
        key_padding_mask=None,
        causal=False,
    ):
        query = self._split_heads(self.query(query_states))
        key = self._split_heads(self.key(key_value_states))
        value = self._split_heads(self.value(key_value_states))

        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        if causal:
            query_len = query_states.size(1)
            key_len = key_value_states.size(1)
            causal_mask = torch.triu(
                torch.ones(
                    query_len,
                    key_len,
                    dtype=torch.bool,
                    device=query_states.device,
                ),
                diagonal=1,
            )
            scores = scores.masked_fill(
                causal_mask[None, None, :, :], torch.finfo(scores.dtype).min
            )

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.to(
                device=scores.device, dtype=torch.bool
            )
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :],
                torch.finfo(scores.dtype).min,
            )

        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        context = torch.matmul(weights, value)
        context = context.transpose(1, 2).contiguous()
        context = context.view(
            query_states.size(0), query_states.size(1), self.d_model
        )
        return self.output(context)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout_rate):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.layers(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout_rate):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout_rate)
        self.feed_forward = FeedForward(d_model, d_ff, dropout_rate)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, source_padding_mask):
        attended = self.self_attention(
            x, x, key_padding_mask=source_padding_mask
        )
        x = self.norm1(x + self.dropout(attended))
        return self.norm2(x + self.dropout(self.feed_forward(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout_rate):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout_rate)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout_rate)
        self.feed_forward = FeedForward(d_model, d_ff, dropout_rate)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(
        self,
        x,
        encoder_output,
        source_padding_mask,
        target_padding_mask,
    ):
        attended = self.self_attention(
            x,
            x,
            key_padding_mask=target_padding_mask,
            causal=True,
        )
        x = self.norm1(x + self.dropout(attended))

        attended = self.cross_attention(
            x,
            encoder_output,
            key_padding_mask=source_padding_mask,
        )
        x = self.norm2(x + self.dropout(attended))
        return self.norm3(x + self.dropout(self.feed_forward(x)))


class EncoderDecoderTransformer(nn.Module):
    """Transformer with a bidirectional encoder and causal, cross-attending decoder."""

    def __init__(
        self,
        vocab_size,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=2,
        max_seq_len=128,
        dropout_rate=0.1,
        pad_token_id=0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id

        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_token_id
        )
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.embedding_dropout = nn.Dropout(dropout_rate)

        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(d_model, num_heads, d_ff, dropout_rate)
                for _ in range(num_layers)
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(d_model, num_heads, d_ff, dropout_rate)
                for _ in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab_size)

    def _embed(self, token_ids):
        batch_size, seq_len = token_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )
        positions = torch.arange(seq_len, device=token_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, -1)
        return self.embedding_dropout(
            self.token_embedding(token_ids) + self.position_embedding(positions)
        )

    def encode(self, source_ids, source_attention_mask=None):
        if source_attention_mask is None:
            source_attention_mask = source_ids.ne(self.pad_token_id)
        source_padding_mask = source_attention_mask.eq(0)

        x = self._embed(source_ids)
        for layer in self.encoder_layers:
            x = layer(x, source_padding_mask)
        return x, source_padding_mask

    def decode(
        self,
        decoder_input_ids,
        encoder_output,
        source_padding_mask,
        decoder_attention_mask=None,
    ):
        if decoder_attention_mask is None:
            decoder_attention_mask = decoder_input_ids.ne(self.pad_token_id)
        target_padding_mask = decoder_attention_mask.eq(0)

        x = self._embed(decoder_input_ids)
        for layer in self.decoder_layers:
            x = layer(
                x,
                encoder_output,
                source_padding_mask,
                target_padding_mask,
            )
        return self.lm_head(x)

    def forward(
        self,
        source_ids,
        decoder_input_ids,
        source_attention_mask=None,
        decoder_attention_mask=None,
    ):
        encoder_output, source_padding_mask = self.encode(
            source_ids, source_attention_mask
        )
        return self.decode(
            decoder_input_ids,
            encoder_output,
            source_padding_mask,
            decoder_attention_mask,
        )
