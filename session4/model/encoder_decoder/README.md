# Combined encoder-decoder model

This folder contains a Transformer encoder, a causal Transformer decoder, and
cross-attention from the decoder to the encoder output. It is a new model and
uses its own checkpoint at `session4/checkpoints/best_encoder_decoder.pt`.

The current project data contains stories rather than source/target pairs. The
training dataset therefore uses the first half of each story as the encoder
input and the second half as the decoder target. For a translation or
summarization task, provide JSONL rows with `source` and `target` text fields
(or `source_ids` and `target_ids` token arrays) in the configured training
file.

Run these commands from the `session4` directory:

```powershell
python -m model.encoder_decoder.train
python -m model.encoder_decoder.generate
```

Train first. The generation command then prompts for a story beginning and
predicts a continuation.
