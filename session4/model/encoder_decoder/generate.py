from pathlib import Path

import torch
from tokenizers import Tokenizer

from .model import EncoderDecoderTransformer


SESSION4_DIR = Path(__file__).resolve().parents[2]
TOKENIZER_FILE = (
    SESSION4_DIR / "model" / "tokenization" / "output" / "bpe_tokenizer.json"
)
CHECKPOINT_FILE = SESSION4_DIR / "checkpoints" / "best_encoder_decoder.pt"


def load_model(device):
    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_FILE}")
    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            f"Combined-model checkpoint not found: {CHECKPOINT_FILE}\n"
            "Train it first with: python -m model.encoder_decoder.train"
        )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    checkpoint = torch.load(CHECKPOINT_FILE, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = EncoderDecoderTransformer(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return tokenizer, model, config


@torch.no_grad()
def continue_text(prompt, tokenizer, model, config, device, max_new_tokens=64):
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    content_ids = tokenizer.encode(prompt).ids[: config["max_seq_len"] - 2]
    source_ids = torch.tensor(
        [[bos_id, *content_ids, eos_id]], dtype=torch.long, device=device
    )
    source_mask = source_ids.ne(config["pad_token_id"]).long()

    encoder_output, source_padding_mask = model.encode(source_ids, source_mask)
    decoder_ids = torch.tensor([[bos_id]], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        decoder_mask = decoder_ids.ne(config["pad_token_id"]).long()
        logits = model.decode(
            decoder_ids,
            encoder_output,
            source_padding_mask,
            decoder_mask,
        )
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        decoder_ids = torch.cat([decoder_ids, next_id], dim=1)
        if next_id.item() == eos_id:
            break

    generated_ids = decoder_ids[0, 1:].tolist()
    if eos_id in generated_ids:
        generated_ids = generated_ids[: generated_ids.index(eos_id)]
    return tokenizer.decode(generated_ids)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, config = load_model(device)
    print("Combined encoder-decoder model loaded on", device)
    print("Enter a story beginning; type exit to close.")

    while True:
        prompt = input("\nStory beginning: ").strip()
        if prompt.lower() in {"exit", "quit"}:
            break
        if not prompt:
            continue
        continuation = continue_text(prompt, tokenizer, model, config, device)
        print("Continuation:", continuation)


if __name__ == "__main__":
    main()
