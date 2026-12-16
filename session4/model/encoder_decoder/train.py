from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from .dataset import EncoderDecoderCollator, EncoderDecoderDataset
from .model import EncoderDecoderTransformer


SESSION4_DIR = Path(__file__).resolve().parents[2]
TOKENIZER_FILE = (
    SESSION4_DIR / "model" / "tokenization" / "output" / "bpe_tokenizer.json"
)
TRAIN_FILE = (
    SESSION4_DIR / "model" / "tokenization" / "output" / "tokenized_data.jsonl"
)
CHECKPOINT_DIR = SESSION4_DIR / "checkpoints"
CHECKPOINT_FILE = CHECKPOINT_DIR / "best_encoder_decoder.pt"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

MAX_SEQ_LEN = 128
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 1e-4
D_MODEL = 128
NUM_HEADS = 4
D_FF = 512
NUM_LAYERS = 2
DROPOUT_RATE = 0.1
MAX_EXAMPLES = 8000


def main():
    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_FILE}")
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Tokenized training data not found: {TRAIN_FILE}\n"
            "Create tokenized_data.jsonl with the project's tokenization step first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id("[PAD]")

    dataset = EncoderDecoderDataset(
        data_file=TRAIN_FILE,
        tokenizer=tokenizer,
        max_seq_len=MAX_SEQ_LEN,
        max_examples=MAX_EXAMPLES,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=EncoderDecoderCollator(pad_id),
        num_workers=0,
    )
    print(f"Training examples: {len(dataset)}")
    print(f"Batches per epoch: {len(loader)}")
    print("Training objective: predict the second half of each story from its first half")

    model = EncoderDecoderTransformer(
        vocab_size=vocab_size,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        num_layers=NUM_LAYERS,
        max_seq_len=MAX_SEQ_LEN,
        dropout_rate=DROPOUT_RATE,
        pad_token_id=pad_id,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    best_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        print(f"\n===== Epoch {epoch + 1}/{EPOCHS} =====")

        for step, batch in enumerate(loader, start=1):
            source_ids = batch["source_ids"].to(device)
            source_mask = batch["source_attention_mask"].to(device)
            decoder_input_ids = batch["decoder_input_ids"].to(device)
            decoder_mask = batch["decoder_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(
                source_ids,
                decoder_input_ids,
                source_mask,
                decoder_mask,
            )
            loss = criterion(logits.reshape(-1, vocab_size), labels.reshape(-1))
            token_count = labels.ne(-100).sum().item()
            if token_count == 0:
                continue

            normalized_loss = loss / token_count
            normalized_loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_tokens += token_count
            if step % 20 == 0:
                print(
                    f"Step {step:4d}/{len(loader)} | "
                    f"Loss: {normalized_loss.item():.4f}"
                )

        average_loss = total_loss / max(total_tokens, 1)
        print(f"Epoch {epoch + 1} average loss: {average_loss:.4f}")

        if average_loss < best_loss:
            best_loss = average_loss
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "loss": average_loss,
                    "config": {
                        "vocab_size": vocab_size,
                        "d_model": D_MODEL,
                        "num_heads": NUM_HEADS,
                        "d_ff": D_FF,
                        "num_layers": NUM_LAYERS,
                        "max_seq_len": MAX_SEQ_LEN,
                        "dropout_rate": DROPOUT_RATE,
                        "pad_token_id": pad_id,
                    },
                },
                CHECKPOINT_FILE,
            )
            print("Best checkpoint saved:", CHECKPOINT_FILE)

    print("\nEncoder-decoder training finished.")
    print("Best loss:", best_loss)


if __name__ == "__main__":
    main()
