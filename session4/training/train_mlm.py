import json
import random
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

from model.mlm.encoder_model import EncoderOnlyTransformer
from model.mlm.mlm_head import MLMHead
from model.mlm.mlm_dataset import MLMDataset, MLMCollator


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent

TOKENIZER_FILE = PROJECT_DIR / "session4" / "model" / "tokenization" / "output" / "bpe_tokenizer.json"
TRAIN_FILE    = PROJECT_DIR / "session4" / "model" / "tokenization" / "output" / "tokenized_data.jsonl"

CHECKPOINT_DIR = PROJECT_DIR / "session4" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. ULTRA FAST CONFIG (for CPU)
# --------------------------------------------------
MAX_SEQ_LEN     = 128
BATCH_SIZE      = 16
EPOCHS          = 1
LEARNING_RATE   = 1e-4

D_MODEL         = 128
NUM_HEADS       = 4
D_FF            = 512
NUM_LAYERS      = 2
DROPOUT_RATE    = 0.1
MASK_PROB       = 0.15


# --------------------------------------------------
# 3. DEVICE
# --------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# --------------------------------------------------
# 4. TOKENIZER
# --------------------------------------------------
tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
vocab_size = tokenizer.get_vocab_size()
pad_id = tokenizer.token_to_id("[PAD]")

print("Vocab size:", vocab_size)
print("Pad token id:", pad_id)


# --------------------------------------------------
# 5. DATASET
# --------------------------------------------------
train_dataset = MLMDataset(
    data_file=str(TRAIN_FILE),
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN,
    mask_probability=MASK_PROB
)

collator = MLMCollator(pad_token_id=pad_id)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator,
    num_workers=0
)

print("Training stories:", len(train_dataset))
print("Training batches:", len(train_loader))


# --------------------------------------------------
# 6. MODEL
# --------------------------------------------------
encoder = EncoderOnlyTransformer(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN,
    dropout_rate=DROPOUT_RATE,
    pad_token_id=pad_id
).to(device)

mlm_head = MLMHead(d_model=D_MODEL, vocab_size=vocab_size).to(device)


# --------------------------------------------------
# 7. LOSS + OPTIMIZER
# --------------------------------------------------
criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
optimizer = torch.optim.AdamW(
    list(encoder.parameters()) + list(mlm_head.parameters()),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 8. TRAINING LOOP
# --------------------------------------------------
best_loss = float("inf")

for epoch in range(EPOCHS):
    encoder.train()
    mlm_head.train()

    total_loss = 0.0
    total_masked = 0

    print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")

    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        optimizer.zero_grad()

        encoder_output, _ = encoder(input_ids, attention_mask)
        logits = mlm_head(encoder_output)

        loss = criterion(logits.view(-1, vocab_size), labels.view(-1))
        masked_count = (labels != -100).sum().item()

        if masked_count == 0:
            continue

        (loss / masked_count).backward()
        optimizer.step()

        total_loss += loss.item()
        total_masked += masked_count

        if (step + 1) % 20 == 0:
            print(f"Step {step+1:5d}/{len(train_loader)} | Loss: {(loss/masked_count).item():.4f}")

    avg_loss = total_loss / max(total_masked, 1)
    print(f"\nEpoch {epoch+1} average loss: {avg_loss:.4f}")

    if avg_loss < best_loss:
        best_loss = avg_loss
        ckpt_path = CHECKPOINT_DIR / "best_encoder_mlm.pt"
        torch.save({
            "epoch": epoch + 1,
            "encoder_state_dict": encoder.state_dict(),
            "mlm_head_state_dict": mlm_head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss,
            "config": {
                "vocab_size": vocab_size,
                "max_seq_len": MAX_SEQ_LEN,
                "d_model": D_MODEL,
                "num_heads": NUM_HEADS,
                "d_ff": D_FF,
                "num_layers": NUM_LAYERS,
                "dropout_rate": DROPOUT_RATE
            }
        }, ckpt_path)
        print("Best checkpoint saved:", ckpt_path)

print("\nTraining finished!")
print("Best loss:", best_loss)
