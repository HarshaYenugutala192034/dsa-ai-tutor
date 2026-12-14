import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from tokenizers import Tokenizer

from model.decoder.decoder_model import DecoderOnlyTransformer
from model.decoder.lm_head import LMHead
from model.decoder.clm_dataset import CLMDataset, CLMCollator


PROJECT_DIR = Path(__file__).resolve().parent.parent

TOKENIZER_FILE = PROJECT_DIR / "session4" / "model" / "tokenization" / "output" / "bpe_tokenizer.json"
TRAIN_FILE    = PROJECT_DIR / "session4" / "model" / "tokenization" / "output" / "tokenized_data.jsonl"
CHECKPOINT_DIR = PROJECT_DIR / "session4" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ===== FAST SETTINGS =====
MAX_SEQ_LEN   = 128
BATCH_SIZE    = 16
EPOCHS        = 2
LEARNING_RATE = 1e-4
D_MODEL       = 128
NUM_HEADS     = 4
D_FF          = 512
NUM_LAYERS    = 2
DROPOUT_RATE  = 0.1
MAX_STORIES   = 8000
# =========================


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
vocab_size = tokenizer.get_vocab_size()
pad_id = tokenizer.token_to_id("[PAD]")
print("Vocab size:", vocab_size)

full_dataset = CLMDataset(
    data_file=str(TRAIN_FILE),
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN
)

indices = list(range(min(MAX_STORIES, len(full_dataset))))
train_dataset = Subset(full_dataset, indices)

collator = CLMCollator(pad_id=pad_id)
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator,
    num_workers=0
)

print(f"Using {len(train_dataset)} stories")
print("Batches per epoch:", len(train_loader))

decoder = DecoderOnlyTransformer(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN,
    dropout_rate=DROPOUT_RATE,
    pad_token_id=pad_id
).to(device)

lm_head = LMHead(d_model=D_MODEL, vocab_size=vocab_size).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
optimizer = torch.optim.AdamW(
    list(decoder.parameters()) + list(lm_head.parameters()),
    lr=LEARNING_RATE
)

best_loss = float("inf")

for epoch in range(EPOCHS):
    decoder.train()
    lm_head.train()
    total_loss = 0.0
    total_tokens = 0

    print(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")

    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        optimizer.zero_grad()

        decoder_output, _ = decoder(input_ids, attention_mask)
        logits = lm_head(decoder_output)

        loss = criterion(logits.view(-1, vocab_size), target_ids.view(-1))
        num_tokens = (target_ids != -100).sum().item()

        if num_tokens == 0:
            continue

        (loss / num_tokens).backward()
        optimizer.step()

        total_loss += loss.item()
        total_tokens += num_tokens

        if (step + 1) % 20 == 0:
            print(f"Step {step+1:4d}/{len(train_loader)} | Loss: {(loss/num_tokens).item():.4f}")

    avg_loss = total_loss / max(total_tokens, 1)
    print(f"\nEpoch {epoch+1} average loss: {avg_loss:.4f}")

    if avg_loss < best_loss:
        best_loss = avg_loss
        ckpt_path = CHECKPOINT_DIR / "best_decoder_clm.pt"
        torch.save({
            "epoch": epoch + 1,
            "decoder_state_dict": decoder.state_dict(),
            "lm_head_state_dict": lm_head.state_dict(),
            "loss": avg_loss,
            "config": {
                "vocab_size": vocab_size,
                "d_model": D_MODEL,
                "num_heads": NUM_HEADS,
                "d_ff": D_FF,
                "num_layers": NUM_LAYERS,
                "max_seq_len": MAX_SEQ_LEN,
                "dropout_rate": DROPOUT_RATE
            }
        }, ckpt_path)
        print("Best checkpoint saved:", ckpt_path)

print("\nDecoder training finished!")
print("Best loss:", best_loss)
