import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

# 1. File paths (relative to this script, so it runs from any folder)
MODEL_DIR = Path(__file__).resolve().parent.parent
TOKENIZER_FILE = MODEL_DIR / "tokenization" / "output" / "bpe_tokenizer.json"
DATA_DIR = MODEL_DIR / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Settings
SEQ_LEN = 128        # every training example has exactly 128 token IDs
MIN_CHUNK = 16       # drop tiny leftover pieces at the end of a story
MASK_PROB = 0.15     # 15% of the real tokens are chosen for prediction
SEED = 42
IGNORE_INDEX = -100  # label for positions the model does NOT have to predict

# 3. Load the trained tokenizer and read the special token IDs
tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
VOCAB_SIZE = tokenizer.get_vocab_size()

PAD_ID = tokenizer.token_to_id("[PAD]")
MASK_ID = tokenizer.token_to_id("[MASK]")
SPECIAL_IDS = [
    tokenizer.token_to_id(t) for t in ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[MASK]"]
]
NUM_SPECIAL = len(SPECIAL_IDS)

# Random replacement tokens are drawn from the normal vocabulary only
assert sorted(SPECIAL_IDS) == list(range(NUM_SPECIAL)), "Unexpected special token IDs"

print("Vocabulary size:", VOCAB_SIZE)
print("[PAD] id:", PAD_ID, " [MASK] id:", MASK_ID)


def make_mlm_dataset(split_name, rng):
    # 4. Tokenize every story and cut it into chunks of SEQ_LEN token IDs
    chunks = []
    with open(DATA_DIR / f"{split_name}.jsonl", "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            ids = tokenizer.encode(json.loads(line)["text"]).ids
            for start in range(0, len(ids), SEQ_LEN):
                chunk = ids[start:start + SEQ_LEN]
                if len(chunk) >= MIN_CHUNK:
                    chunks.append(chunk)

    # 5. Pad the chunks to the same length and build the padding mask
    input_ids = np.full((len(chunks), SEQ_LEN), PAD_ID, dtype=np.int32)
    for row, chunk in enumerate(chunks):
        input_ids[row, :len(chunk)] = chunk

    original_ids = input_ids.copy()
    attention_mask = (input_ids != PAD_ID).astype(np.int8)   # 1 = real token, 0 = padding

    # 6. Choose 15% of the real tokens (never padding or special tokens)
    candidates = (attention_mask == 1) & ~np.isin(input_ids, SPECIAL_IDS)
    selected = candidates & (rng.random(input_ids.shape) < MASK_PROB)

    # The label is the original token at chosen positions, -100 everywhere else
    labels = np.where(selected, original_ids, IGNORE_INDEX).astype(np.int32)

    # 7. Of the chosen tokens: 80% become [MASK], 10% a random token, 10% stay
    roll = rng.random(input_ids.shape)
    to_mask = selected & (roll < 0.8)
    to_random = selected & (roll >= 0.8) & (roll < 0.9)

    input_ids[to_mask] = MASK_ID
    input_ids[to_random] = rng.integers(NUM_SPECIAL, VOCAB_SIZE, size=int(to_random.sum()))

    # 8. Save (small integer types keep the file small)
    output_file = OUTPUT_DIR / f"mlm_{split_name}.npz"
    np.savez_compressed(
        output_file,
        input_ids=input_ids.astype(np.int16),
        labels=labels.astype(np.int16),
        attention_mask=attention_mask,
    )

    total_real = int(candidates.sum())
    chosen = int(selected.sum())
    print(f"\n[{split_name}] examples: {len(chunks):,}  (each {SEQ_LEN} token IDs)")
    print(f"  real tokens: {total_real:,}   chosen for prediction: {chosen:,} ({chosen / total_real:.1%})")
    print(f"  -> [MASK]: {to_mask.sum() / chosen:.1%}   random token: {to_random.sum() / chosen:.1%}   unchanged: {1 - (to_mask.sum() + to_random.sum()) / chosen:.1%}")
    print(f"  saved: {output_file}  ({output_file.stat().st_size / 1024 ** 2:.1f} MB)")

    return input_ids, original_ids, labels


# 9. Build train, validation and test sets (fixed seed = same masks every run)
rng = np.random.default_rng(SEED)
train_inputs, train_originals, train_labels = None, None, None
for split in ["train", "validation", "test"]:
    result = make_mlm_dataset(split, rng)
    if split == "train":
        train_inputs, train_originals, train_labels = result

# 10. Show one example so you can see what the model receives
print("\n===== EXAMPLE (first training example, first 40 positions) =====")
print("Original :", tokenizer.decode(train_originals[0][:40].tolist(), skip_special_tokens=False))
print("Model sees:", tokenizer.decode(train_inputs[0][:40].tolist(), skip_special_tokens=False))
print("\nPositions the model must predict:")
for pos in range(40):
    if train_labels[0][pos] != IGNORE_INDEX:
        shown = tokenizer.id_to_token(int(train_inputs[0][pos]))
        answer = tokenizer.id_to_token(int(train_labels[0][pos]))
        print(f"  position {pos:2d}: input '{shown}'  ->  correct answer '{answer}'")
