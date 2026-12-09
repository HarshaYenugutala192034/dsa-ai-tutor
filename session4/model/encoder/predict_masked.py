import torch
from pathlib import Path
from tokenizers import Tokenizer

from model.mlm.encoder_model import EncoderOnlyTransformer
from model.mlm.mlm_head import MLMHead


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent

TOKENIZER_FILE = PROJECT_DIR / "session4" / "model" / "tokenization" / "output" / "bpe_tokenizer.json"
CHECKPOINT_FILE = PROJECT_DIR / "session4" / "checkpoints" / "best_encoder_mlm.pt"


# --------------------------------------------------
# 2. Device
# --------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# --------------------------------------------------
# 3. Load tokenizer
# --------------------------------------------------
tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
vocab_size = tokenizer.get_vocab_size()

PAD_ID = tokenizer.token_to_id("[PAD]")
UNK_ID = tokenizer.token_to_id("[UNK]")
BOS_ID = tokenizer.token_to_id("[BOS]")
EOS_ID = tokenizer.token_to_id("[EOS]")
MASK_ID = tokenizer.token_to_id("[MASK]")

special_token_ids = {PAD_ID, UNK_ID, BOS_ID, EOS_ID, MASK_ID}
print("Tokenizer loaded. Vocab size:", vocab_size)


# --------------------------------------------------
# 4. Load checkpoint
# --------------------------------------------------
checkpoint = torch.load(CHECKPOINT_FILE, map_location=device, weights_only=False)
config = checkpoint["config"]

print("Checkpoint loaded from epoch:", checkpoint["epoch"])
print("Training loss:", checkpoint["loss"])


# --------------------------------------------------
# 5. Create model
# --------------------------------------------------
encoder = EncoderOnlyTransformer(
    vocab_size=config["vocab_size"],
    d_model=config["d_model"],
    num_heads=config["num_heads"],
    d_ff=config["d_ff"],
    num_layers=config["num_layers"],
    max_seq_len=config["max_seq_len"],
    dropout_rate=config["dropout_rate"],
    pad_token_id=PAD_ID
).to(device)

mlm_head = MLMHead(
    d_model=config["d_model"],
    vocab_size=config["vocab_size"]
).to(device)

encoder.load_state_dict(checkpoint["encoder_state_dict"])
mlm_head.load_state_dict(checkpoint["mlm_head_state_dict"])

encoder.eval()
mlm_head.eval()
print("Model loaded successfully!")


# --------------------------------------------------
# 6. Prediction function
# --------------------------------------------------
def predict_masked_words(sentence, top_k=5):
    if sentence.count("[MASK]") != 1:
        print("Error: Please use exactly one [MASK] token.")
        return

    parts = sentence.split("[MASK]")
    left_text = parts[0]
    right_text = parts[1]

    left_ids = tokenizer.encode(left_text).ids
    right_ids = tokenizer.encode(right_text).ids

    input_ids = [BOS_ID] + left_ids + [MASK_ID] + right_ids + [EOS_ID]
    mask_position = len(left_ids) + 1

    if len(input_ids) > config["max_seq_len"]:
        print("Error: Sentence is too long.")
        return

    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)

    with torch.no_grad():
        encoder_output, _ = encoder(input_tensor)
        logits = mlm_head(encoder_output)
        mask_logits = logits[0, mask_position].clone()

        # Ignore special tokens
        for token_id in special_token_ids:
            mask_logits[token_id] = float("-inf")

        probabilities = torch.softmax(mask_logits, dim=-1)
        top_probs, top_ids = torch.topk(probabilities, top_k)

    print("\nInput sentence:")
    print(sentence)
    print("\nTop predictions:")
    for rank, (token_id, prob) in enumerate(zip(top_ids.tolist(), top_probs.tolist()), 1):
        token = tokenizer.decode([token_id])
        print(f"{rank}. {token:<15} (Probability: {prob:.4f})")


# --------------------------------------------------
# 7. Test
# --------------------------------------------------
if __name__ == "__main__":
    test_sentences = [
        "The little girl went to the [MASK].",
        "Tom likes to [MASK] books.",
        "Once upon a [MASK], there was a little bird.",
        "She was very [MASK] and smiled."
    ]

    for sentence in test_sentences:
        predict_masked_words(sentence, top_k=5)
        print("-" * 50)
