
import torch
from pathlib import Path
from tokenizers import Tokenizer

from encoder_model import EncoderOnlyTransformer
from mlm.mlm_head import MLMHead


# --------------------------------------------------
# 1. Project paths

PROJECT_DIR = Path(__file__).resolve().parent

TOKENIZER_FILE = (
    PROJECT_DIR / "tokenization" / "output" / "bpe_tokenizer.json"
)

CHECKPOINT_FILE = (
    PROJECT_DIR / "checkpoints" / "best_encoder_mlm.pt"
)

# 2. Select device
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# --------------------------------------------------
# 3. Load tokenizer
# --------------------------------------------------
TOKENIZER_FILE = Path(__file__).resolve().parents[1] / "tokenization" / "output" / "bpe_tokenizer.json"
print("Tokenizer path:", TOKENIZER_FILE)
print("Tokenizer exists:", TOKENIZER_FILE.exists())
tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

vocab_size = tokenizer.get_vocab_size()

PAD_ID = tokenizer.token_to_id("[PAD]")
UNK_ID = tokenizer.token_to_id("[UNK]")
BOS_ID = tokenizer.token_to_id("[BOS]")
EOS_ID = tokenizer.token_to_id("[EOS]")
MASK_ID = tokenizer.token_to_id("[MASK]")

special_token_ids = {
    PAD_ID,
    UNK_ID,
    BOS_ID,
    EOS_ID,
    MASK_ID
}

print("Tokenizer loaded.")
print("Vocabulary size:", vocab_size)


# --------------------------------------------------
# 4. Load trained checkpoint
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=device,
    weights_only=False
)

config = checkpoint["config"]

encoder_state = checkpoint["encoder_state_dict"]
mlm_state = checkpoint["mlm_head_state_dict"]


# --------------------------------------------------
# 5. Initialize Encoder model
# --------------------------------------------------

encoder = EncoderOnlyTransformer(
    vocab_size=config["vocab_size"],
    d_model=config["d_model"],
    num_heads=config["num_heads"],
    d_ff=config["d_ff"],
    num_layers=config["num_layers"],
    max_seq_len=config["max_seq_len"],
    dropout_rate=config["dropout_rate"]
).to(device)


# --------------------------------------------------
# 6. Initialize MLM Head
# --------------------------------------------------

mlm_head = MLMHead(
    d_model=config["d_model"],
    vocab_size=config["vocab_size"]
).to(device)


# --------------------------------------------------
# 7. Load trained weights
# --------------------------------------------------

encoder_state = {
    key.replace("encoder.layers.", "encoder_blocks.", 1): value
    for key, value in encoder_state.items()
}

encoder.load_state_dict(encoder_state)
mlm_head.load_state_dict(mlm_state)

encoder.eval()
mlm_head.eval()

print("Trained Encoder loaded successfully.")
print("Trained MLM Head loaded successfully.")


# --------------------------------------------------
# 8. Predict masked words
# --------------------------------------------------

def predict_masked_words(sentence, top_k=5):

    # Check for exactly one MASK
    if sentence.count("[MASK]") != 1:
        raise ValueError(
            "Please provide exactly one [MASK] token."
        )

    # Split sentence around MASK
    parts = sentence.split("[MASK]")

    left_text = parts[0]
    right_text = parts[1]

    # Tokenize left and right parts separately
    left_ids = tokenizer.encode(left_text).ids
    right_ids = tokenizer.encode(right_text).ids

    # Construct input sequence
    input_ids = (
        [BOS_ID]
        + left_ids
        + [MASK_ID]
        + right_ids
        + [EOS_ID]
    )

    # Calculate MASK position
    mask_position = len(left_ids) + 1

    # Check sequence length
    if len(input_ids) > config["max_seq_len"]:
        raise ValueError(
            "Input sentence exceeds maximum sequence length."
        )

    print("\nTokenization details:")
    print("Left tokens:", tokenizer.encode(left_text).tokens)
    print("Right tokens:", tokenizer.encode(right_text).tokens)
    print("Input IDs:", input_ids)
    print("MASK ID:", MASK_ID)
    print("MASK position:", mask_position)

    # Convert to tensor
    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long
    ).to(device)

    # --------------------------------------------------
    # Model inference
    # --------------------------------------------------

    with torch.no_grad():

        # Encoder contextual representations
        encoder_output, attention_weights = encoder(
            input_tensor
        )

        # MLM Head vocabulary predictions
        logits = mlm_head(encoder_output)

        # Extract logits at MASK position
        mask_logits = logits[0, mask_position].clone()

        # Exclude special tokens
        for token_id in special_token_ids:
            mask_logits[token_id] = float("-inf")

        # Convert logits into probabilities
        probabilities = torch.softmax(
            mask_logits,
            dim=-1
        )

        # Select top-k tokens
        top_k = min(
            top_k,
            vocab_size - len(special_token_ids)
        )

        top_probabilities, top_token_ids = torch.topk(
            probabilities,
            top_k
        )

    # --------------------------------------------------
    # Display predictions
    # --------------------------------------------------

    print("\nInput sentence:")
    print(sentence)

    print("\nTop predictions:")

    for rank, (token_id, probability) in enumerate(
        zip(
            top_token_ids.tolist(),
            top_probabilities.tolist()
        ),
        start=1
    ):

        predicted_token = tokenizer.decode([token_id])

        print(
            f"{rank}. {predicted_token} "
            f"(Probability: {probability:.4f})"
        )


# --------------------------------------------------
# 9. Test the trained model
# --------------------------------------------------

if __name__ == "__main__":

    test_sentence = "The little girl went to the [MASK]."

    predict_masked_words(
        test_sentence,
        top_k=5
    )



