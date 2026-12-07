import json
import random
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


class MLMDataset:
    """
    Loads text records from JSONL and converts them into token sequences.

    Supported text fields:
        text, content, sentence, story, document

    A JSONL record may also be a plain string.
    """

    def __init__(self, file_path):
        self.file_path = Path(file_path)
        self.stories = []

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        with self.file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                record = json.loads(line)

                if isinstance(record, str):
                    text = record
                elif isinstance(record, dict):
                    text = None

                    for field in (
                        "text",
                        "content",
                        "sentence",
                        "story",
                        "document",
                    ):
                        if isinstance(record.get(field), str):
                            text = record[field]
                            break

                    if text is None:
                        continue
                else:
                    continue

                self.stories.append(text)

        print(f"Dataset loaded: {self.file_path}")
        print(f"Total stories: {len(self.stories)}")

    def __len__(self):
        return len(self.stories)

    def __getitem__(self, index):
        return self.stories[index]


class MLMMaskingCollator:
    """
    Implements the MLM masking procedure.

    Masking:
        15% of regular tokens are selected.

    Replacement:
        80% -> MASK token
        10% -> random vocabulary token
        10% -> unchanged

    Special tokens are never selected.
    Unselected labels are -100.
    """

    def __init__(
        self,
        tokenizer,
        special_token_ids,
        mask_token_id,
        pad_token_id,
        vocab_size,
        max_length=512,
        masking_probability=0.15,
        mask_replace_probability=0.80,
        random_replace_probability=0.10,
        seed=None,
    ):
        self.tokenizer = tokenizer
        self.special_token_ids = set(special_token_ids)

        self.mask_token_id = int(mask_token_id)
        self.pad_token_id = int(pad_token_id)
        self.vocab_size = int(vocab_size)
        self.max_length = int(max_length)

        self.masking_probability = masking_probability
        self.mask_replace_probability = mask_replace_probability
        self.random_replace_probability = random_replace_probability

        self.random = random.Random(seed)

        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if self.max_length < 2:
            raise ValueError("max_length must be at least 2")

        if self.mask_token_id < 0:
            raise ValueError("Invalid mask_token_id")

        if self.mask_token_id >= self.vocab_size:
            raise ValueError("MASK ID exceeds vocabulary size")

        if not 0 <= self.masking_probability <= 1:
            raise ValueError("masking_probability must be between 0 and 1")

        if (
            self.mask_replace_probability
            + self.random_replace_probability
            > 1
        ):
            raise ValueError("Replacement probabilities cannot exceed 1")

    def encode_text(self, text):
        """
        Supports tokenizers exposing:
            encode(text)
        or:
            tokenize(text) + token_to_id(token)
        """

        if hasattr(self.tokenizer, "encode"):
            encoded = self.tokenizer.encode(text)

            if hasattr(encoded, "ids"):
                encoded = encoded.ids

            if isinstance(encoded, dict):
                encoded = encoded.get("input_ids")

            if encoded is None:
                raise ValueError("Tokenizer did not return token IDs")

            if encoded and isinstance(encoded[0], list):
                encoded = encoded[0]

            return [int(token_id) for token_id in encoded]

        if (
            hasattr(self.tokenizer, "tokenize")
            and hasattr(self.tokenizer, "token_to_id")
        ):
            tokens = self.tokenizer.tokenize(text)

            return [
                int(self.tokenizer.token_to_id(token))
                for token in tokens
            ]

        raise TypeError(
            "Tokenizer must provide encode() or "
            "tokenize() and token_to_id()"
        )

    def prepare_sequence(self, text):
        """
        Retrieves token IDs and adds BOS/EOS when configured.

        The tokenizer should normally encode text without automatically
        adding special tokens. If it already adds them, pass the
        corresponding IDs in special_token_ids.
        """

        token_ids = self.encode_text(text)

        token_ids = token_ids[: self.max_length - 2]

        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        if bos_id is not None:
            token_ids.insert(0, int(bos_id))

        if eos_id is not None:
            token_ids.append(int(eos_id))

        return token_ids[: self.max_length]

    def mask_sequence(self, token_ids):
        """
        Creates masked input IDs and MLM labels.
        """

        original_ids = list(token_ids)
        input_ids = list(token_ids)

        labels = [-100] * len(input_ids)

        candidate_positions = []

        for position, token_id in enumerate(input_ids):
            if token_id not in self.special_token_ids:
                candidate_positions.append(position)

        if not candidate_positions:
            return input_ids, labels

        number_to_mask = int(
            len(candidate_positions)
            * self.masking_probability
        )

        if self.masking_probability > 0:
            number_to_mask = max(1, number_to_mask)

        number_to_mask = min(
            number_to_mask,
            len(candidate_positions),
        )

        masked_positions = self.random.sample(
            candidate_positions,
            number_to_mask,
        )

        for position in masked_positions:
            original_token_id = original_ids[position]

            # Store the original token ID for prediction.
            labels[position] = original_token_id

            probability = self.random.random()

            # 80%: replace with MASK token.
            if probability < self.mask_replace_probability:
                input_ids[position] = self.mask_token_id

            # 10%: replace with a random vocabulary token.
            elif (
                probability
                < self.mask_replace_probability
                + self.random_replace_probability
            ):
                random_token_id = self.random.randrange(
                    self.vocab_size
                )

                input_ids[position] = random_token_id

            # Remaining 10%: keep the original token unchanged.

        return input_ids, labels

    def __call__(self, stories):
        """
        Processes multiple stories and returns a padded batch.
        """

        batch_input_ids = []
        batch_labels = []
        batch_attention_mask = []

        for story in stories:
            token_ids = self.prepare_sequence(story)

            input_ids, labels = self.mask_sequence(token_ids)

            attention_mask = [1] * len(input_ids)

            padding_length = self.max_length - len(input_ids)

            input_ids.extend(
                [self.pad_token_id] * padding_length
            )

            labels.extend([-100] * padding_length)

            attention_mask.extend([0] * padding_length)

            batch_input_ids.append(input_ids)
            batch_labels.append(labels)
            batch_attention_mask.append(attention_mask)

        result = {
            "input_ids": batch_input_ids,
            "labels": batch_labels,
            "attention_mask": batch_attention_mask,
        }

        if torch is not None:
            result = {
                key: torch.tensor(value, dtype=torch.long)
                for key, value in result.items()
            }

        return result


def load_jsonl_texts(file_path):
    """
    Convenience function to retrieve text records.
    """

    dataset = MLMDataset(file_path)

    return dataset.stories


if __name__ == "__main__":
    print("MLM module loaded successfully.")
    print("Use MLMDataset and MLMMaskingCollator in your training code.")
