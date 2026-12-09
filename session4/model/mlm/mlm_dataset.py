import json
import random
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer


class MLMDataset(Dataset):
    def __init__(
        self,
        data_file,
        tokenizer,
        max_seq_len=512,
        mask_probability=0.15
    ):
        self.max_seq_len = max_seq_len
        self.mask_probability = mask_probability

        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.unk_id = tokenizer.token_to_id("[UNK]")
        self.bos_id = tokenizer.token_to_id("[BOS]")
        self.eos_id = tokenizer.token_to_id("[EOS]")
        self.mask_id = tokenizer.token_to_id("[MASK]")

        self.special_token_ids = {
            self.pad_id, self.unk_id, self.bos_id, self.eos_id, self.mask_id
        }

        vocab_size = tokenizer.get_vocab_size()
        self.regular_token_ids = [
            tid for tid in range(vocab_size)
            if tid not in self.special_token_ids
        ]

        self.stories = []
        with open(data_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                self.stories.append(record["token_ids"])

        print(f"Loaded {len(self.stories)} pre-tokenized stories")

    def __len__(self):
        return len(self.stories)

    def __getitem__(self, idx):
        token_ids = self.stories[idx]

        # Add BOS + EOS
        token_ids = [self.bos_id] + token_ids + [self.eos_id]

        # Truncate if too long
        if len(token_ids) > self.max_seq_len:
            token_ids = token_ids[:self.max_seq_len - 1] + [self.eos_id]

        input_ids = token_ids.copy()
        labels = [-100] * len(token_ids)

        # Candidates = non-special tokens
        candidates = [
            i for i, tid in enumerate(token_ids)
            if tid not in self.special_token_ids
        ]

        if candidates:
            num_mask = max(1, round(len(candidates) * self.mask_probability))
            num_mask = min(num_mask, len(candidates))
            mask_positions = random.sample(candidates, num_mask)

            for pos in mask_positions:
                original = token_ids[pos]
                labels[pos] = original

                r = random.random()
                if r < 0.80:
                    input_ids[pos] = self.mask_id
                elif r < 0.90:
                    input_ids[pos] = random.choice(self.regular_token_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }


class MLMCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        batch_size = len(batch)

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = item["input_ids"]
            labels[i, :seq_len] = item["labels"]
            attention_mask[i, :seq_len] = 1

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask
        }
