import json
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer


class CLMDataset(Dataset):
    def __init__(self, data_file, tokenizer, max_seq_len=512):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.bos_id = tokenizer.token_to_id("[BOS]")
        self.eos_id = tokenizer.token_to_id("[EOS]")

        self.stories = []
        with open(data_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                self.stories.append(record["token_ids"])

        print(f"Loaded {len(self.stories)} stories for CLM")

    def __len__(self):
        return len(self.stories)

    def __getitem__(self, idx):
        token_ids = self.stories[idx]

        # Add BOS + EOS
        token_ids = [self.bos_id] + token_ids + [self.eos_id]

        # Truncate
        if len(token_ids) > self.max_seq_len:
            token_ids = token_ids[:self.max_seq_len]

        # Input = all tokens except last
        # Target = all tokens except first
        input_ids = token_ids[:-1]
        target_ids = token_ids[1:]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long)
        }


class CLMCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        batch_size = len(batch)

        input_ids = torch.full((batch_size, max_len), self.pad_id, dtype=torch.long)
        target_ids = torch.full((batch_size, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = item["input_ids"]
            target_ids[i, :seq_len] = item["target_ids"]
            attention_mask[i, :seq_len] = 1

        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "attention_mask": attention_mask
        }
