import json

import torch
from torch.utils.data import Dataset


class EncoderDecoderDataset(Dataset):
    """Read source/target pairs or make continuation pairs from story text."""

    def __init__(
        self,
        data_file,
        tokenizer,
        max_seq_len=128,
        max_examples=None,
    ):
        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.bos_id = tokenizer.token_to_id("[BOS]")
        self.eos_id = tokenizer.token_to_id("[EOS]")
        if any(token_id is None for token_id in (self.pad_id, self.bos_id, self.eos_id)):
            raise ValueError("Tokenizer must define [PAD], [BOS], and [EOS] tokens")

        content_limit = max_seq_len - 2
        if content_limit < 1:
            raise ValueError("max_seq_len must be at least 3")

        self.examples = []
        with open(data_file, "r", encoding="utf-8") as data:
            for line in data:
                if not line.strip():
                    continue
                record = json.loads(line)
                pair = self._read_pair(record, tokenizer)
                if pair is None:
                    continue

                source_ids, target_ids = pair
                source_ids = source_ids[:content_limit]
                target_ids = target_ids[:content_limit]
                if not source_ids or not target_ids:
                    continue

                self.examples.append(
                    {
                        "source_ids": [self.bos_id, *source_ids, self.eos_id],
                        "decoder_input_ids": [self.bos_id, *target_ids],
                        "labels": [*target_ids, self.eos_id],
                    }
                )
                if max_examples is not None and len(self.examples) >= max_examples:
                    break

        if not self.examples:
            raise ValueError(f"No usable examples found in {data_file}")

    @staticmethod
    def _read_pair(record, tokenizer):
        if "source_ids" in record and "target_ids" in record:
            return list(record["source_ids"]), list(record["target_ids"])

        if "source" in record and "target" in record:
            source_ids = tokenizer.encode(str(record["source"])).ids
            target_ids = tokenizer.encode(str(record["target"])).ids
            return source_ids, target_ids

        token_ids = record.get("token_ids")
        if token_ids is None and "text" in record:
            token_ids = tokenizer.encode(str(record["text"])).ids
        if token_ids is None:
            return None

        token_ids = list(token_ids)
        if len(token_ids) < 2:
            return None

        # The current project has story text, not paired examples. Use each
        # story's first half as input and its second half as the target.
        midpoint = max(1, len(token_ids) // 2)
        return token_ids[:midpoint], token_ids[midpoint:]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class EncoderDecoderCollator:
    def __init__(self, pad_id, ignore_index=-100):
        self.pad_id = pad_id
        self.ignore_index = ignore_index

    def __call__(self, batch):
        batch_size = len(batch)
        source_len = max(len(item["source_ids"]) for item in batch)
        target_len = max(len(item["decoder_input_ids"]) for item in batch)

        source_ids = torch.full(
            (batch_size, source_len), self.pad_id, dtype=torch.long
        )
        decoder_input_ids = torch.full(
            (batch_size, target_len), self.pad_id, dtype=torch.long
        )
        labels = torch.full(
            (batch_size, target_len), self.ignore_index, dtype=torch.long
        )

        for row, item in enumerate(batch):
            src_len = len(item["source_ids"])
            tgt_len = len(item["decoder_input_ids"])
            source_ids[row, :src_len] = torch.tensor(item["source_ids"])
            decoder_input_ids[row, :tgt_len] = torch.tensor(
                item["decoder_input_ids"]
            )
            labels[row, :tgt_len] = torch.tensor(item["labels"])

        return {
            "source_ids": source_ids,
            "source_attention_mask": source_ids.ne(self.pad_id).long(),
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_input_ids.ne(self.pad_id).long(),
            "labels": labels,
        }
