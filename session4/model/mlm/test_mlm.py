from mlm_dataset import MLMMaskingCollator


class DemoTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text):
        return [10, 11, 12, 13, 14, 15]


tokenizer = DemoTokenizer()

collator = MLMMaskingCollator(
    tokenizer=tokenizer,
    special_token_ids=[0, 1, 2, 3],
    mask_token_id=3,
    pad_token_id=0,
    vocab_size=100,
    max_length=10,
    masking_probability=0.15,
    seed=42,
)

batch = collator([
    "Example sentence one",
    "Example sentence two",
])

print("\nINPUT IDS:")
print(batch["input_ids"])

print("\nMLM LABELS:")
print(batch["labels"])

print("\nATTENTION MASK:")
print(batch["attention_mask"])

print("\nMLM self-test completed successfully.")
