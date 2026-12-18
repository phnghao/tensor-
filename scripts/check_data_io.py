
from a2q.config import ConfigLoader
from a2q.data_io import (
    create_validation_dataloader,
    load_tokenized_dataset,
    load_tokenizer,
)

config = ConfigLoader().load()

tokenizer = load_tokenizer(config.paths.checkpoint_dir)

dataset = load_tokenized_dataset(
    jsonl_path=config.paths.dataset_path,
    tokenizer=tokenizer,
    max_length=config.inference.max_length,
)

loader = create_validation_dataloader(
    dataset,
    batch_size=config.inference.batch_size,
    seed=config.settings.seed,
)

print("Validation samples:", len(dataset))
print("Number of batches:", len(loader))

first_batch = next(iter(loader))

print("Input shape:", tuple(first_batch["input_ids"].shape))
print("Label shape:", tuple(first_batch["labels"].shape))
print("First sample indices:", first_batch["idx"][:5].tolist())
