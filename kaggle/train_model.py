import json
import os
import glob
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))
EPOCHS = int(os.getenv("EPOCHS", "3"))

# The kernel is pushed with train.jsonl beside this script.
possible = [
    Path("/kaggle/working/train.jsonl"),
    Path("train.jsonl"),
]
for p in possible:
    if p.exists():
        TRAIN_FILE = p
        break
else:
    matches = list(Path("/kaggle/working").glob("**/train.jsonl"))
    if not matches:
        raise FileNotFoundError("train.jsonl was not found in the Kaggle kernel files.")
    TRAIN_FILE = matches[0]

OUT_DIR = Path("/kaggle/working/model_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

examples = []
with TRAIN_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            examples.append(json.loads(line))

if len(examples) < 2:
    raise RuntimeError("Need at least 2 training examples.")

# Keep the exact prompts generated locally.
dataset = Dataset.from_list([{"text": x["text"]} for x in examples])

test_size = max(1, min(2, len(dataset) // 5))
if len(dataset) <= 2:
    train_ds = dataset
    eval_ds = dataset
else:
    split = dataset.train_test_split(test_size=test_size, seed=42)
    train_ds = split["train"]
    eval_ds = split["test"]

print(f"Training examples: {len(train_ds)}")
print(f"Validation examples: {len(eval_ds)}")
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

dtype = torch.float16 if torch.cuda.is_available() else torch.float32
print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

train_tok = train_ds.map(tokenize, batched=True, remove_columns=["text"])
eval_tok = eval_ds.map(tokenize, batched=True, remove_columns=["text"])

args = TrainingArguments(
    output_dir=str(OUT_DIR / "checkpoints"),
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=2 if torch.cuda.is_available() else 1,
    per_device_eval_batch_size=2 if torch.cuda.is_available() else 1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    weight_decay=0.01,
    warmup_ratio=0.05,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    report_to="none",
    fp16=torch.cuda.is_available(),
    bf16=False,
    save_total_limit=1,
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=eval_tok,
    processing_class=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

print("TRAINING_START")
result = trainer.train()
print("TRAINING_COMPLETE")
print(f"FINAL_LOSS={getattr(result, 'training_loss', 0.0)}")

adapter_dir = OUT_DIR / "adapter"
adapter_dir.mkdir(parents=True, exist_ok=True)
trainer.save_model(str(adapter_dir))
tokenizer.save_pretrained(str(adapter_dir))

metadata = {
    "model_name": MODEL_NAME,
    "epochs": EPOCHS,
    "training_examples": len(examples),
    "final_loss": float(getattr(result, "training_loss", 0.0)),
}
with (OUT_DIR / "training_metadata.json").open("w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("OUTPUT_READY")
print(str(OUT_DIR))
