import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling, BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==========================================================
# STEP 1: Load Dataset
# ==========================================================
dataset = load_dataset("json", data_files="final_output.json")["train"]

# Format each example safely
def format_example(example):
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")        # <-- safe access
    output = example.get("output", "")

    # Merge instruction + input + response into one text field
    if input_text.strip():
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"

    return {"text": prompt}

dataset = dataset.map(format_example, remove_columns=dataset.column_names)

# ==========================================================
# STEP 2: Tokenizer
# ==========================================================
model_id = "meta-llama/Llama-3.2-1B"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

# Ensure tokenizer has pad token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=512
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = dataset.map(tokenize, batched=True)

# ==========================================================
# STEP 3: Load Base Model with 4-bit Quantization
# ==========================================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

# ==========================================================
# STEP 4: Apply LoRA (Parameter-Efficient Fine-Tuning)
# ==========================================================
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# ==========================================================
# STEP 5: Training Arguments
# ==========================================================
training_args = TrainingArguments(
    output_dir="./llama3-qLoRA-checkpoints",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,
    report_to="none",
    optim="paged_adamw_8bit",    # Recommended for QLoRA
    warmup_ratio=0.05,
)

# ==========================================================
# STEP 6: Trainer
# ==========================================================
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)

# ==========================================================
# STEP 7: Train!
# ==========================================================
trainer.train()

# ==========================================================
# STEP 8: Save Final Model (LoRA adapters + tokenizer)
# ==========================================================
model.save_pretrained("llama3-1B-qLoRA-finetuned")
tokenizer.save_pretrained("llama3-1B-qLoRA-finetuned")

print("✅ Training complete! Fine-tuned LoRA adapter saved in 'llama3-1B-qLoRA-finetuned/'")
