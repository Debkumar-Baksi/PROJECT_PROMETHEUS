import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset

MODEL = "openai-community/gpt2"  # <--------------------------------- change it to your desired huggingface model
OUT = "./my_model"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)
tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL)
ds = load_dataset(
    "starhopp3r/TinyChat"
)  # <----------------------------------change it to your desired TEXT dataset


def tokenize(x):
    return tok(x["text"], truncation=True, max_length=1024)


ds = ds.map(tokenize, batched=True, remove_columns=ds["train"].column_names)
collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=OUT,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    ),
    train_dataset=ds["train"],
    data_collator=collator,
)
trainer.train()
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
model = AutoModelForCausalLM.from_pretrained(OUT).to(device)
tok = AutoTokenizer.from_pretrained(OUT)
while True:
    question = input("You: ")
    if question.lower() == "exit":
        break
    prompt = f"[INST] {question} [/INST]"
    inputs = tok(prompt, return_tensors="pt").to(device)
    output = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tok.eos_token_id,
    )
    answer = output[0][inputs["input_ids"].shape[1] :]
    print("AI:", tok.decode(answer, skip_special_tokens=True))
