"""Self-contained QLoRA fine-tuning + GGUF Q4_K_M export script for Kaggle GPU (T4/P100).

Run on Kaggle with Accelerator = GPU T4 x2 (or P100) and Internet = ON.
"""

from __future__ import annotations

import glob
import os
import subprocess
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
_train_matches = glob.glob("/kaggle/input/**/train.jsonl", recursive=True)
_val_matches = glob.glob("/kaggle/input/**/val.jsonl", recursive=True)
TRAIN_JSONL = _train_matches[0] if _train_matches else "/kaggle/input/sql-splits/train.jsonl"
VAL_JSONL = _val_matches[0] if _val_matches else "/kaggle/input/sql-splits/val.jsonl"
ADAPTER_DIR = "/kaggle/working/qwen25-1.5b-sql-lora"
MERGED_DIR = "/kaggle/working/qwen25-1.5b-sql-merged"
GGUF_OUT = "/kaggle/working/qwen2.5-1.5b-sql-q4_k_m.gguf"


def main() -> None:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_files = {"train": TRAIN_JSONL, "validation": VAL_JSONL}
    dataset = load_dataset("json", data_files=data_files)

    def format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    dataset = dataset.map(format_chat)

    training_args = TrainingArguments(
        output_dir=ADAPTER_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,  # effective batch size = 16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        num_train_epochs=1,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="no",
        fp16=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
    )
    trainer.train()
    trainer.model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)

    # Merge LoRA into FP16 base model for GGUF export
    from peft import PeftModel

    base_fp16 = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="cpu")
    merged = PeftModel.from_pretrained(base_fp16, ADAPTER_DIR).merge_and_unload()
    merged.save_pretrained(MERGED_DIR)
    tokenizer.save_pretrained(MERGED_DIR)

    # Convert merged HF model -> GGUF Q4_K_M using llama.cpp
    if not Path("/kaggle/working/llama.cpp").exists():
        subprocess.run(["git", "clone", "--depth=1", "https://github.com/ggml-org/llama.cpp", "/kaggle/working/llama.cpp"], check=True)
    subprocess.run(
        ["python3", "/kaggle/working/llama.cpp/convert_hf_to_gguf.py", MERGED_DIR, "--outfile", "/kaggle/working/model-f16.gguf", "--outtype", "f16"],
        check=True,
    )
    subprocess.run(["cmake", "-B", "/kaggle/working/llama.cpp/build", "/kaggle/working/llama.cpp"], check=True)
    subprocess.run(["cmake", "--build", "/kaggle/working/llama.cpp/build", "--target", "llama-quantize", "-j4"], check=True)
    subprocess.run(
        ["/kaggle/working/llama.cpp/build/bin/llama-quantize", "/kaggle/working/model-f16.gguf", GGUF_OUT, "Q4_K_M"],
        check=True,
    )
    print(f"Done! Download {GGUF_OUT} ({os.path.getsize(GGUF_OUT) / 1e9:.2f} GB) to models/")


if __name__ == "__main__":
    main()

