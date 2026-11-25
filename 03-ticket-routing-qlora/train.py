"""Fine-tune Qwen2.5-3B-Instruct with QLoRA to route tickets.

    python train.py --n-train 1000
    python train.py --n-train 3000 --epochs 2 --name main

QLoRA in three steps:
1. load the base model with its weights quantized to 4 bits (NF4), so the
   3B model needs about 2.5 GB of GPU memory instead of 6 GB;
2. freeze those weights and add small trainable LoRA matrices to every
   linear layer;
3. train only the LoRA matrices, computing the loss only on the answer, the
   JSON, not on the prompt.

The adapter (about 120 MB) goes to runs/<name>/adapter, the loss history to
runs/<name>/log_history.json.
"""

import argparse
import json
import time

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

from common import BASE_MODEL, DATA, RUNS, SEED, prompt_messages, read_jsonl, target_json


def to_dataset(rows):
    # The prompt-completion format: TRL applies the chat template to both
    # parts and masks the prompt tokens out of the loss.
    return Dataset.from_list(
        [
            {
                "prompt": prompt_messages(r),
                "completion": [{"role": "assistant", "content": target_json(r)}],
            }
            for r in rows
        ]
    )


def load_4bit(model_name):
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    return AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0}
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"n{args.n_train}"
    out = RUNS / name
    set_seed(SEED)

    train = to_dataset(read_jsonl(DATA / "train.jsonl")[: args.n_train])
    val = to_dataset(read_jsonl(DATA / "val.jsonl"))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = load_4bit(BASE_MODEL)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    steps = int(args.epochs * len(train) / (args.batch * args.grad_accum))
    config = SFTConfig(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, steps // 20),
        max_length=768,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=max(1, steps // 50),
        eval_strategy="steps",
        eval_steps=max(1, steps // 10),
        save_strategy="no",
        report_to="none",
        seed=SEED,
    )
    trainer = SFTTrainer(
        model=model, args=config, train_dataset=train, eval_dataset=val, processing_class=tokenizer
    )
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    trainer.model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    info = {
        "n_train": len(train),
        "epochs": args.epochs,
        "lr": args.lr,
        "rank": args.rank,
        "effective_batch": args.batch * args.grad_accum,
        "minutes": round(minutes, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(info)


if __name__ == "__main__":
    main()
