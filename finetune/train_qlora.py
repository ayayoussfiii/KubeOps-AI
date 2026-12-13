"""QLoRA fine-tuning. Needs a CUDA GPU (e.g. Google Colab) and bitsandbytes.
--no-4bit runs plain LoRA, useful only for a small smoke test on CPU."""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainingArguments)

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default=str(HERE / "train.jsonl"))
    ap.add_argument("--out", default=str(HERE / "adapter"))
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    kwargs = {}
    if not a.no_4bit:
        kwargs = {"device_map": "auto", "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)}
    model = AutoModelForCausalLM.from_pretrained(a.model, **kwargs)
    if not a.no_4bit:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))

    examples = []
    for line in open(a.data):
        row = json.loads(line)
        prompt = tok(row["prompt"])["input_ids"]
        answer = tok(row["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        examples.append({"input_ids": (prompt + answer)[:1024],
                         "labels": ([-100] * len(prompt) + answer)[:1024]})

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda k, v: torch.tensor([b[k] + [v] * (n - len(b[k])) for b in batch])
        ids = pad("input_ids", tok.pad_token_id)
        mask = torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"]))
                             for b in batch])
        return {"input_ids": ids, "labels": pad("labels", -100), "attention_mask": mask}

    args = TrainingArguments(output_dir=str(HERE / "checkpoints"), num_train_epochs=a.epochs,
                             max_steps=a.max_steps, per_device_train_batch_size=4,
                             learning_rate=2e-4, logging_steps=10, save_strategy="no",
                             report_to="none", fp16=not a.no_4bit)
    Trainer(model=model, args=args, train_dataset=examples, data_collator=collate).train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("adapter saved to", a.out)


if __name__ == "__main__":
    main()
