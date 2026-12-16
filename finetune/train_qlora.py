"""QLoRA fine-tuning and evaluation on RCAEval."""

import argparse
import json
import re
from pathlib import Path

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

HERE = Path(__file__).resolve().parent

SYSTEM_PROMPT = (
    "You are a root-cause analysis assistant. "
    "Identify the root-cause service from the provided RCAEval evidence. "
    'Return only JSON: {"root_cause": "service_name"}.'
)


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"Dataset is empty: {path}")
    return rows


def messages_for(row):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": row["prompt"]},
    ]


def encode_row(row, tokenizer, max_length):
    messages = messages_for(row)

    prefix_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    full_text = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": row["completion"]}],
        tokenize=False,
        add_generation_prompt=False,
    )

    prefix_ids = tokenizer(
        prefix_text,
        add_special_tokens=False
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False
    )["input_ids"]

    if full_ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("Chat template prefix mismatch.")

    if len(full_ids) > max_length:
        raise ValueError(
            f"Example {row.get('name')} exceeds max_length={max_length}. "
            "Increase --max-length rather than silently truncating the answer."
        )

    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def collate(batch, pad_id):
    max_len = max(len(x["input_ids"]) for x in batch)

    input_ids = []
    attention_masks = []
    labels = []

    for x in batch:
        padding = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * padding)
        attention_masks.append(x["attention_mask"] + [0] * padding)
        labels.append(x["labels"] + [-100] * padding)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def parse_root_cause(text):
    # Extract a JSON object even if the model adds surrounding text.
    for match in re.findall(r"\{.*?\}", text, flags=re.DOTALL):
        try:
            obj = json.loads(match)
            value = obj.get("root_cause")
            if isinstance(value, str) and value.strip():
                return value.strip(), True
        except (json.JSONDecodeError, AttributeError):
            pass
    return None, False


def evaluate(model, tokenizer, rows, split, output_dir):
    model.eval()
    device = model.get_input_embeddings().weight.device
    predictions = []

    for row in rows:
        prompt = tokenizer.apply_chat_template(
            messages_for(row),
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(device)

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        new_tokens = generated[0, inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        predicted, valid_json = parse_root_cause(answer)

        candidates = row["candidates"]
        target = row["target"]

        predictions.append({
            "name": row["name"],
            "fam": row["fam"],
            "fault": row["fault"],
            "target": target,
            "prediction": predicted,
            "valid_json": valid_json,
            "correct": predicted == target,
            "candidate_valid": predicted in candidates if predicted else False,
            "e0_top1": bool(row["e0_top1"]),
            "e0_top3": bool(row["e0_top3"]),
            "raw_output": answer,
        })

    n = len(predictions)

    metrics = {
        "split": split,
        "n": n,
        "valid_json_rate": sum(x["valid_json"] for x in predictions) / n,
        "llm_top1": sum(x["correct"] for x in predictions) / n,
        "prediction_in_candidates": sum(
            x["candidate_valid"] for x in predictions
        ) / n,
        "e0_top1_same_split": sum(x["e0_top1"] for x in predictions) / n,
        "e0_top3_same_split": sum(x["e0_top3"] for x in predictions) / n,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / f"{split}_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (output_dir / f"{split}_metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\n=== {split.upper()} ===")
    print(json.dumps(metrics, indent=2))

    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default="meta-llama/Llama-3.1-8B-Instruct"
    )
    ap.add_argument("--train", default=str(HERE / "train.jsonl"))
    ap.add_argument("--validation", default=str(HERE / "validation.jsonl"))
    ap.add_argument("--test", default=str(HERE / "test.jsonl"))
    ap.add_argument("--out", default=str(HERE / "adapter_llama31_rcaeval"))
    ap.add_argument("--results", default=str(HERE / "evaluation"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-length", type=int, default=1536)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA 4-bit requires a CUDA GPU. "
            "Run this training script on a Linux GPU environment such as Colab."
        )

    train_rows = load_jsonl(args.train)
    validation_rows = load_jsonl(args.validation)
    test_rows = load_jsonl(args.test)

    print(
        f"Train={len(train_rows)} | "
        f"Validation={len(validation_rows)} | "
        f"Test={len(test_rows)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.chat_template is None:
        raise RuntimeError("The selected tokenizer has no chat template.")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        quantization_config=quant_config,
        torch_dtype=torch.float16,
    )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_data = [
        encode_row(row, tokenizer, args.max_length)
        for row in train_rows
    ]

    trainer_args = TrainingArguments(
        output_dir=str(HERE / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=trainer_args,
        train_dataset=train_data,
        data_collator=lambda batch: collate(
            batch, tokenizer.pad_token_id
        ),
    )

    trainer.train()

    model.config.use_cache = True
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)

    print(f"\nAdapter saved to: {args.out}")

    # Validation is used for observation, not for changing the test set.
    evaluate(
        model, tokenizer, validation_rows,
        "validation", Path(args.results)
    )

    # Final held-out evaluation.
    evaluate(
        model, tokenizer, test_rows,
        "test", Path(args.results)
    )


if __name__ == "__main__":
    main()
