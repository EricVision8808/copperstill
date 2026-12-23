"""Supervised distillation trainer using transformers.Trainer directly (avoids trl#6483 on Qwen3.5)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.model_utils import (
    get_qwen35_lora_target_modules,
    load_qwen35_model_and_tokenizer,
    save_qwen35_checkpoint,
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@dataclass
class AssistantOnlyCollator:
    """Applies Qwen3.5 chat template and masks all non-assistant tokens with -100."""

    tokenizer: Any
    max_seq_len: int = 4096

    def _encode_example(self, item: Dict[str, Any]) -> Dict[str, List[int]]:
        messages = item["messages"]
        tools = item.get("tools")

        prompt_msgs = messages[:-1]
        assert messages[-1]["role"] == "assistant", "Last SFT message must be assistant."

        tmpl_kwargs: Dict[str, Any] = {"tokenize": False}
        if tools:
            tmpl_kwargs["tools"] = tools

        prompt_text = self.tokenizer.apply_chat_template(
            prompt_msgs,
            add_generation_prompt=True,
            **tmpl_kwargs,
        )
        full_text = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=False,
            **tmpl_kwargs,
        )

        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > self.max_seq_len:
            full_ids = full_ids[: self.max_seq_len]

        mask_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * mask_len + full_ids[mask_len:]

        # Guarantee at least one supervised token if prompt truncation happened
        if all(x == -100 for x in labels) and full_ids:
            labels[-1] = full_ids[-1]

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        encoded = [self._encode_example(item) for item in features]
        max_len = max(len(e["input_ids"]) for e in encoded)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

        input_ids, attention_mask, labels = [], [], []
        for e in encoded:
            pad_n = max_len - len(e["input_ids"])
            input_ids.append(e["input_ids"] + [pad_id] * pad_n)
            attention_mask.append(e["attention_mask"] + [0] * pad_n)
            labels.append(e["labels"] + [-100] * pad_n)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class ListDataset:
    def __init__(self, items: List[Dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def run_sft(
    data_path: Path,
    output_dir: Path,
    model_name: str = "Qwen/Qwen3.5-4B",
    use_base: bool = False,
    use_lora: bool = False,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    learning_rate: float = 1.5e-5,
    num_epochs: float = 2.0,
    batch_size: int = 1,
    grad_accum: int = 16,
    max_seq_len: int = 4096,
    max_steps: int = -1,
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.01,
    optimizer: str = "adamw_8bit",
) -> Dict[str, Any]:
    from transformers import Trainer, TrainingArguments

    if use_base and model_name == "Qwen/Qwen3.5-4B":
        model_name = "Qwen/Qwen3.5-4B-Base"

    rows = _load_jsonl(data_path)
    if not rows:
        raise ValueError(f"SFT dataset is empty: {data_path}")

    print(f"[sft] Loading {model_name} (use_lora={use_lora}, examples={len(rows)})...")
    model, tokenizer = load_qwen35_model_and_tokenizer(
        model_name,
        for_training=True,
        gradient_checkpointing=True,
    )

    if use_lora:
        from peft import LoraConfig, get_peft_model

        targets = get_qwen35_lora_target_modules(model)
        print(f"[sft] Applying LoRA r={lora_r} alpha={lora_alpha} to modules: {targets}")
        peft_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
    else:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"[sft] Full-parameter BF16 SFT (vision frozen): {trainable:,}/{total:,} trainable params ({100*trainable/total:.1f}%)")

    import inspect

    output_dir.mkdir(parents=True, exist_ok=True)
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kwargs = (
        {"warmup_ratio": warmup_ratio}
        if "warmup_ratio" in ta_params
        else {"warmup_steps": warmup_ratio}
    )
    train_args = TrainingArguments(
        output_dir=str(output_dir / "trainer_tmp"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        lr_scheduler_type="cosine",
        weight_decay=weight_decay,
        bf16=True,
        fp16=False,
        optim=optimizer,
        logging_steps=10,
        save_strategy="no",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        report_to="none",
        dataloader_pin_memory=True,
        **warmup_kwargs,
    )

    t0 = time.time()
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ListDataset(rows),
        data_collator=AssistantOnlyCollator(tokenizer=tokenizer, max_seq_len=max_seq_len),
    )
    train_out = trainer.train()
    elapsed = time.time() - t0

    if use_lora:
        print("[sft] Merging LoRA adapter into clean BF16 Qwen3_5ForConditionalGeneration...")
        model = model.merge_and_unload()

    save_qwen35_checkpoint(model, tokenizer, str(output_dir))

    import gc
    import torch

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = {
        "model_source": model_name,
        "use_lora": use_lora,
        "num_examples": len(rows),
        "train_loss": float(getattr(train_out, "training_loss", 0.0)),
        "global_step": int(getattr(train_out, "global_step", 0)),
        "wall_time_s": round(elapsed, 1),
    }
    metrics_path = output_dir / "train_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[sft] Saved BF16 checkpoint to {output_dir} | loss={metrics['train_loss']:.4f} | {elapsed:.1f}s")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Distillation SFT for Qwen3.5-4B via transformers.Trainer.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--use-base", action="store_true")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--optimizer", type=str, default="adamw_8bit")
    args = parser.parse_args()

    run_sft(
        data_path=args.data,
        output_dir=args.output_dir,
        model_name=args.model,
        use_base=args.use_base,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        max_steps=args.max_steps,
        optimizer=args.optimizer,
    )


if __name__ == "__main__":
    main()
