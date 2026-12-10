from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .parsing import parse_response
from .prompts import RESPONSE_JSON_SCHEMA, build_prompt, format_prompt_for_tokenizer


class HuggingFaceCausalAdapter:
    """Optional open-weight causal-LM adapter. Requires transformers + torch + peft."""

    def __init__(self, model_id: str, revision: str, adapter_path: str | None = None,
                 max_new_tokens: int = 384, device: str | None = None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Model execution requires the optional packages in requirements-model.txt."
            ) from exc
        try:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        except ImportError as exc:
            raise RuntimeError(
                "Structured JSON decoding requires lm-format-enforcer. Install requirements-model.txt."
            ) from exc
        self.torch = torch
        self.model_id = model_id
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, use_fast=True, trust_remote_code=False
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, torch_dtype=load_dtype, trust_remote_code=False
        )
        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("PEFT is required to load a saved LoRA adapter.") from exc
            self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
        else:
            self.model = base
        self.model.to(self.device)
        self.model.eval()
        json_parser = JsonSchemaParser(RESPONSE_JSON_SCHEMA)
        self.prefix_allowed_tokens_fn = build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer, json_parser
        )

    def generate_text(self, prompt: str) -> str:
        formatted_prompt = format_prompt_for_tokenizer(self.tokenizer, prompt, add_generation_prompt=True)
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=1800,
                                add_special_tokens=not bool(getattr(self.tokenizer, "chat_template", None)))
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate(self, task: dict[str, Any]):
        return parse_response(self.generate_text(build_prompt(task)))


def _target_modules(model: Any) -> list[str]:
    candidates = {"q_proj", "k_proj", "v_proj", "o_proj", "query", "value",
                  "query_key_value", "c_attn", "Wqkv"}
    found = set()
    for name, module in model.named_modules():
        if name.split(".")[-1] in candidates and hasattr(module, "weight"):
            found.add(name.split(".")[-1])
    if not found:
        raise RuntimeError("Could not identify common attention projection modules for LoRA. Set target modules for this architecture.")
    return sorted(found)


def train_lora_generation(model_id: str, revision: str, training_rows: list[dict[str, str]],
                          output_dir: str | Path, parent_adapter: str | None = None,
                          epochs: float = 1.0, learning_rate: float = 1e-4,
                          batch_size: int = 1, gradient_accumulation_steps: int = 2,
                          max_length: int = 512, max_steps: int = 18,
                          checkpoint_every_steps: int = 6,
                          resume: bool = False,
                          seed: int = 41) -> dict[str, Any]:
    """Supervised LoRA update; labels mask the prompt and learn only the target response."""
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
        from peft import LoraConfig, PeftModel, get_peft_model
    except ImportError as exc:
        raise RuntimeError("Install requirements-model.txt to run LoRA training.") from exc
    if not training_rows:
        raise ValueError("Training set is empty; refusing to create a model update.")

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=load_dtype, trust_remote_code=False)
    if parent_adapter:
        model = PeftModel.from_pretrained(base, parent_adapter, is_trainable=True)
    else:
        config = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=_target_modules(base),
            bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, config)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    class SFTDataset(Dataset):
        def __init__(self, rows: list[dict[str, str]]):
            self.rows = []
            self.dataset_input_tokens = 0
            self.dataset_supervised_target_tokens = 0
            for row in rows:
                formatted_prompt = format_prompt_for_tokenizer(tokenizer, row["prompt"], add_generation_prompt=True)
                prompt_ids = tokenizer(
                    formatted_prompt,
                    add_special_tokens=not bool(getattr(tokenizer, "chat_template", None)),
                    truncation=True, max_length=min(max_length - 128, 384),
                )["input_ids"]
                target_ids = tokenizer(row["target"] + tokenizer.eos_token, add_special_tokens=False,
                                       truncation=True, max_length=max_length - len(prompt_ids))["input_ids"]
                input_ids = (prompt_ids + target_ids)[:max_length]
                labels = ([-100] * min(len(prompt_ids), len(input_ids)) + target_ids)[:len(input_ids)]
                self.dataset_input_tokens += len(input_ids)
                self.dataset_supervised_target_tokens += sum(1 for token in labels if token != -100)
                self.rows.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels})

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index: int):
            return self.rows[index]

    class PadCollator:
        def __call__(self, features: list[dict[str, list[int]]]):
            # Fixed-length padding makes the input-token budget per optimizer step comparable
            # across arms. The same max_length, batch size, and accumulation are used for all.
            width = max_length
            pad_id = tokenizer.pad_token_id
            batch = {"input_ids": [], "attention_mask": [], "labels": []}
            for item in features:
                pad = width - len(item["input_ids"])
                batch["input_ids"].append(item["input_ids"] + [pad_id] * pad)
                batch["attention_mask"].append(item["attention_mask"] + [0] * pad)
                batch["labels"].append(item["labels"] + [-100] * pad)
            return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    def trainable_fingerprint() -> str:
        import hashlib
        digest = hashlib.sha256()
        for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
            if parameter.requires_grad:
                digest.update(name.encode("utf-8"))
                digest.update(parameter.detach().to(torch.float32).cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    fingerprint_before = trainable_fingerprint()
    trainer_output = output / "trainer_tmp"
    trainer_output.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(
        (p for p in trainer_output.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.rsplit("-", 1)[-1]) if p.name.rsplit("-", 1)[-1].isdigit() else -1,
    )
    resume_checkpoint = str(checkpoints[-1]) if resume and checkpoints else None
    args = TrainingArguments(
        output_dir=str(trainer_output),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=max(1, min(5, checkpoint_every_steps)),
        save_strategy="steps",
        save_steps=checkpoint_every_steps,
        save_total_limit=2,
        report_to=[],
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        fp16=torch.cuda.is_available(),
        bf16=False,
    )
    train_dataset = SFTDataset(training_rows)
    trainer = Trainer(model=model, args=args, train_dataset=train_dataset, data_collator=PadCollator())
    train_output = trainer.train(resume_from_checkpoint=resume_checkpoint)
    final_global_step = int(getattr(trainer.state, "global_step", 0))
    if final_global_step != max_steps:
        raise RuntimeError(
            f"Training stopped at optimizer step {final_global_step}; expected {max_steps}. "
            "The adapter will not be marked complete."
        )
    fingerprint_after = trainable_fingerprint()
    weights_changed = fingerprint_before != fingerprint_after
    if not weights_changed:
        raise RuntimeError("The fine-tuning loop completed without a detectable trainable-weight change.")
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    adapter_weight_files = sorted(
        str(path.relative_to(output)) for path in output.glob("adapter_model.*") if path.is_file()
    )
    if not adapter_weight_files:
        raise RuntimeError("LoRA training completed but no adapter_model weight file was saved.")
    return {"adapter_dir": str(output.resolve()), "trainable_parameters": trainable,
            "total_parameters": total, "training_examples": len(training_rows),
            "optimizer_steps": final_global_step, "requested_optimizer_steps": max_steps,
            "checkpoint_every_steps": checkpoint_every_steps,
            "resume_checkpoint": resume_checkpoint,
            "resumed": bool(resume_checkpoint),
            "adapter_weight_files": adapter_weight_files,
            "padded_input_tokens_per_optimizer_step": max_length * batch_size * gradient_accumulation_steps,
            "max_length": max_length, "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "dataset_unpadded_input_tokens": train_dataset.dataset_input_tokens,
            "dataset_supervised_target_tokens": train_dataset.dataset_supervised_target_tokens,
            "weights_changed": weights_changed,
            "trainable_weights_hash_before": fingerprint_before,
            "trainable_weights_hash_after": fingerprint_after,
            "trainer_metrics": getattr(train_output, "metrics", {}),
            "model_id": model_id, "revision": revision}
