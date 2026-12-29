#!/usr/bin/env python3
"""Single-GPU QLoRA SFT runner for the manually labeled announcement dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

class ChatJsonlDataset:
    def __init__(self, path: Path, tokenizer: Any, max_length: int, policy=None, rules=None, allow_candidates=False):
        self.rows: list[dict[str, list[int]]] = []
        self.skipped_too_long = 0
        self.unavailable_records = []
        with path.open("r", encoding="utf-8") as source:
            for line_no, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                messages = item.get("messages")
                if not isinstance(messages, list) or len(messages) < 3:
                    raise ValueError(f"{path}:{line_no}: expected system/user/assistant messages")
                if messages[-1].get("role") != "assistant":
                    raise ValueError(f"{path}:{line_no}: last message must be assistant target")
                if item.get('human_gold') is False and not allow_candidates:
                    raise ValueError('Candidate supervision requires explicit --allow-reviewed-candidates; not Gold')
                if policy is not None:
                    from event_producer_tokens import tokenize_supervised, TokenPolicyUnavailable
                    from build_sft_dataset import system_prompt, user_prompt
                    body=item.get('source_text')
                    if messages[:-1] != [{'role':'system','content':system_prompt(rules)},
                                         {'role':'user','content':user_prompt(body)}]:
                        raise ValueError('Dataset prompt differs from shared production rules')
                    try:
                        encoded,_=tokenize_supervised(tokenizer,body,json.loads(messages[-1]['content']),policy,rules=rules)
                    except TokenPolicyUnavailable as error:
                        self.skipped_too_long+=('budget' in str(error))
                        self.unavailable_records.append({'line':line_no,'record_id':item.get('record_id'),'reason':str(error)})
                        continue
                    if len(encoded['input_ids'])>max_length:
                        self.skipped_too_long+=1
                        continue
                    self.rows.append({key:encoded[key].tolist() for key in ('input_ids','labels')})
                    continue
                try:
                    prefix_ids = tokenizer.apply_chat_template(
                        messages[:-1],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    full_ids = tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=False,
                        enable_thinking=False,
                    )
                except TypeError as exc:
                    raise RuntimeError(
                        "Tokenizer chat template must support enable_thinking=False; "
                        "use a recent Transformers release with Qwen3 support."
                    ) from exc
                if full_ids[:len(prefix_ids)] != prefix_ids:
                    raise ValueError(f"{path}:{line_no}: chat template prefix mismatch")
                if len(full_ids) > max_length or len(full_ids) <= len(prefix_ids):
                    self.skipped_too_long += 1
                    continue
                labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids):]
                self.rows.append({"input_ids": full_ids, "labels": labels})
        if not self.rows:
            raise ValueError(f"No usable samples in {path}; check annotation splits and max length")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.rows[index]


class CausalPaddingCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, rows: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        import torch
        max_length = max(len(row["input_ids"]) for row in rows)
        if self.pad_to_multiple_of:
            multiple = self.pad_to_multiple_of
            max_length = ((max_length + multiple - 1) // multiple) * multiple
        input_ids = torch.full((len(rows), max_length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), max_length), dtype=torch.long)
        labels = torch.full((len(rows), max_length), -100, dtype=torch.long)
        for index, row in enumerate(rows):
            length = len(row["input_ids"])
            input_ids[index, :length] = torch.tensor(row["input_ids"], dtype=torch.long)
            attention_mask[index, :length] = 1
            labels[index, :length] = torch.tensor(row["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen3-8b-qlora"))
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--compute-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument('--rules',type=Path)
    parser.add_argument('--token-policy',type=Path)
    parser.add_argument('--allow-reviewed-candidates',action='store_true')
    args = parser.parse_args()
    from model_execution_policy import require_model_execution
    require_model_execution('training')
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
    from local_event_producer import local_artifacts
    from event_producer_sources import validate_policy
    from build_sft_dataset import system_prompt
    from validation_io import fingerprints, write_json, unchanged
    model_files,tokenizer_files=local_artifacts(Path(args.model))
    if args.output_dir.exists():raise FileExistsError('Use a new output directory, never overwrite weights or reports')
    if bool(args.rules)!=bool(args.token_policy):raise ValueError('Shared rules and token policy must be supplied together')
    rules=json.loads(args.rules.read_text()) if args.rules else None
    policy=validate_policy(json.loads(args.token_policy.read_text())) if args.token_policy else None
    if policy and args.max_length!=policy['max_total_tokens']:raise ValueError('Training max length differs from shared token policy')
    system_prompt(rules)

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA runner requires a CUDA GPU; use the rented GPU environment.")
    for path in (args.train, args.validation):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.test and not args.test.is_file():
        raise FileNotFoundError(args.test)
    protected=[args.train,args.validation,Path(__file__),*model_files.values(),*tokenizer_files.values()]
    if args.test:protected.append(args.test)
    if args.rules:protected.extend([args.rules,args.token_policy])
    input_before=fingerprints(protected)

    compute_dtype = torch.bfloat16 if args.compute_dtype == "bf16" else torch.float16
    if args.compute_dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bfloat16; rerun with --compute-dtype fp16")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        torch_dtype=compute_dtype,
        device_map="auto", local_files_only=True, trust_remote_code=False, use_safetensors=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_dataset = ChatJsonlDataset(args.train, tokenizer, args.max_length, policy, rules, args.allow_reviewed_candidates)
    validation_dataset = ChatJsonlDataset(args.validation, tokenizer, args.max_length, policy, rules, args.allow_reviewed_candidates)
    test_dataset = ChatJsonlDataset(args.test, tokenizer, args.max_length, policy, rules, args.allow_reviewed_candidates) if args.test else None
    data_collator = CausalPaddingCollator(tokenizer.pad_token_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        warmup_ratio=0.05,
        weight_decay=0.0,
        lr_scheduler_type="cosine",
        logging_strategy="steps",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=args.compute_dtype == "bf16",
        fp16=args.compute_dtype == "fp16",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "best_adapter"))
    tokenizer.save_pretrained(args.output_dir / "best_adapter")
    if policy is not None:
        from extraction_runtime_contract import adapter_binding
        binding=adapter_binding(args.output_dir/'best_adapter',model_files,tokenizer_files,policy,rules,
                                fingerprints([args.train,args.validation]))
        write_json(args.output_dir/'best_adapter/adapter_binding.json',binding)
    validation_metrics = trainer.evaluate(metric_key_prefix="validation")
    test_metrics = trainer.evaluate(test_dataset, metric_key_prefix="test") if test_dataset else {}
    report = {
        "model": args.model,
        "input_and_code_sha256": input_before,
        "gpu": torch.cuda.get_device_name(0),
        "quantization": "4-bit NF4 with double quantization",
        "compute_dtype": args.compute_dtype,
        "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha, "dropout": 0.05},
        "train_rows_used": len(train_dataset),
        "validation_rows_used": len(validation_dataset),
        "test_rows_used": len(test_dataset) if test_dataset else 0,
        "train_rows_skipped_for_length": train_dataset.skipped_too_long,
        "validation_rows_skipped_for_length": validation_dataset.skipped_too_long,
        "test_rows_skipped_for_length": test_dataset.skipped_too_long if test_dataset else 0,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "adapter_dir": str(args.output_dir / "best_adapter"),
        "token_policy": policy,
        "shared_rules_version": rules['version'] if rules else None,
        "candidate_supervision_explicitly_allowed_not_Gold": args.allow_reviewed_candidates,
        "unavailable_records": {'train':train_dataset.unavailable_records,
            'validation':validation_dataset.unavailable_records,'test':test_dataset.unavailable_records if test_dataset else []},
    }
    unchanged(input_before)
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
