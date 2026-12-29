#!/usr/bin/env python3
"""Evaluate JSON extraction on a held-out annotated chat JSONL file."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

def normalize(value: str) -> str:
    return " ".join(value.strip().split()).lower()


from extraction_schema import parse_json_output, strict_json_output


def span_text(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n")


def evidence_summary(supported: int, predicted: int, samples_with_evidence: int, samples: int):
    return {"support_precision": supported / predicted if predicted else None,
            "predicted_spans": predicted, "supported_spans": supported,
            "sample_coverage": samples_with_evidence / samples if samples else None}


def prf(counts: Counter[str]) -> dict[str, float | None]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="held-out messages JSONL")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="new private directory outside the repository")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--compute-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument('--rules',type=Path)
    parser.add_argument('--token-policy',type=Path)
    parser.add_argument('--adapter-binding',type=Path)
    parser.add_argument('--allow-reviewed-candidates',action='store_true')
    args = parser.parse_args()
    from model_execution_policy import require_model_execution
    require_model_execution('inference')
    from local_event_producer import local_artifacts
    from event_producer_sources import validate_policy
    from build_sft_dataset import system_prompt, user_prompt
    model_files,tokenizer_files=local_artifacts(Path(args.model))
    if bool(args.rules)!=bool(args.token_policy):raise ValueError('Shared rules and token policy are required together')
    rules=json.loads(args.rules.read_text()) if args.rules else None
    policy=validate_policy(json.loads(args.token_policy.read_text())) if args.token_policy else None
    system_prompt(rules)
    if args.max_new_tokens is None:args.max_new_tokens=policy['max_new_tokens'] if policy else 256
    if policy and args.max_new_tokens!=policy['max_new_tokens']:raise ValueError('Generation budget differs from frozen token policy')
    if args.adapter:
        if policy is None or not policy['adapter_supported_in_this_version'] or args.adapter_binding is None:
            raise ValueError('Adapter evaluation requires v2 token policy and artifact binding')
        from extraction_runtime_contract import validate_adapter_binding
        validate_adapter_binding(args.adapter,args.adapter_binding,model_files,tokenizer_files,policy,rules)
    if args.output_dir.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Licensed extractor predictions must remain outside the repository")
    if args.output_dir.exists():
        raise FileExistsError("Use a new private directory; evaluation records are not overwritten")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Extractor evaluation requires a CUDA GPU")
    if not args.data.is_file():
        raise FileNotFoundError(args.data)
    if args.adapter and not args.adapter.is_dir():
        raise FileNotFoundError(args.adapter)
    if args.compute_dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bfloat16; use --compute-dtype fp16")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    dtype = torch.bfloat16 if args.compute_dtype == "bf16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        torch_dtype=dtype,
        device_map="auto", local_files_only=True, trust_remote_code=False, use_safetensors=True,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False, local_files_only=True)
    model.eval()

    direction_labels = ["改善", "恶化", "基本稳定", "混合", "不明确"]
    confusion: Counter[tuple[str, str]] = Counter()
    cause_counts: Counter[str] = Counter()
    evidence_counts: Counter[str] = Counter()
    total = parseable = strict_parseable = supported_evidence = predicted_evidence = samples_with_evidence = 0
    unavailable_records = []
    predictions_path = args.output_dir / "predictions.jsonl"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with args.data.open("r", encoding="utf-8") as source, predictions_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as predictions:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            messages = item["messages"]
            if len(messages) < 3 or messages[-1].get("role") != "assistant":
                raise ValueError(f"{args.data}:{line_no}: malformed evaluation messages")
            prompt_messages = messages[:-1]
            gold = json.loads(messages[-1]["content"])
            if item.get('human_gold') is False and not args.allow_reviewed_candidates:
                raise ValueError('Candidate evaluation requires explicit --allow-reviewed-candidates; not Gold')
            unavailable = None
            if policy is not None:
                from event_producer_tokens import tokenize_body, TokenPolicyUnavailable
                body = item.get('source_text')
                if prompt_messages != [{'role':'system','content':system_prompt(rules)},
                                       {'role':'user','content':user_prompt(body)}]:
                    raise ValueError('Evaluation prompt differs from shared rules')
                try:
                    arrays,_=tokenize_body(tokenizer,body,policy,rules=rules)
                    prompt_ids=torch.tensor(arrays['input_ids'][None,:],dtype=torch.long,device=model.device)
                except TokenPolicyUnavailable as error:
                    unavailable=str(error)
                    unavailable_records.append({'line':line_no,'record_id':item.get('record_id'),'reason':unavailable})
            else:
                prompt_ids = tokenizer.apply_chat_template(prompt_messages,tokenize=True,
                    add_generation_prompt=True,enable_thinking=False,return_tensors='pt').to(model.device)
            if unavailable is None:
                with torch.inference_mode():
                    generated = model.generate(input_ids=prompt_ids,max_new_tokens=args.max_new_tokens,
                        do_sample=False,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
                decoded = tokenizer.decode(generated[0, prompt_ids.shape[1]:], skip_special_tokens=True)
            else:
                decoded = ''
            prediction = parse_json_output(decoded)
            strict_parseable += strict_json_output(decoded) is not None
            total += 1
            if prediction is not None:
                parseable += 1
            gold_direction = gold.get("direction", "不明确")
            predicted_direction = prediction.get("direction", "解析失败") if prediction else "解析失败"
            confusion[(gold_direction, predicted_direction)] += 1

            gold_causes = {normalize(value) for value in gold.get("causes", []) if normalize(value)}
            predicted_causes = {
                normalize(value) for value in (prediction.get("causes", []) if prediction else []) if normalize(value)
            }
            cause_counts["tp"] += len(gold_causes & predicted_causes)
            cause_counts["fp"] += len(predicted_causes - gold_causes)
            cause_counts["fn"] += len(gold_causes - predicted_causes)

            gold_evidence = {span_text(value) for value in gold.get("evidence", []) if value.strip()}
            predicted_evidence_set = {
                span_text(value) for value in (prediction.get("evidence", []) if prediction else []) if value.strip()
            }
            evidence_counts["tp"] += len(gold_evidence & predicted_evidence_set)
            evidence_counts["fp"] += len(predicted_evidence_set - gold_evidence)
            evidence_counts["fn"] += len(gold_evidence - predicted_evidence_set)
            body = item.get("source_text")
            if body is None:
                user_content = " ".join(message["content"] for message in prompt_messages if message["role"] == "user")
                match = re.search(r"<公告正文>(.*?)</公告正文>", user_content, re.DOTALL)
                if match is None:
                    raise ValueError("Evaluation requires source_text or marked announcement body")
                body = match.group(1)
            source_text = span_text(body)
            samples_with_evidence += bool(predicted_evidence_set)
            predicted_evidence += len(predicted_evidence_set)
            supported_evidence += sum(span in source_text for span in predicted_evidence_set)
            predictions.write(json.dumps({
                "line": line_no,
                "gold": gold,
                "prediction": prediction,
                "raw_output": decoded,
            }, ensure_ascii=False) + "\n")

    direction_f1 = {}
    for label in direction_labels:
        tp = confusion[(label, label)]
        fp = sum(confusion[(other, label)] for other in direction_labels if other != label)
        fn = sum(confusion[(label, other)] for other in direction_labels if other != label) + confusion[(label, "解析失败")]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        direction_f1[label] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    present_labels=[label for label in direction_labels if sum(confusion[(label,pred)] for pred in direction_labels+['解析失败'])>0]
    report = {
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "gpu": torch.cuda.get_device_name(0),
        "samples": total,
        "strict_json_parse_rate": strict_parseable / total if total else 0.0,
        "permissive_json_parse_rate": parseable / total if total else 0.0,
        "direction_accuracy": sum(confusion[(label, label)] for label in direction_labels) / total if total else 0.0,
        "direction_macro_f1": sum(direction_f1.values()) / len(direction_f1),
        "direction_macro_f1_present_gold_classes": sum(direction_f1[label] for label in present_labels)/len(present_labels) if present_labels else None,
        "direction_labels_absent_from_gold": [label for label in direction_labels if label not in present_labels],
        "direction_f1_by_class": direction_f1,
        "cause_exact_phrase_micro": prf(cause_counts),
        "evidence_exact_span_micro": prf(evidence_counts),
        "predicted_evidence_supported_by_input_rate": supported_evidence / predicted_evidence if predicted_evidence else None,
        "evidence_coverage_and_support": evidence_summary(supported_evidence, predicted_evidence, samples_with_evidence, total),
        "predictions": str(predictions_path.resolve()),
        "token_policy": policy,
        "shared_rules_version": rules['version'] if rules else None,
        "candidate_evaluation_explicitly_allowed_not_Gold": args.allow_reviewed_candidates,
        "unavailable_records_counted_as_errors": unavailable_records,
        "limitation": "Cause/evidence exact match is strict; report it with manual review and direction macro-F1, not alone.",
    }
    report_path = args.output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
