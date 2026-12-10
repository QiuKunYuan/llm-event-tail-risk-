"""CPU-only frozen-event interchange. Never loads/downloads a model or invents real vectors.

An external producer must supply local artifact hashes, token roles/character offsets,
and frozen hidden states. CPU pooling validates the declared body-only range, but does
not certify the producer's inference or historical disclosure version. Empty/unavailable
caches are explicit, not zero-vector stand-ins. JSON and body availability are separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from annotation_validation import DIRECTIONS, canonical_newlines
from extraction_schema import strict_json_output
from validation_io import fingerprints, new_private_directory, sha256, unchanged

SCHEMA = "frozen-event-cache-cpu-v1"
BODY_SCOPE = "body_only_excluding_system_wrapper_padding_generated_answer"
PREDICTED_ORDER = ["predicted_direction_" + direction for direction in DIRECTIONS]
IDENTITY_FIELDS = {"model_sha256", "tokenizer_sha256", "template_sha256", "body_scope",
                   "pooling", "hidden_layer", "max_body_tokens", "truncation", "token_range_convention"}


def digest_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def text_hash(body):
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def atomic_json(path, value):
    """Publish one durable complete JSON checkpoint; temporary files stay private."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def artifact_identity(model_files, tokenizer_files, template_file, *, hidden_layer=-1,
                      max_body_tokens=4096, truncation="reject"):
    """Hash exact local bytes (including adapters when supplied), never model names.

    Bundle keys are stable relative artifact names; paths are only read, never fetched.
    The caller must include all weight/config/adapter and tokenizer artifacts.
    """
    def bundle(files):
        if not files or any(not isinstance(name, str) or not name for name in files):
            raise ValueError("Nonempty named local artifact bundles required")
        return digest_json({name: sha256(path) for name, path in sorted(files.items())})
    identity = {"model_sha256": bundle(model_files), "tokenizer_sha256": bundle(tokenizer_files),
                "template_sha256": sha256(template_file), "body_scope": BODY_SCOPE,
                "pooling": "mean_float32", "hidden_layer": hidden_layer,
                "max_body_tokens": max_body_tokens, "truncation": truncation,
                "token_range_convention": "zero_based_half_open_body_character_offsets"}
    validate_identity(identity)
    return identity


def validate_identity(identity):
    if set(identity) != IDENTITY_FIELDS or not all(is_hash(identity[k]) for k in
                                                 ("model_sha256", "tokenizer_sha256", "template_sha256")):
        raise ValueError("Exact frozen model/tokenizer/template identity required")
    if (identity["body_scope"] != BODY_SCOPE or identity["pooling"] != "mean_float32" or
            identity["token_range_convention"] != "zero_based_half_open_body_character_offsets" or
            type(identity["hidden_layer"]) is not int or type(identity["max_body_tokens"]) is not int or
            identity["max_body_tokens"] < 1 or identity["truncation"] not in {"reject", "prefix"}):
        raise ValueError("Unsupported body pooling/range policy")


def body_vector(body, arrays, token_range, identity):
    """Validate body-only offsets/roles and mean supplied frozen states on CPU.

    Offsets are in the *original body*, not the system/chat wrapper. Overlap is allowed
    for multi-token characters; gaps, padding, wrappers and generated answers are not.
    This validates producer declarations, not tokenizer correctness or GPU execution.
    """
    validate_identity(identity)
    required = {"input_ids", "attention_mask", "token_roles", "body_offsets", "hidden_states"}
    if set(arrays) != required or not body.strip():
        raise ValueError("Nonempty source body and exact producer array schema required")
    ids, mask, roles, offsets, states = (arrays[k] for k in
                                       ("input_ids", "attention_mask", "token_roles", "body_offsets", "hidden_states"))
    if (ids.ndim != 1 or ids.dtype != np.dtype("int64") or (ids < 0).any() or
            mask.dtype != np.dtype("bool") or mask.shape != ids.shape or roles.shape != ids.shape or
            roles.dtype.kind not in "US" or offsets.shape != (len(ids), 2) or
            offsets.dtype != np.dtype("int64") or states.ndim != 2 or len(states) != len(ids) or
            states.shape[1] < 1 or states.dtype not in (np.dtype("float32"), np.dtype("float64"))):
        raise ValueError("Producer token/state shape or dtype mismatch")
    if not set(roles.tolist()) <= {"system", "wrapper", "body", "padding", "generated"}:
        raise ValueError("Unknown token role")
    if set(token_range) != {"start", "end", "char_start", "char_end", "prompt_length"} or any(
            type(v) is not int for v in token_range.values()):
        raise ValueError("Exact half-open token/character range required")
    start, end, cs, ce, prompt = (token_range[k] for k in
                                 ("start", "end", "char_start", "char_end", "prompt_length"))
    if not (0 <= start < end <= prompt <= len(ids) and cs == 0 < ce <= len(body)):
        raise ValueError("Body range outside prompt/source body")
    if end - start > identity["max_body_tokens"] or (identity["truncation"] == "reject" and ce != len(body)):
        raise ValueError("Body truncation differs from frozen identity")
    expected = np.zeros(len(ids), dtype=bool); expected[start:end] = True
    if not np.array_equal(roles == "body", expected) or not mask[start:end].all():
        raise ValueError("Body range contains wrapper/padding/answer or omits body tokens")
    if (mask[roles == "padding"].any() or (roles[:prompt] == "generated").any() or
            ((roles[prompt:] != "generated") & (roles[prompt:] != "padding")).any()):
        raise ValueError("Padding/generated answer roles violate prompt range")
    if (offsets[~expected] != -1).any():
        raise ValueError("Nonbody tokens cannot carry source body offsets")
    covered = cs
    previous_start = -1
    for left, right in offsets[start:end]:
        if not (cs <= left < right <= ce and left <= covered and left >= previous_start):
            raise ValueError("Missing/nonmonotonic/out-of-body character offsets")
        covered = max(covered, int(right)); previous_start = int(left)
    if covered != ce or not np.isfinite(states[start:end]).all():
        raise ValueError("Body range has gaps or nonfinite frozen states")
    vector = states[start:end].astype("float32").mean(axis=0, dtype="float32")
    if not np.isfinite(vector).all():
        raise ValueError("Nonfinite pooled body")
    token_identity = {"range": token_range, "input_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                      "offsets_sha256": hashlib.sha256(offsets.tobytes()).hexdigest(),
                      "roles": roles.tolist(), "attention_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()}
    return vector, token_identity


def predicted_fields(body, raw_output):
    """Strict predicted JSON only. No gold, confidence, or semantic quality inputs."""
    value = strict_json_output(raw_output)
    fields = np.zeros(len(DIRECTIONS), dtype="float32")
    mask = np.zeros(len(DIRECTIONS), dtype=bool)
    quality = 0.0
    if value is not None:
        fields[DIRECTIONS.index(value["direction"])] = 1.0; mask[:] = True
        quality = sum(canonical_newlines(span) in canonical_newlines(body)
                      for span in value["evidence"]) / len(value["evidence"])
    return fields, mask, value is not None, quality


def unavailable_cache(path):
    value = {"schema": SCHEMA, "status": "unavailable_no_frozen_model", "scope": "candidate_panel_not_certified",
             "model_sha256": None, "tokenizer_sha256": None, "template_sha256": None,
             "body_scope": None, "records": {}, "formal_training_allowed": False,
             "real_qwen_cache_available": False, "gpu_run": False,
             "reason": "No verified local frozen Qwen producer outputs; no real vectors generated"}
    atomic_json(path, value)
    return value


def write_cache(directory, identity, items, *, scope="supplied_frozen_states_not_certified"):
    """Write/roundtrip actual supplied CPU-pooled vectors and separate predicted fields.

    Each item has source body/date/event identity, producer arrays/range and raw predicted
    JSON. Source dates and body hashes bind exactly to the candidate event ledger.
    """
    from datetime import date
    validate_identity(identity)
    if scope not in {"synthetic_cpu_only", "supplied_frozen_states_not_certified"}:
        raise ValueError("Only explicit synthetic or externally supplied unverified scope allowed")
    if not items:
        raise ValueError("Empty frozen cache rejected; use unavailable_cache explicitly")
    prepared = []
    keys = set()
    for item in items:
        if scope == "synthetic_cpu_only" and len(prepared) >= 8:
            raise ValueError("Synthetic fixtures must be bounded to eight events")
        required = {"event_id", "stock_code", "publication_date", "available_date", "body", "body_sha256",
                    "arrays", "token_range", "raw_output"}
        if set(item) != required or not is_hash(item["event_id"]) or not item["stock_code"]:
            raise ValueError("Exact candidate source identity required, not labels/quality overrides")
        pub, available = date.fromisoformat(item["publication_date"]), date.fromisoformat(item["available_date"])
        if pub.isoformat() != item["publication_date"] or available.isoformat() != item["available_date"] or pub >= available:
            raise ValueError("Date-only body availability must follow publication")
        if text_hash(item["body"]) != item["body_sha256"]:
            raise ValueError("Source body SHA256 mismatch")
        vector, tokens = body_vector(item["body"], item["arrays"], item["token_range"], identity)
        if scope == "synthetic_cpu_only" and (len(vector) > 16 or len(item["arrays"]["input_ids"]) > 256):
            raise ValueError("Synthetic dimensions/token counts must be bounded")
        fields, mask, valid, evidence = predicted_fields(item["body"], item["raw_output"])
        key = digest_json({"identity": identity, "body_sha256": item["body_sha256"], "tokens": tokens,
                           "event_id": item["event_id"], "stock_code": item["stock_code"],
                           "publication_date": item["publication_date"], "available_date": item["available_date"]})
        if key in keys: raise ValueError("Duplicate cache identity")
        keys.add(key)
        record = {"event_id": item["event_id"], "stock_code": item["stock_code"], "body_sha256": item["body_sha256"],
                  "source_ordinal": pub.toordinal(), "available_ordinal": available.toordinal(),
                  "vector_sha256": hashlib.sha256(vector.tobytes()).hexdigest(),
                  "predicted_fields_sha256": hashlib.sha256(fields.tobytes()).hexdigest(),
                  "field_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
                  "body_available": True, "event_json_valid": valid,
                  "body_quality": 1.0, "evidence_quality": evidence, "token_identity": tokens,
                  "raw_output": item["raw_output"], "historical_version_certified": False}
        prepared.append((key, vector, fields, mask, record))
    if not prepared:
        raise ValueError("Empty frozen cache rejected; use unavailable_cache explicitly")
    if len({len(p[1]) for p in prepared}) != 1:
        raise ValueError("Frozen dimensions differ")
    root = new_private_directory(directory); root.chmod(0o700)
    atomic_json(root / "checkpoint.json", {"stage": "validated_cpu_producer_inputs", "events": len(prepared), "complete": False})
    arrays = {"event_cache_key": np.array([p[0] for p in prepared], dtype="U64"),
              "events": np.stack([p[1] for p in prepared]),
              "predicted_fields": np.stack([p[2] for p in prepared]),
              "field_mask": np.stack([p[3] for p in prepared]),
              "body_available": np.ones(len(prepared), dtype=bool),
              "event_json_valid": np.array([p[4]["event_json_valid"] for p in prepared], dtype=bool)}
    target = root / "frozen_event_vectors.npz"
    fd, temp = tempfile.mkstemp(prefix=".vectors.", dir=root)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays); stream.flush(); os.fsync(stream.fileno())
        with np.load(temp, allow_pickle=False) as check:
            if check.files != list(arrays) or any(not np.array_equal(check[k], v) for k, v in arrays.items()):
                raise ValueError("CPU NPZ roundtrip failed")
        os.replace(temp, target)
    finally:
        if os.path.exists(temp): os.unlink(temp)
    document = {"schema": SCHEMA, "status": "synthetic_fixture" if scope == "synthetic_cpu_only" else "supplied_frozen_states_not_certified",
                "scope": scope, **identity, "identity_sha256": digest_json(identity),
                "records": {p[0]: p[4] for p in prepared}, "predicted_field_order": PREDICTED_ORDER,
                "quality_sources": {"body_quality": "source_body_traceability", "evidence_quality": "literal_evidence_traceability"},
                "npz": {"path": target.name, "sha256": sha256(target), "allow_pickle": False},
                "formal_training_allowed": False, "real_qwen_cache_available": False, "gpu_run": False,
                "producer_inference_certified": False}
    atomic_json(root / "frozen_event_cache.json", document)
    load_cache(root / "frozen_event_cache.json", expected_sha256=sha256(root / "frozen_event_cache.json"))
    atomic_json(root / "checkpoint.json", {"stage": "completed_cpu_cache", "complete": True,
                                          "npz_sha256": sha256(target), "cache_sha256": sha256(root / "frozen_event_cache.json")})
    return document


def load_cache(path, *, expected_sha256):
    """Fail closed on modified manifest/NPZ/record hashes; never allow pickle."""
    from datetime import date
    path = Path(path)
    if not is_hash(expected_sha256) or sha256(path) != expected_sha256:
        raise ValueError("Frozen cache manifest SHA256 mismatch")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise ValueError("Wrong frozen cache schema")
    if doc.get("status") == "unavailable_no_frozen_model":
        if doc.get("records") != {} or any(doc.get(k) is not None for k in
                ("model_sha256", "tokenizer_sha256", "template_sha256", "body_scope")):
            raise ValueError("Unavailable cache must be explicit empty, without identity/vectors")
        return doc, None
    identity = {k: doc[k] for k in IDENTITY_FIELDS}
    validate_identity(identity)
    if (doc.get("identity_sha256") != digest_json(identity) or doc.get("predicted_field_order") != PREDICTED_ORDER or
            doc.get("quality_sources") != {"body_quality": "source_body_traceability", "evidence_quality": "literal_evidence_traceability"}):
        raise ValueError("Frozen identity/field order/quality source mismatch")
    artifact = (path.parent / doc["npz"]["path"]).resolve()
    if artifact.parent != path.parent.resolve() or doc["npz"].get("allow_pickle") is not False or sha256(artifact) != doc["npz"]["sha256"]:
        raise ValueError("Frozen NPZ path/hash mismatch")
    with np.load(artifact, allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    expected = ["event_cache_key", "events", "predicted_fields", "field_mask", "body_available", "event_json_valid"]
    if list(arrays) != expected:
        raise ValueError("Frozen NPZ exact field order mismatch")
    keys = arrays["event_cache_key"]
    n = len(keys)
    if keys.ndim != 1 or keys.dtype != np.dtype("U64") or n == 0 or len(set(keys)) != n or set(keys) != set(doc["records"]):
        raise ValueError("Empty/duplicate/unbound cache records")
    if (arrays["events"].ndim != 2 or len(arrays["events"]) != n or arrays["events"].shape[1] < 1 or
            arrays["events"].dtype != np.dtype("float32") or arrays["predicted_fields"].shape != (n, len(DIRECTIONS)) or
            arrays["predicted_fields"].dtype != np.dtype("float32") or arrays["field_mask"].shape != (n, len(DIRECTIONS))):
        raise ValueError("Frozen feature shape/dtype mismatch")
    for key in ("field_mask", "body_available", "event_json_valid"):
        shape = (n, len(DIRECTIONS)) if key == "field_mask" else (n,)
        if arrays[key].shape != shape or arrays[key].dtype != np.dtype("bool"):
            raise ValueError("Frozen mask shape/dtype mismatch")
    if not arrays["body_available"].all() or not np.isfinite(arrays["events"]).all() or not np.isfinite(arrays["predicted_fields"]).all():
        raise ValueError("Unavailable/nonfinite frozen body vectors")
    for i, key in enumerate(keys):
        record = doc["records"][str(key)]
        if (not is_hash(record["body_sha256"]) or not is_hash(record["event_id"]) or
                record["source_ordinal"] >= record["available_ordinal"] or not record["stock_code"]):
            raise ValueError("Missing source body/date identity")
        computed_key = digest_json({"identity": identity, "body_sha256": record["body_sha256"], "tokens": record["token_identity"],
                     "event_id": record["event_id"], "stock_code": record["stock_code"],
                     "publication_date": date.fromordinal(record["source_ordinal"]).isoformat(),
                     "available_date": date.fromordinal(record["available_ordinal"]).isoformat()})
        if computed_key != str(key): raise ValueError("Frozen cache key/identity mismatch")
        for name, hashkey in (("events", "vector_sha256"), ("predicted_fields", "predicted_fields_sha256"), ("field_mask", "field_mask_sha256")):
            if hashlib.sha256(arrays[name][i].tobytes()).hexdigest() != record[hashkey]:
                raise ValueError("Frozen vector/field/mask SHA256 mismatch")
        valid = strict_json_output(record["raw_output"]) is not None
        if valid != record["event_json_valid"] or valid != bool(arrays["event_json_valid"][i]) or not record["body_available"]:
            raise ValueError("Body/JSON availability mismatch")
        if not valid and (arrays["field_mask"][i].any() or arrays["predicted_fields"][i].any()):
            raise ValueError("Invalid predicted JSON cannot supply fields")
        if record["body_quality"] != 1.0 or not 0 <= record["evidence_quality"] <= 1:
            raise ValueError("Invalid source/literal traceability quality")
    return doc, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--producer-manifest", type=Path, required=True,
                   help="local JSON: identity, scope, artifacts, source_events and items with arrays_npz")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    doc = json.loads(a.producer_manifest.read_text(encoding="utf-8"))
    if set(doc) != {"identity", "scope", "items", "artifacts", "source_events"}:
        raise ValueError("Exact producer manifest with local artifacts and original candidate source required")
    def local(value): return (a.producer_manifest.parent / value).resolve()
    artifacts = doc["artifacts"]
    if set(artifacts) != {"model_files", "tokenizer_files", "template_file"}:
        raise ValueError("Complete named local model/tokenizer/template bundles required")
    models = {name: local(value) for name, value in artifacts["model_files"].items()}
    tokenizers = {name: local(value) for name, value in artifacts["tokenizer_files"].items()}
    template, source_events = local(artifacts["template_file"]), local(doc["source_events"])
    npz_paths = [local(item["arrays_npz"]) for item in doc["items"]]
    before = fingerprints([a.producer_manifest, Path(__file__), source_events, template, *models.values(), *tokenizers.values(), *npz_paths])
    identity = doc["identity"]
    actual_identity = artifact_identity(models, tokenizers, template, hidden_layer=identity["hidden_layer"],
                                       max_body_tokens=identity["max_body_tokens"], truncation=identity["truncation"])
    if identity != actual_identity: raise ValueError("Declared model/tokenizer/template differs from local artifact bytes")
    import gzip
    opener = gzip.open if str(source_events).endswith(".gz") else open
    wanted = {item["event_id"] for item in doc["items"]}
    originals = {}
    with opener(source_events, "rt", encoding="utf-8") as source:
        for line in source:
            original = json.loads(line)
            if original["event_id"] in wanted:
                if original["event_id"] in originals: raise ValueError("Duplicate original source event identity")
                originals[original["event_id"]] = original
    items = []
    for supplied, path in zip(doc["items"], npz_paths):
        item = dict(supplied); item.pop("arrays_npz")
        original = originals.get(item["event_id"])
        if not original or any(item[k] != original[k] for k in
                ("stock_code", "publication_date", "available_date", "body", "body_sha256")):
            raise ValueError("Producer body/source/date differs from original candidate ready inputs")
        with np.load(path, allow_pickle=False) as source:
            item["arrays"] = {key: source[key].copy() for key in source.files}
        items.append(item)
    result = write_cache(a.output_dir, identity, items, scope=doc["scope"])
    unchanged(before)
    load_cache(Path(a.output_dir) / "frozen_event_cache.json", expected_sha256=sha256(Path(a.output_dir) / "frozen_event_cache.json"))
    atomic_json(Path(a.output_dir) / "producer_input_hashes.json", before)
    print(json.dumps({"status": result["status"], "events": len(result["records"]), "gpu_run": False}))


if __name__ == "__main__": main()
