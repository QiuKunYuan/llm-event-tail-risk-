"""Bounded synthetic CPU fixtures, explicitly NOT real Qwen embeddings."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

import numpy as np

from frozen_event_cache_io import (BODY_SCOPE, artifact_identity, atomic_json, body_vector, digest_json,
                                   load_cache, predicted_fields, text_hash, unavailable_cache, validate_identity, write_cache)
from validation_io import fingerprints, sha256


def fixture(identity=None):
    body = "下降。"
    arrays = {"input_ids": np.array([9, 8, 1, 2, 3, 7, 0], dtype="int64"),
              "attention_mask": np.array([1, 1, 1, 1, 1, 1, 0], dtype=bool),
              "token_roles": np.array(["system", "wrapper", "body", "body", "body", "generated", "padding"]),
              "body_offsets": np.array([[-1, -1], [-1, -1], [0, 1], [1, 2], [2, 3], [-1, -1], [-1, -1]], dtype="int64"),
              "hidden_states": np.array([[100, 100], [200, 200], [1, 3], [3, 5], [5, 7], [300, 300], [400, 400]], dtype="float32")}
    return {"event_id": text_hash("synthetic-source-row-2"), "stock_code": "000001", "publication_date": "2020-01-03",
            "available_date": "2020-01-06", "body": body, "body_sha256": text_hash(body), "arrays": arrays,
            "token_range": {"start": 2, "end": 5, "char_start": 0, "char_end": 3, "prompt_length": 5},
            "raw_output": json.dumps({"direction": "恶化", "causes": [], "evidence": [body]}, ensure_ascii=False)}


def identity():
    return {"model_sha256": text_hash("synthetic-model"), "tokenizer_sha256": text_hash("synthetic-tokenizer"),
            "template_sha256": text_hash("synthetic-template"), "body_scope": BODY_SCOPE, "pooling": "mean_float32",
            "hidden_layer": -1, "max_body_tokens": 10, "truncation": "reject",
            "token_range_convention": "zero_based_half_open_body_character_offsets"}


class FrozenCacheTests(unittest.TestCase):
    def test_only_body_pooled_excludes_wrapper_system_padding_answer(self):
        item = fixture()
        vector, tokens = body_vector(item["body"], item["arrays"], item["token_range"], identity())
        np.testing.assert_array_equal(vector, np.array([3, 5], dtype="float32"))
        for i in (0, 1, 5, 6): item["arrays"]["hidden_states"][i] = -100000
        changed, _ = body_vector(item["body"], item["arrays"], item["token_range"], identity())
        np.testing.assert_array_equal(changed, vector)
        self.assertEqual(tokens["range"]["start"], 2)

    def test_range_roles_offsets_padding_shape_nan_rejected(self):
        for alteration in ("wrapper", "generated", "padding", "gap", "outside", "nan", "omit", "object", "prompt"):
            item = fixture()
            if alteration in {"wrapper", "generated", "padding"}: item["arrays"]["token_roles"][3] = alteration
            elif alteration == "gap": item["arrays"]["body_offsets"][3] = [2, 3]
            elif alteration == "outside": item["arrays"]["body_offsets"][4] = [2, 4]
            elif alteration == "nan": item["arrays"]["hidden_states"][2, 0] = np.nan
            elif alteration == "omit": item["token_range"]["end"] = 4
            elif alteration == "object": item["arrays"]["token_roles"] = item["arrays"]["token_roles"].astype(object)
            elif alteration == "prompt": item["token_range"]["prompt_length"] = 6
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                body_vector(item["body"], item["arrays"], item["token_range"], identity())

    def test_explicit_prefix_identity_and_empty_source_rejected(self):
        item = fixture(); item["body"] += "额外正文"
        with self.assertRaises(ValueError): body_vector(item["body"], item["arrays"], item["token_range"], identity())
        body_vector(item["body"], item["arrays"], item["token_range"], identity() | {"truncation": "prefix"})
        with self.assertRaises(ValueError): body_vector("", item["arrays"], item["token_range"], identity())
        with self.assertRaises(ValueError): validate_identity(identity() | {"body_scope": "whole_chat"})
        with self.assertRaises(ValueError): validate_identity(identity() | {"model_sha256": "Qwen/model-name"})

    def test_json_failure_retains_body_fields_separate_and_literal_quality_only(self):
        fields, mask, valid, evidence = predicted_fields("下降。", "not json")
        self.assertFalse(valid); self.assertFalse(mask.any()); self.assertEqual(evidence, 0)
        item = fixture()
        fields, mask, valid, evidence = predicted_fields(item["body"], item["raw_output"])
        self.assertTrue(valid); self.assertTrue(mask.all()); self.assertEqual(fields.sum(), 1); self.assertEqual(evidence, 1)
        output = json.loads(item["raw_output"]); output["evidence"] = ["不是正文"]
        self.assertEqual(predicted_fields(item["body"], json.dumps(output))[3], 0)
        output["confidence"] = 0.99
        self.assertFalse(predicted_fields(item["body"], json.dumps(output))[2])

    def test_writer_npz_bindings_hash_identity_and_unchanged_local_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "synthetic-model.bin"; model.write_bytes(b"explicitly synthetic, no weights")
            tokenizer = root / "synthetic-tokenizer.json"; tokenizer.write_text("synthetic")
            template = root / "synthetic-template.txt"; template.write_text("synthetic body wrapper")
            before = fingerprints([model, tokenizer, template])
            ident = artifact_identity({"weights": model}, {"tokenizer": tokenizer}, template, max_body_tokens=10)
            one = fixture(); two = fixture(); two["event_id"] = text_hash("synthetic-row-3"); two["raw_output"] = "failure"
            result = write_cache(root / "bounded-cache", ident, [one, two], scope="synthetic_cpu_only")
            self.assertFalse(result["real_qwen_cache_available"]); self.assertFalse(result["gpu_run"])
            self.assertEqual(result["status"], "synthetic_fixture")
            self.assertEqual(before, fingerprints(before))
            with np.load(root / "bounded-cache" / "frozen_event_vectors.npz", allow_pickle=False) as cache:
                self.assertEqual(cache["events"].dtype, np.dtype("float32"))
                self.assertTrue(cache["body_available"].all()); self.assertEqual(cache["event_json_valid"].tolist(), [True, False])
                self.assertFalse(cache["field_mask"][1].any())
                for i, key in enumerate(cache["event_cache_key"]):
                    record = result["records"][str(key)]
                    for field, hashkey in (("events", "vector_sha256"), ("predicted_fields", "predicted_fields_sha256"), ("field_mask", "field_mask_sha256")):
                        self.assertEqual(hashlib.sha256(cache[field][i].tobytes()).hexdigest(), record[hashkey])
                keys = cache["event_cache_key"].copy()
            # Identity changes produce different keys, even for identical bodies/CPU vectors.
            result2 = write_cache(root / "changed", ident | {"template_sha256": text_hash("changed")}, [one], scope="synthetic_cpu_only")
            self.assertNotEqual(keys[0], next(iter(result2["records"])))
            template.write_text("changed local template")
            self.assertNotEqual(ident["template_sha256"], artifact_identity({"weights": model}, {"tokenizer": tokenizer}, template)["template_sha256"])
            self.assertTrue(json.loads((root / "bounded-cache" / "checkpoint.json").read_text())["complete"])
            self.assertFalse(any(p.name.startswith(".") for p in (root / "bounded-cache").iterdir()))

    def test_source_body_date_duplicate_and_quality_overrides_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for change in ("bodyhash", "date", "confidence", "gold", "quality"):
                item = fixture()
                if change == "bodyhash": item["body"] = "篡改"
                elif change == "date": item["available_date"] = item["publication_date"]
                else: item[change] = 1.0
                with self.subTest(change=change), self.assertRaises(ValueError):
                    write_cache(root / change, identity(), [item], scope="synthetic_cpu_only")
            with self.assertRaises(ValueError): write_cache(root / "duplicate", identity(), [fixture(), fixture()], scope="synthetic_cpu_only")
            with self.assertRaises(ValueError): write_cache(root / "empty", identity(), [], scope="synthetic_cpu_only")
            self.assertFalse((root / "empty").exists())
            value = unavailable_cache(root / "empty-explicit.json")
            self.assertEqual(value["records"], {}); self.assertIsNone(value["body_scope"])
            self.assertEqual(value["status"], "unavailable_no_frozen_model")
            self.assertFalse(list(root.glob("*.npz")))

    def test_reader_rejects_modified_manifest_npz_and_record_bindings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = write_cache(root / "cache", identity(), [fixture()], scope="synthetic_cpu_only")
            path = root / "cache" / "frozen_event_cache.json"
            expected = sha256(path)
            loaded, arrays = load_cache(path, expected_sha256=expected)
            self.assertEqual(loaded["records"], result["records"])
            np.testing.assert_array_equal(arrays["events"][0], [3, 5])
            changed = copy.deepcopy(result)
            next(iter(changed["records"].values()))["body_sha256"] = text_hash("different")
            atomic_json(path, changed)
            with self.assertRaises(ValueError): load_cache(path, expected_sha256=expected)
            with self.assertRaises(ValueError): load_cache(path, expected_sha256=sha256(path))
            atomic_json(path, result)
            arrays["events"][0, 0] = 999
            np.savez_compressed(root / "cache" / "frozen_event_vectors.npz", **arrays)
            with self.assertRaises(ValueError): load_cache(path, expected_sha256=sha256(path))
            empty = root / "unavailable.json"; unavailable_cache(empty)
            self.assertIsNone(load_cache(empty, expected_sha256=sha256(empty))[1])

    def test_actual_cpu_cli_hashes_local_artifacts_and_binds_original_ready_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model.synthetic"; model.write_text("synthetic, not real weights")
            tokenizer = root / "tokenizer.synthetic"; tokenizer.write_text("synthetic tokens")
            template = root / "template.synthetic"; template.write_text("synthetic wrapper")
            ident = artifact_identity({"model": model}, {"tokenizer": tokenizer}, template, max_body_tokens=10)
            item = fixture(); arrays = item.pop("arrays")
            np.savez_compressed(root / "producer.npz", **arrays)
            source = root / "original-ready.jsonl"
            source.write_text(json.dumps({k: item[k] for k in ("event_id", "stock_code", "publication_date", "available_date", "body", "body_sha256")}) + "\n")
            manifest = {"identity": ident, "scope": "synthetic_cpu_only", "source_events": source.name,
                        "artifacts": {"model_files": {"model": model.name}, "tokenizer_files": {"tokenizer": tokenizer.name}, "template_file": template.name},
                        "items": [item | {"arrays_npz": "producer.npz"}]}
            path = root / "producer.json"; atomic_json(path, manifest)
            before = fingerprints([model, tokenizer, template, source, path, root / "producer.npz"])
            command = [sys.executable, str(Path(__file__).with_name("frozen_event_cache_io.py")),
                       "--producer-manifest", str(path), "--output-dir", str(root / "cli-cache")]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(before, fingerprints(before))
            cache = root / "cli-cache" / "frozen_event_cache.json"
            load_cache(cache, expected_sha256=sha256(cache))
            template.write_text("modified template")
            bad = subprocess.run(command[:-1] + [str(root / "bad")], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0); self.assertFalse((root / "bad").exists())
            template.write_text("synthetic wrapper")
            source.write_text(json.dumps({k: item[k] for k in ("event_id", "stock_code", "publication_date", "available_date", "body", "body_sha256")} | {"body": "changed"}) + "\n")
            bad = subprocess.run(command[:-1] + [str(root / "wrong-source")], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0); self.assertFalse((root / "wrong-source").exists())

    def test_npz_object_arrays_cannot_load_without_pickle(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unsafe.npz"
            np.savez(path, hidden_states=np.array([{"fake": "vector"}], dtype=object))
            with np.load(path, allow_pickle=False) as source:
                with self.assertRaises(ValueError): _ = source["hidden_states"]


if __name__ == "__main__": unittest.main()
