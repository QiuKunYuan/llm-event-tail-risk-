"""CPU regression tests: candidate structure never becomes formal acceptance."""
import argparse
import ast
import csv
import gzip
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_holdings_candidate_graph as h


SESSIONS = ["2015-01-05", "2021-03-31", "2021-04-01", "2021-04-02", "2021-04-06", "2024-07-24", "2024-07-25"]
HASH = "a" * 64


def original_headers():
    spec = next(s for s in h.TABLES if s.key == "shareholders")
    aliases = {}
    for candidates in spec.source_aliases.values():
        for candidate in candidates:
            matches = [v for v in h.RAW_FIELDS if candidate == v or candidate.endswith("_" + v)]
            if matches:
                aliases.setdefault(max(matches, key=len), candidate)
    aliases["CompanyCode"] = "公司代码_CompanyCode"
    return {str(i): aliases.get(v, v) for i, v in enumerate(h.RAW_FIELDS)}


def columns():
    return h.source_columns(list(h.RAW_FIELDS) + ["source_workbook", "source_row"], original_headers())


def raw(rank=1, holder="holder1", report="2020-12-31", publication="2021-03-31", issuer="issuer1", company="raw-company1", share="0.05"):
    r = dict.fromkeys(h.RAW_FIELDS, "")
    r.update({"CompanyCode": company, "ComCd": issuer, "A_StkCd": "000001", "LComNm": "LATEST_NOT_HISTORICAL_NAME",
              "EndDt": report, "InfoPubDt": publication, "InfoSource": "original-source",
              "InfoTypeCd": "1.0", "OrgDisSHFlg": "1.0", "ShRank": str(rank) + ".0",
              "GDID": holder, "SHLst": "exact name " + holder, "SHAttrib": "2.0",
              "SHSer": str(rank), "ShrSer_Type": str(rank), "HoldSum": str(float(share) * 1000),
              "ComFullShr": "1000", "PctTotShr": share, "source_workbook": "original.xlsx", "source_row": str(rank + 1)})
    return r


def group_records(**kwargs):
    return [h.candidate_record(raw(rank=i, holder="holder" + str(i), **kwargs), i, columns(), SESSIONS, HASH)
            for i in range(1, 11)]


def disclosure(gid, report, available, complete=True, issuer="issuer1", publication=None):
    return {"group_id": gid, "report_date": report, "available_date": available,
            "publication_date": publication or available, "issuer_node": issuer,
            "complete_structure_only": complete, "holders": [gid + "-only-holder"]}


def edge(issuer, holder, share=0.1):
    return {"issuer_node": issuer, "holder_node": holder, "share": share, "accepted": False, "accepted_complete": False}


def write_source(directory, rows):
    source = directory / "source.csv.gz"
    with gzip.open(source, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(h.RAW_FIELDS) + ["source_workbook", "source_row"])
        writer.writeheader()
        writer.writerows(rows)
    audit = directory / "audit.json"
    audit.write_text(json.dumps({"raw_variables": list(h.RAW_FIELDS), "workbooks": [{"headers": original_headers()}],
                                 "processed_raw_csv": {"sha256": h.sha256(source)}}), encoding="utf-8")
    calendar = directory / "calendar.json"
    calendar.write_text(json.dumps({"sessions": SESSIONS, "scope": "synthetic market sessions"}), encoding="utf-8")
    return source, audit, calendar


class StructureTests(unittest.TestCase):
    def test_original_source_aliases_and_separate_namespaces(self):
        mapping = columns()
        self.assertEqual(mapping["raw_company_code"], "CompanyCode")
        self.assertEqual(mapping["company_code"], "ComCd")
        self.assertEqual(mapping["stock_code"], "A_StkCd")
        self.assertEqual(mapping["holder_series_by_type"], "ShrSer_Type")
        registry = original_headers()
        registry["0"] = "unrecognized_company_header"
        with self.assertRaises(ValueError):
            h.source_columns(list(h.RAW_FIELDS) + ["source_workbook", "source_row"], registry)

    def test_ten_ranks_never_certify_source_or_acceptance(self):
        records = group_records()
        result = h.classify_group(records)
        self.assertTrue(result["complete_structure_only"])
        self.assertFalse(result["accepted_complete"])
        self.assertFalse(result["source_certified"])
        self.assertEqual(records[0]["share"], .05)
        self.assertEqual(records[0]["raw"]["PctTotShr"], "0.05")
        self.assertEqual(records[0]["raw"]["LComNm"], "LATEST_NOT_HISTORICAL_NAME")

    def test_negative_nonfinite_percent_and_mixed_shares_block_without_rescale(self):
        for field, value in (("PctTotShr", "5"), ("PctTotShr", "-0.1"), ("PctTotShr", "NaN"),
                             ("PctTotShr", "inf"), ("HoldSum", "-1"), ("HoldSum", "NaN"),
                             ("ComFullShr", "-1000"), ("ComFullShr", "0")):
            r = raw()
            r[field] = value
            rec = h.candidate_record(r, 1, columns(), SESSIONS, HASH)
            self.assertTrue(rec["errors"], (field, value))
            self.assertEqual(rec["raw"][field], value)
        records = group_records()
        records[0]["total"] = 2000
        self.assertIn("mixed_total_share_denominators", h.classify_group(records)["block_reasons"])
        r = raw()
        r["HoldSum"] = "0.5"
        rec = h.candidate_record(r, 1, columns(), SESSIONS, HASH)
        self.assertIn("incompatible_total_share_basis_no_rescaling", rec["errors"])

    def test_ties_conflicts_and_exact_repeats_distinguished_never_truncated(self):
        records = group_records()
        tied = h.candidate_record(raw(rank=10, holder="different-holder"), 11, columns(), SESSIONS, HASH)
        result = h.classify_group(records + [tied])
        self.assertEqual(result["row_count"], 11)
        self.assertTrue(result["possible_equal_holding_ties"])
        self.assertTrue(result["same_rank_identity_field_conflicts"])
        self.assertFalse(result["same_rank_mixed_holdings"])
        self.assertFalse(result["complete_structure_only"])
        conflict = h.candidate_record(raw(rank=10, holder="different-holder", share="0.04"), 11, columns(), SESSIONS, HASH)
        result = h.classify_group(records + [conflict])
        self.assertFalse(result["possible_equal_holding_ties"])
        self.assertTrue(result["same_rank_mixed_holdings"])
        result = h.classify_group(records + [dict(records[-1], position=11)])
        self.assertTrue(result["same_rank_exact_raw_repeats"])
        self.assertFalse(result["complete_structure_only"])
        extra = h.candidate_record(raw(rank=11, holder="out-of-top-ten"), 11, columns(), SESSIONS, HASH)
        result = h.classify_group(records + [extra])
        self.assertEqual(result["row_count"], 11)
        self.assertFalse(result["complete_structure_only"])

    def test_missing_GDID_unknowns_preserved_no_name_merge(self):
        r = raw(holder="")
        r["SHLst"] = "same private unknown name"
        a = h.candidate_record(r, 1, columns(), SESSIONS, HASH)
        b = h.candidate_record(dict(r), 2, columns(), SESSIONS, HASH)
        self.assertNotEqual(a["holder_node"], b["holder_node"])
        self.assertTrue(a["holder_node"].startswith("private_unknown:"))
        self.assertEqual(a["raw"]["GDID"], "")
        a = h.candidate_record(raw(holder="123"), 1, columns(), SESSIONS, HASH)
        b = h.candidate_record(raw(holder="123.0"), 2, columns(), SESSIONS, HASH)
        self.assertNotEqual(a["holder_node"], b["holder_node"])

    def test_duplicate_holder_pair_not_silently_merged(self):
        records = group_records()
        records[1]["holder_node"] = records[0]["holder_node"]
        self.assertIn("duplicate_issuer_holder_pair", h.classify_group(records)["block_reasons"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            h.graph_stats([edge("a", "h"), edge("a", "h")])

    def test_future_report_and_missing_calendar_session_block(self):
        rec = h.candidate_record(raw(report="2021-04-02", publication="2021-03-31"), 1, columns(), SESSIONS, HASH)
        self.assertIn("report_after_publication", rec["errors"])
        self.assertEqual(rec["available_date"], "2021-04-01")
        rec = h.candidate_record(raw(publication="2024-07-25"), 1, columns(), SESSIONS, HASH)
        self.assertIn("next_public_market_session_unavailable", rec["errors"])


class SnapshotTests(unittest.TestCase):
    def test_full_replacement_not_edge_accumulation(self):
        old = disclosure("old", "2020-12-31", "2021-04-01")
        new = disclosure("new", "2021-03-31", "2021-04-02")
        selected, _, _ = h.select_latest([old, new], "2021-04-02")
        self.assertEqual(selected["issuer1"]["holders"], ["new-only-holder"])
        self.assertNotIn("old-only-holder", selected["issuer1"]["holders"])

    def test_stale_old_report_does_not_override_new_report(self):
        groups = [disclosure("recent", "2021-03-31", "2021-04-01"),
                  disclosure("stale", "2020-12-31", "2021-04-06")]
        selected, _, _ = h.select_latest(groups, "2021-04-06")
        self.assertEqual(selected["issuer1"]["group_id"], "recent")
        selected_reversed, _, _ = h.select_latest(list(reversed(groups)), "2021-04-06")
        self.assertEqual(selected, selected_reversed)

    def test_revisions_use_own_public_availability(self):
        groups = [disclosure("v1", "2021-03-31", "2021-04-01", publication="2021-03-31"),
                  disclosure("v2", "2021-03-31", "2021-04-06", publication="2021-04-02")]
        selected, _, _ = h.select_latest(groups, "2021-04-02")
        self.assertEqual(selected["issuer1"]["group_id"], "v1")
        selected, _, _ = h.select_latest(groups, "2021-04-06")
        self.assertEqual(selected["issuer1"]["group_id"], "v2")
        self.assertEqual(h.available_session("2021-04-02", SESSIONS), "2021-04-06")

    def test_ambiguous_or_incomplete_latest_blocks_no_stale_fallback(self):
        old = disclosure("old", "2020-12-31", "2021-04-01")
        bad = disclosure("latest-incomplete", "2021-03-31", "2021-04-02", complete=False)
        selected, blocked, observed = h.select_latest([old, bad], "2021-04-02")
        self.assertFalse(selected)
        self.assertEqual(observed, 1)
        self.assertEqual(blocked["latest_public_candidate_not_strict_structure"], 1)
        a = disclosure("a", "2021-03-31", "2021-04-02")
        b = disclosure("b", "2021-03-31", "2021-04-02")
        selected, blocked, _ = h.select_latest([a, b, old], "2021-04-02")
        self.assertFalse(selected)
        self.assertEqual(blocked["ambiguous_latest_public_candidates"], 1)


class GraphAndGateTests(unittest.TestCase):
    def test_actual_bipartite_components_degrees_and_unknowns(self):
        edges = [edge("a", "candidate_raw_GDID:shared"), edge("b", "candidate_raw_GDID:shared"),
                 edge("a", "private_unknown:1"), edge("c", "candidate_raw_GDID:single"),
                 edge("c", "candidate_raw_GDID:zero", 0.)]
        stats = h.graph_stats(edges)
        self.assertEqual(stats["positive_weight_edges"], 4)
        self.assertEqual(stats["components"], 2)
        self.assertEqual(stats["holder_degree_histogram"], {1: 2, 2: 1})
        self.assertEqual(stats["issuers_with_leave_target_out_peer_evidence"], 2)
        self.assertEqual(stats["private_unknown_nodes"], 1)
        self.assertEqual(stats["largest_component_issuers"], 2)
        self.assertFalse(stats["formal_graph_available"])

    def test_single_owner_no_cross_company_and_leave_target_out(self):
        edges = [edge("a", "shared", .5), edge("b", "shared", .2), edge("c", "single", .3)]
        peers = h.leave_target_self_out(edges, {"a": 100., "b": 2., "c": 999.})
        self.assertAlmostEqual(peers[0][0], 2.)
        self.assertAlmostEqual(peers[1][0], 100.)
        self.assertEqual(peers[2], (0., 0.))
        stats = h.graph_stats([edge("a", "single")])
        self.assertEqual(stats["issuers_with_leave_target_out_peer_evidence"], 0)

    def test_negative_mixed_weights_fail_even_if_net_positive(self):
        for invalid in (-.1, float("nan"), float("inf"), 5.):
            edges = [edge("a", "shared", .9), edge("b", "shared", invalid)]
            with self.assertRaises(ValueError):
                h.leave_target_self_out(edges, {"a": 1., "b": 2.})
            with self.assertRaises(ValueError):
                h.graph_stats(edges)

    def test_candidates_cannot_reach_formal_builder_gate(self):
        with self.assertRaises(PermissionError):
            h.formal_graph_gate({"complete_structure_only": True, "certificates": ["claimed"], "accepted_complete": False})
        with self.assertRaises(ValueError):
            h.graph_stats([dict(edge("a", "h"), accepted_complete=True)])

    def test_actual_existing_model_graph_gate_rejects_candidate_edges_CPU(self):
        try:
            import torch
            from research_model import DisclosureModel
        except ImportError:
            self.skipTest("Existing CPU torch dependency not on PYTHONPATH")
        torch.set_num_threads(1)
        model = DisclosureModel(features=3, market_features=2, sector_features=2, event_dim=8, structured_dim=2)
        b = {"edges": torch.tensor([[0], [0]], dtype=torch.long), "edge_share": torch.tensor([.1]),
             "edge_age": torch.tensor([0.]), "edge_accepted_complete": torch.tensor([False])}
        context, event = torch.zeros((1, 128)), torch.zeros((1, 128))
        with self.assertRaisesRegex(ValueError, "accepted complete"):
            model._graph(b, context, event)


class CheckpointAndCertificateTests(unittest.TestCase):
    def test_atomic_write_preserves_previous_output_on_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.json"
            h.write_json(path, {"previous": True})
            with self.assertRaises(RuntimeError):
                with h.atomic_file(path) as f:
                    f.write("incomplete")
                    raise RuntimeError("interrupted")
            self.assertEqual(json.loads(path.read_text()), {"previous": True})
            h.write_json(path, {"next": True})
            self.assertEqual(json.loads(path.read_text()), {"next": True})

    def test_parse_checkpoint_restart_no_duplicates_and_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [raw(rank=i, holder="h" + str(i)) for i in range(1, 11)]
            source, _, _ = write_source(root, rows)
            database = root / "ledger.sqlite3"
            db = sqlite3.connect(database)
            db.executescript(h.SCHEMA)
            real_write = h.write_json
            def interrupt(path, value):
                real_write(path, value)
                if value.get("source_row_position") == 4:
                    raise RuntimeError("after committed chunk")
            with patch.object(h, "write_json", side_effect=interrupt):
                with self.assertRaises(RuntimeError):
                    h.parse_source(db, source, columns(), SESSIONS, HASH, root, 10, 4)
            db.close()
            db = sqlite3.connect(database)
            self.assertEqual(h.meta(db, "parsed_position"), 4)
            h.parse_source(db, source, columns(), SESSIONS, HASH, root, 10, 4)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM candidate_rows").fetchone()[0], 10)
            self.assertEqual(h.meta(db, "parse_counts")["source_rows"], 10)
            self.assertEqual(db.execute("SELECT source_row_position,source_sha256 FROM candidate_rows ORDER BY source_row_position").fetchall(), [(i, HASH) for i in range(1, 11)])
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE candidate_rows SET accepted_complete=1")
            db.rollback()
            db.close()

    def test_private_full_run_replacement_restart_and_immutable_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [raw(rank=i, holder="old" + str(i)) for i in range(1, 11)]
            rows += [raw(rank=i, holder="new" + str(i), report="2021-03-31", publication="2021-04-01") for i in range(1, 11)]
            source, audit, calendar = write_source(root, rows)
            args = argparse.Namespace(input=source, source_audit=audit, calendar=calendar,
                                      output_dir=root / "private", expected_rows=20, chunk_size=4,
                                      asof=["2021-04-01", "2021-04-02"], certificates=None)
            before = h.sha256(source)
            report = h.run(args)
            self.assertEqual(report["parse_counts"]["source_rows"], 20)
            self.assertEqual(report["accepted_edges"], 0)
            self.assertEqual(h.sha256(source), before)
            with gzip.open(args.output_dir / "private_candidate_edges_2021-04-02.jsonl.gz", "rt", encoding="utf-8") as f:
                edges = [json.loads(line) for line in f]
            self.assertEqual(len(edges), 10)
            self.assertTrue(all(e["raw"]["GDID"].startswith("new") for e in edges))
            self.assertTrue(all(e["source_sha256"] == before and not e["accepted_complete"] for e in edges))
            self.assertEqual(set(edges[0]["raw"]), set(h.RAW_FIELDS) | {"source_workbook", "source_row"})
            snapshot_hash = h.sha256(args.output_dir / "private_candidate_edges_2021-04-02.jsonl.gz")
            restarted = h.run(args)
            self.assertEqual(restarted["parse_counts"], report["parse_counts"])
            self.assertEqual(snapshot_hash, h.sha256(args.output_dir / "private_candidate_edges_2021-04-02.jsonl.gz"))
            args.asof = ["2021-04-01"]
            with self.assertRaisesRegex(ValueError, "mixed-vintage"):
                h.run(args)

    def test_absent_independent_certificates_stay_blocked(self):
        db = sqlite3.connect(":memory:")
        db.executescript(h.SCHEMA)
        review = h.review_certificate(db, {"source_sha256": HASH, "schema_version": 1, "group_id": "claimed"}, HASH, Path("/tmp/source"), Path("/tmp/output"))
        self.assertFalse(review["documentary_complete"])
        self.assertFalse(review["accepted"])
        self.assertIn("unknown_candidate_group", review["block_reasons"])
        db.close()

    def test_documentary_complete_certificate_still_never_auto_approves(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [raw(rank=i, holder="h" + str(i)) for i in range(1, 11)]
            source, _, _ = write_source(root, rows)
            output = root / "private"
            output.mkdir()
            db = sqlite3.connect(":memory:")
            db.executescript(h.SCHEMA)
            sh = h.sha256(source)
            h.parse_source(db, source, columns(), SESSIONS, sh, output, 10, 20)
            h.build_disclosures(db, SESSIONS, output)
            gid = db.execute("SELECT group_id FROM disclosures").fetchone()[0]
            doc = root / "independent-evidence.txt"
            doc.write_text("synthetic independently supplied documentary test evidence", encoding="utf-8")
            reference = {"path": str(doc), "sha256": h.sha256(doc), "locator": "page 1", "reviewer": "independent-reviewer",
                         "reviewed_on": "2026-12-04", "independent": True}
            submission = {"schema_version": 1, "source_sha256": sh, "group_id": gid, "source_row_positions": list(range(1, 11)),
                          "issuer": {"CompanyCode": "raw-company1", "ComCd": "issuer1", "predicted_stock_code": "000001", "evidence": reference},
                          "group_version": {"version_id": "independent-version-1", "list_type": "top10_total", "complete": True,
                                            "report_date": "2020-12-31", "publication_date": "2021-03-31", "available_date": "2021-04-01", "evidence": reference},
                          "entities": [{"source_row_position": i, "GDID": "h" + str(i), "entity_id": "independent-entity-" + str(i),
                                        "entity_kind": "institution", "institution_eligible": True, "evidence": reference} for i in range(1, 11)]}
            review = h.review_certificate(db, submission, sh, source, output)
            self.assertTrue(review["documentary_complete"], review)
            self.assertFalse(review["accepted_complete"])
            self.assertFalse(review["formal_graph_available"])
            self.assertEqual(db.execute("SELECT SUM(accepted) FROM candidate_rows").fetchone()[0], 0)
            submission["group_version"]["evidence"] = None
            review = h.review_certificate(db, submission, sh, source, output)
            self.assertFalse(review["documentary_complete"])
            self.assertIn("missing_independent_group_version_public_availability_evidence", review["block_reasons"])
            self.assertFalse(h.check_document(dict(reference, path=str(source), sha256=sh), source, output))
            db.close()


if __name__ == "__main__":
    unittest.main()
