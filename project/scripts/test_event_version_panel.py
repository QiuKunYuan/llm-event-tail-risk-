"""CPU regression tests for original event provenance and no-lookahead joins."""
import copy
import csv
from datetime import date, timedelta
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from annotation_workbook_io import write_workbook
from build_event_version_panel import (AsOfEventPanel, BASE_FIELDS, build_panel, candidate,
                                       create_database, event_spec, export_native_panel, recover_workbook, resume_panel)
from prepare_resset import resolve_columns
from validation_io import fingerprints

SESSIONS = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09", "2020-01-10"]


def make(row=None, *, kind="earnings", source_row=2, raw=None):
    values = {"company_code": "111", "raw_company_code": "999", "stock_code": "000001",
              "publication_date": "2020-01-02", "report_date": "2019-12-31", "forecast_object": "net_profit",
              "forecast_text": "利润下降。", "source_observation_id": "obs-7", "source_nobs": "1"}
    if row: values.update(row)
    provenance = {"kind": kind, "source_archive": "original.zip", "source_workbook": "original.xlsx",
                  "source_sheet": "xl/worksheets/sheet1.xml", "source_row": source_row,
                  "raw_source": raw or values.copy(), "resolved_headers": {"company_code": "上市公司代码_ComCd",
                  "raw_company_code": "公司代码()_CompanyCode", "stock_code": "A股股票代码_A_StkCd"}}
    return candidate(values, provenance, SESSIONS)


class EventVersionTests(unittest.TestCase):
    def setUp(self):
        self.con = create_database(":memory:")
        self.query = AsOfEventPanel(self.con, SESSIONS)

    def tearDown(self): self.con.close()

    def add(self, row):
        self.con.execute("INSERT INTO events VALUES (" + ",".join("?" for _ in BASE_FIELDS) + ")", [row[f] for f in BASE_FIELDS])

    def test_date_only_weekend_close_cut_and_report_not_publication(self):
        for publication, expected in (("2020-01-02", "2020-01-03"), ("2020-01-03", "2020-01-06"),
                                      ("2020-01-04", "2020-01-06"), ("2020-01-10", "")):
            row = make({"publication_date": publication, "report_date": "2019-01-01"})
            self.assertEqual(row["available_date"], expected)
        for publication in ("", "2020-02-31", "2020-01-02T08:00:00", "20200102"):
            self.assertEqual(make({"publication_date": publication})["available_date"], "")
        self.assertEqual(make({"publication_date": "2011-01-01"})["date_status"], "before_observed_calendar_no_join")
        self.add(make())
        self.assertEqual(self.query.versions("000001", "2020-01-02"), [])
        self.assertEqual(len(self.query.versions("000001", "2020-01-03")), 1)
        with self.assertRaises(ValueError): self.query.versions("000001", "2020-01-04")

    def test_row_identity_original_observation_ids_duplicate_hashes_not_versions(self):
        one, two = make(), make(source_row=3)
        self.assertNotEqual(one["event_id"], two["event_id"])
        self.assertEqual(one["raw_content_sha256"], two["raw_content_sha256"])
        self.assertEqual(one["content_sha256"], two["content_sha256"])
        self.assertEqual(one["source_observation_id"], "obs-7")
        self.assertEqual(one["source_nobs"], "1")
        self.assertFalse(one["historical_version_certified"])
        self.assertFalse(one["revision_lineage_certified"])
        changed = make({"source_observation_id": "different", "source_nobs": "999"}, source_row=4)
        self.assertEqual(one["content_sha256"], changed["content_sha256"])
        self.assertNotEqual(one["raw_content_sha256"], changed["raw_content_sha256"])
        self.assertEqual(one["event_id"], make()["event_id"])
        self.add(one); self.add(two)
        self.assertEqual(len(self.query.versions("000001", "2020-01-03")), 2)

    def test_namespaces_explicit_stock_only_and_family_candidate(self):
        headers = {0: "公司代码()_CompanyCode", 1: "上市公司代码_ComCd", 2: "A股股票代码_A_StkCd"}
        resolved = resolve_columns(headers, event_spec("lawsuit"))
        self.assertEqual(resolved["company_code"], 1); self.assertEqual(resolved["raw_company_code"], 0)
        row = make({"stock_code": ""})
        self.assertEqual(row["stock_code"], ""); self.assertIn("unmapped", row["mapping_status"])
        company_only = make({"company_code": "", "raw_company_code": "111"})
        self.assertEqual(company_only["company_code"], "")
        self.assertNotEqual(company_only["candidate_family_id"], make()["candidate_family_id"])
        self.assertNotEqual(make({"forecast_object": "revenue"})["candidate_family_id"], make()["candidate_family_id"])
        self.assertEqual(make({"publication_date": "2020-01-06", "forecast_text": "更正"})["candidate_family_id"], make()["candidate_family_id"])
        self.add(row)
        self.assertEqual(self.query.versions("000001", "2020-01-03"), [])
        self.assertEqual(self.query.versions("", "2020-01-03"), [])

    def test_later_revision_never_backfills_or_erases_candidate_versions(self):
        old = make()
        revision = make({"publication_date": "2020-01-06", "forecast_text": "更正后改善。"}, source_row=3)
        self.add(old)
        before = self.query.versions("000001", "2020-01-03")
        self.add(revision)
        self.assertEqual(before, self.query.versions("000001", "2020-01-03"))
        self.assertEqual(len(self.query.versions("000001", "2020-01-07")), 2)
        latest = self.query.versions("000001", "2020-01-07", family_latest_candidates=True)
        self.assertEqual(latest[0]["body"], "更正后改善。")
        self.assertFalse(latest[0]["revision_lineage_certified"])
        self.assertFalse(latest[0]["event_json_valid"])
        self.assertTrue(latest[0]["body_available_candidate"])

    def test_lawsuit_updates_first_publication_and_duplicate_asof_windows(self):
        values = {"first_publication_date": "2019-12-01", "event_text": "起诉事项", "behavior_text": "审理", "latest_status": "未判决",
                  "event_subject": "company", "subject_name": "A", "object_name": "B"}
        old = make(values, kind="lawsuit")
        self.add(old); self.add(make(values, kind="lawsuit", source_row=3))
        update = make(values | {"publication_date": "2020-01-06", "latest_status": "二审裁决"}, kind="lawsuit", source_row=4)
        self.add(update)
        rows = self.query.versions("000001", "2020-01-03", "lawsuit")
        self.assertNotIn("二审裁决", " ".join(r["body"] for r in rows))
        self.assertEqual(old["first_publication_date"], "2019-12-01")
        self.assertEqual(update["available_date"], "2020-01-07")
        feature = self.query.lawsuit_features("000001", "2020-01-07")
        self.assertEqual(feature["lawsuit_count_5"], 2)
        self.assertEqual(feature["lawsuit_min_age_5"], 0); self.assertEqual(feature["lawsuit_max_age_5"], 2)
        self.assertEqual(self.query.lawsuit_features("000001", "2020-01-02")["lawsuit_count_60"], 0)
        self.assertEqual(self.query.lawsuit_features("000001", "2020-01-10")["lawsuit_count_5"], 1)
        self.assertEqual(len(self.query.versions("000001", "2020-01-07", "earnings")), 0)
        self.assertTrue(feature["lawsuit_native_available_candidate"])

    def test_empty_body_lawsuit_native_survives_and_no_future_dependency(self):
        row = make({"event_text": "", "behavior_text": "", "latest_status": ""}, kind="lawsuit")
        self.add(row)
        old = self.query.lawsuit_features("000001", "2020-01-03")
        self.assertFalse(row["body_available_candidate"])
        self.assertEqual(old["lawsuit_count_20"], 1)
        self.add(make({"publication_date": "2020-01-08", "latest_status": "future"}, kind="lawsuit", source_row=3))
        self.assertEqual(old, self.query.lawsuit_features("000001", "2020-01-03"))
        self.assertFalse(any(term in f for f in old for term in ("outcome", "confidence", "gold")))

    def test_twenty_sixty_session_window_edges_not_calendar_day_ages(self):
        sessions = []
        day = date(2020, 1, 2)
        while len(sessions) < 75:
            if day.weekday() < 5: sessions.append(day.isoformat())
            day += timedelta(days=1)
        self.add(make(kind="lawsuit"))
        query = AsOfEventPanel(self.con, sessions)
        self.assertEqual(query.lawsuit_features("000001", sessions[20])["lawsuit_count_20"], 1)
        self.assertEqual(query.lawsuit_features("000001", sessions[21])["lawsuit_count_20"], 0)
        self.assertEqual(query.lawsuit_features("000001", sessions[60])["lawsuit_count_60"], 1)
        row = query.lawsuit_features("000001", sessions[61])
        self.assertEqual(row["lawsuit_count_60"], 0)
        self.assertEqual(row["newest_lawsuit_age_sessions"], 60)
        self.assertEqual(row["lawsuit_min_age_60"], "")

    def test_bulk_date_cut_export_equals_individual_asof_queries(self):
        base = {"event_text": "", "behavior_text": "", "latest_status": ""}
        self.add(make(base, kind="lawsuit"))
        self.add(make(base, kind="lawsuit", source_row=3))
        self.add(make(base | {"publication_date": "2020-01-06", "latest_status": "更新"}, kind="lawsuit", source_row=4))
        self.add(make(base | {"stock_code": "000002", "publication_date": "2020-01-06"}, kind="lawsuit", source_row=5))
        self.add(make(base | {"stock_code": ""}, kind="lawsuit", source_row=6))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            totals = export_native_panel(self.con, SESSIONS, output, SESSIONS[0], SESSIONS[-1])
            with gzip.open(output / "lawsuit_native_asof_5_20_60.csv.gz", "rt") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(totals["rows"], 10)
            for row in rows:
                expected = self.query.lawsuit_features(row["stock_code"], row["date"])
                self.assertEqual(row, {k: str(v) for k, v in expected.items()})

    def test_interrupted_committed_ledger_resume_rejects_changed_inputs_and_preserves_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / "source"; events = source / "01-事件文本"; events.mkdir(parents=True)
            headers = ["观测序号_nobs", "观测ID()_ID", "上市公司代码_ComCd", "A股股票代码_A_StkCd", "信息发布日期_InfoPubDt",
                       "截止日期_EndDt", "预测对象()_FrcstObj", "业绩预测内容描述_FrcstCon", "事件内容_EventCon"]
            for name, prefix in (("业绩预告", "EARPREANNCMT"), ("诉讼仲裁_扩展", "SUITARBTR_EXT")):
                book = root / (prefix + ".xlsx")
                write_workbook(book, {"source": [headers, ["1", "original-id", "111", "000001", "2020-01-02", "2019-12-31", "profit", "下降", "诉讼"]]})
                with zipfile.ZipFile(events / ("RESSET 股票_" + name + ".zip"), "w") as archive:
                    archive.write(book, "RESSET_" + prefix + "_1.xlsx")
            calendar = root / "market_calendar.json"
            calendar.write_text(json.dumps({"sessions": SESSIONS, "audit": {"calendar_equal_in_observed_range": True}}))
            original_calendar = calendar.read_bytes(); output = root / "private"
            with patch("build_event_version_panel.export_native_panel", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt): build_panel(source, calendar, output, "2020-01-02", "2020-01-10")
            checkpoint = json.loads((output / "checkpoint.json").read_text())
            self.assertEqual(checkpoint["stage"], "candidate_ledgers_published")
            self.assertIn("input_and_code_sha256", checkpoint)
            calendar.write_bytes(original_calendar + b" ")
            with self.assertRaises(RuntimeError): resume_panel(output)
            calendar.write_bytes(original_calendar)
            ledger = output / "candidate_family_version_ledger.csv.gz"; original_ledger = ledger.read_bytes()
            ledger.write_bytes(original_ledger + b"changed")
            with self.assertRaises(ValueError): resume_panel(output)
            ledger.write_bytes(original_ledger)
            (output / ".lawsuit_native_asof_5_20_60.csv.gz.fixture").write_bytes(b"interrupted derived output, not raw source")
            report = resume_panel(output)
            self.assertTrue(report["source_files_unchanged"])
            self.assertEqual(report["native_lawsuit_panel"]["rows"], 6)
            self.assertFalse(report["historical_version_certified"])
            self.assertTrue(report["preserved_interrupted_derived_products_not_inputs"])
            self.assertTrue(json.loads((output / "checkpoint.json").read_text())["complete"])
            with self.assertRaises(ValueError): resume_panel(output)

    def test_full_synthetic_zip_build_source_unchanged_and_atomic_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / "source"; events = source / "01-事件文本"; events.mkdir(parents=True)
            headers = ["观测序号_nobs", "观测ID()_ID", "上市公司代码_ComCd", "A股股票代码_A_StkCd", "信息发布日期_InfoPubDt",
                       "截止日期_EndDt", "预测对象()_FrcstObj", "业绩预测内容描述_FrcstCon"]
            for kind, name, prefix in (("earnings", "业绩预告", "EARPREANNCMT"), ("lawsuit", "诉讼仲裁_扩展", "SUITARBTR_EXT")):
                book = root / (prefix + ".xlsx")
                head = headers if kind == "earnings" else headers + ["首次信息发布日期_IInfoPubDt", "事件内容_EventCon", "最新进展状态描述_NewestAdv"]
                row = ["1", "original-id", "111", "000001", "2020-01-02", "2019-12-31", "profit", "下降"]
                if kind == "lawsuit": row += ["2019-12-01", "诉讼", "审理"]
                write_workbook(book, {"source": [head, row, row]})
                with zipfile.ZipFile(events / ("RESSET 股票_" + name + ".zip"), "w") as archive:
                    archive.write(book, "RESSET_" + prefix + "_1.xlsx")
            calendar = root / "calendar.json"
            calendar.write_text(json.dumps({"sessions": SESSIONS, "audit": {"calendar_equal_in_observed_range": True}}))
            before = fingerprints([*events.glob("*.zip"), calendar])
            output = root / "private" / "events"
            report = build_panel(source, calendar, output, "2020-01-02", "2020-01-10")
            self.assertEqual(before, fingerprints(before))
            self.assertEqual(report["counts"]["earnings"], 2); self.assertEqual(report["counts"]["lawsuit"], 2)
            self.assertTrue(report["source_files_unchanged"])
            with gzip.open(output / "event_candidates.csv.gz", "rt") as stream:
                recovered = list(csv.DictReader(stream))
            self.assertEqual(len(recovered), 4)
            self.assertEqual(recovered[0]["source_observation_id"], "original-id")
            self.assertEqual([r["source_row"] for r in recovered[:2]], ["2", "3"])
            checkpoint = json.loads((output / "checkpoint.json").read_text())
            self.assertTrue(checkpoint["complete"])
            for name, expected in checkpoint["artifacts_sha256"].items():
                self.assertEqual(fingerprints([output / name])[str((output / name).resolve())], expected)
            self.assertEqual(json.loads((output / "frozen_event_cache.json").read_text())["records"], {})
            self.assertFalse(any(p.name.startswith(".") for p in output.iterdir()))
            with self.assertRaises(FileExistsError): build_panel(source, calendar, output, "2020-01-02", "2020-01-10")
            with self.assertRaises(ValueError): build_panel(source, calendar, source / "new", "2020-01-02", "2020-01-10")


if __name__ == "__main__": unittest.main()
