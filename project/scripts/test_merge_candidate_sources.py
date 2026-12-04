"""Synthetic CPU source merge acceptance tests; no licensed rows are published."""
from __future__ import annotations

import csv
import gzip
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from xml.sax.saxutils import escape

from build_loss_panel import candidate_rows
from loss_targets import parse_return
from merge_candidate_sources import (CSV_FIELDS, CUTOFF, DAILY_MAP, OLD_FIELDS, QUOTE_MAP,
                                     OriginalValidator, QuoteIdentityAdapter, archive_rows,
                                     assert_table_keys, atomic_json, build_quote_extension,
                                     export_primary, first_evidence_ledger, merge,
                                     primary_rows, readonly)
from validation_io import csv_rows, fingerprints, sha256


def archive(path, rows, kind="quote"):
    fields = dict(QUOTE_MAP)
    if kind == "july":
        fields.update(audit_return="Dret", audit_capital="Daret")
    def letters(n):
        result = ""
        while n:
            n, mod = divmod(n - 1, 26)
            result = chr(65 + mod) + result
        return result
    xmlrows = []
    data = [{k: f"header_{v}" for k, v in fields.items()}, *rows]
    for index, row in enumerate(data, 1):
        cells = "".join(f'<c r="{letters(i)}{index}" t="inlineStr"><is><t>{escape(str(row.get(k, "")))}</t></is></c>'
                        for i, k in enumerate(fields, 1))
        xmlrows.append(f'<row r="{index}">{cells}</row>')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as book:
        book.writestr("xl/workbook.xml", '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="data" sheetId="1" r:id="rId1"/></sheets></workbook>')
        book.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        book.writestr("xl/worksheets/sheet1.xml", '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>' + "".join(xmlrows) + "</sheetData></worksheet>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as outer:
        outer.writestr("source.xlsx", buffer.getvalue())


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.inputs = {k: self.base / name for k, name in {
            "ordinary_db": "ordinary.sqlite", "ordinary_csv": "original.csv.gz",
            "star_returns": "corrected.sqlite", "star_prices": "prices.sqlite",
            "star_price_archive": "star.zip", "july_archive": "july.zip", "july_db": "july.sqlite"}.items()}
        self.ordinary = []
        for day, raw in [("2024-07-01", "0.01"), ("2024-07-02", ""), ("2024-07-03", "NaN"),
                         ("2024-07-04", "-1.01"), ("2024-07-05", "-1"), ("2024-07-31", "-.05")]:
            self.ordinary.append(dict(zip(OLD_FIELDS, ["000001", day, "00012", "00000099", raw, "0", "0.001", "0.002", "0.003", "C", "C1"])))
        for i, row in enumerate(self.ordinary, 2):
            row.update(source_archive="original.zip", source_workbook="original.xlsx", source_row=str(i), company_code_field="上市公司代码_Comcd")
        self.write_ordinary()
        with closing(sqlite3.connect(self.inputs["ordinary_db"])) as con:
            cols = ["stock", "date", "company", "raw_company", "ret", "capital", "rf", "mfloat", "mtotal", "sector", "igroup"]
            con.execute("CREATE TABLE old(" + ",".join(k + " TEXT" for k in cols) + ",PRIMARY KEY(stock,date)) WITHOUT ROWID")
            con.executemany("INSERT INTO old VALUES(" + ",".join("?" for _ in cols) + ")", [tuple(r[k] for k in OLD_FIELDS) for r in self.ordinary])
            con.execute("CREATE TABLE daily(" + ",".join(k + " TEXT" for k in DAILY_MAP.values()) + ",source_ordinal INTEGER,PRIMARY KEY(stkcd,date)) WITHOUT ROWID")
            daily = {"stock_code": "900001", "date": "2024-06-28", "close": "NaN", "volume": "0", "raw_company_code": "000099", "company_code": "000012"}
            con.execute("INSERT INTO daily VALUES(" + ",".join("?" for _ in range(len(DAILY_MAP) + 1)) + ")", [daily.get(k, "") for k in DAILY_MAP] + [1])
            con.commit()
        self.star_rows = [("688001", "2019-07-22", "0.1", "00000199", "000199", "000999", "CNtest"),
                          ("688001", "2024-07-31", "", "00000199", "000199", "000999", "CNtest"),
                          ("688001", "2024-08-01", "0.9", "00000199", "000199", "000999", "CNtest")]
        schema = "(stock TEXT,date TEXT,value TEXT,CompanyCode TEXT,ComCd TEXT,R_SecuCode TEXT,ISIN TEXT,PRIMARY KEY(stock,date)) WITHOUT ROWID"
        with closing(sqlite3.connect(self.inputs["star_returns"])) as con:
            con.execute("CREATE TABLE returns" + schema)
            con.executemany("INSERT INTO returns VALUES(?,?,?,?,?,?,?)", self.star_rows)
            con.commit()
        star_quotes = []
        with closing(sqlite3.connect(self.inputs["star_prices"])) as con:
            con.execute("CREATE TABLE prices" + schema)
            for stock, day, _, company, comcd, secu, isin in self.star_rows:
                row = dict(zip(["stock_code", "date", "close", "raw_company_code", "company_code", "raw_security_code", "isin"], [stock, day, "10", company, comcd, secu, isin]))
                row.update(volume="100", amount="1000")
                star_quotes.append(row)
                con.execute("INSERT INTO prices VALUES(?,?,?,?,?,?,?)", (stock, day, "10", company, comcd, secu, isin))
            con.commit()
        archive(self.inputs["star_price_archive"], star_quotes)
        july_rows = [{"stock_code": "000001", "date": "2024-07-01", "close": "11", "volume": "NaN", "amount": "", "audit_return": "0.77", "audit_capital": "0.77", "isin": "CNold"},
                     {"stock_code": "900002", "date": "2024-07-31", "close": "12", "volume": "200", "audit_return": "", "audit_capital": "", "isin": ""},
                     {"stock_code": "900003", "date": "2024-08-01", "close": "13", "volume": "200", "audit_return": "0", "audit_capital": "0", "isin": ""}]
        with closing(sqlite3.connect(self.inputs["july_db"])) as con:
            con.execute("CREATE TABLE supplement_market(stock TEXT,date TEXT,ret TEXT,capital TEXT,isin TEXT,PRIMARY KEY(stock,date)) WITHOUT ROWID")
            con.executemany("INSERT INTO supplement_market VALUES(?,?,?,?,?)", [(r["stock_code"], r["date"], r["audit_return"], r["audit_capital"], r["isin"]) for r in july_rows])
            con.commit()
        archive(self.inputs["july_archive"], july_rows, "july")
        self.hashes = fingerprints(self.inputs.values())

    def tearDown(self):
        self.temp.cleanup()

    def write_ordinary(self, rows=None):
        with gzip.open(self.inputs["ordinary_csv"], "wt", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=[*OLD_FIELDS, "source_archive", "source_workbook", "source_row", "company_code_field"], lineterminator="\n")
            writer.writeheader(); writer.writerows(self.ordinary if rows is None else rows)

    def test_primary_precedence_nulls_namespaces_and_boundaries(self):
        before = fingerprints(self.inputs.values())
        rows = [r for r, _ in primary_rows(self.inputs, self.hashes, {})]
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0]["return"], "0.01")  # July quote has 0.77, never used.
        self.assertEqual(rows[0]["raw_company_code"], "00000099")
        self.assertEqual(rows[0]["company_code"], "00012")
        self.assertEqual(rows[0]["market_return_float"], "0.002")
        self.assertEqual(rows[2]["return"], "NaN")
        self.assertEqual(rows[2]["return_valid_mask"], 0)
        self.assertEqual(rows[3]["return_state"], "below_minus_one")
        self.assertEqual(rows[4]["return_valid_mask"], 1)
        self.assertEqual(rows[-1]["return"], "")
        self.assertEqual(rows[-1]["market_return_float"], "")
        self.assertTrue(all(r["date"] <= CUTOFF and r["universe_status"] == "OBSERVED_UNVERIFIED" for r in rows))
        self.assertEqual(before, fingerprints(self.inputs.values()))

    def test_no_new_return_fallback_even_when_old_missing(self):
        with closing(sqlite3.connect(self.inputs["ordinary_db"])) as con:
            validator = OriginalValidator(con)
            self.ordinary[1]["return"] = "0.9"
            with self.assertRaisesRegex(ValueError, "disagrees"):
                validator.validate(self.ordinary[1])

    def test_duplicate_ordinary_csv_keys_rejected(self):
        self.write_ordinary([*self.ordinary, self.ordinary[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate exact ordinary"):
            list(primary_rows(self.inputs, self.hashes, {}))

    def test_conflicting_primary_overlap_rejected_before_export(self):
        with closing(sqlite3.connect(self.inputs["star_returns"])) as con:
            con.execute("INSERT INTO returns VALUES('000001','2024-07-01','0.9','','','','')"); con.commit()
        with self.assertRaisesRegex(ValueError, "Overlapping PRIMARY"):
            list(primary_rows(self.inputs, self.hashes, {}))

    def test_identical_cross_source_overlap_also_not_silently_deduplicated(self):
        with closing(sqlite3.connect(self.inputs["star_returns"])) as con:
            con.execute("INSERT INTO returns VALUES('000001','2024-07-01','0.01','','','','')"); con.commit()
        with self.assertRaises(ValueError):
            list(primary_rows(self.inputs, self.hashes, {}))

    def test_duplicate_database_keys_rejected(self):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE returns(stock,date)")
        con.executemany("INSERT INTO returns VALUES(?,?)", [("000001", "2024-07-01")] * 2)
        with self.assertRaises(ValueError):
            assert_table_keys(con, "returns", "stock")
        con.close()

    def test_invalid_identifiers_not_normalized(self):
        self.ordinary[0]["stock_code"] = "1"
        self.write_ordinary()
        with self.assertRaises(ValueError):
            list(primary_rows(self.inputs, self.hashes, {}))

    def test_cutoff_cannot_be_extended(self):
        with self.assertRaises(ValueError):
            list(primary_rows(self.inputs, self.hashes, {}, "2024-08-01"))

    def test_quote_archive_decoder_and_extension_no_return_fields(self):
        decoded = list(archive_rows(self.inputs["star_price_archive"], QUOTE_MAP))
        self.assertEqual(decoded[0][0]["raw_company_code"], "00000199")
        output = self.base / "quotes"; output.mkdir()
        path, counts = build_quote_extension(self.inputs, output)
        self.assertEqual(counts["STAR_quote"]["quote_rows_retained"], 2)
        self.assertEqual(counts["ordinary_July_quote"]["quote_rows_retained"], 2)
        with closing(readonly(path)) as con:
            for raw, day in con.execute("SELECT raw_json,date FROM quotes"):
                self.assertNotIn("audit_return", json.loads(raw))
                self.assertNotIn("return", json.loads(raw))
                self.assertLessEqual(day, CUTOFF)
        digest = sha256(path)
        build_quote_extension(self.inputs, output)
        self.assertEqual(digest, sha256(path))

    def test_atomic_restart_is_byte_identical_and_checks_prefix(self):
        one = self.base / "one"; one.mkdir()
        cp = {"identity": "synthetic"}
        atomic_json(one / "checkpoint.json", cp)
        self.assertFalse(export_primary(self.inputs, self.hashes, one, cp, 2, stop_after_chunks=2))
        partial = one / "primary_daily_returns.csv.gz.partial"
        with partial.open("ab") as dst:
            dst.write(b"interrupted_uncommitted_bytes")
        cp = json.loads((one / "checkpoint.json").read_text())
        self.assertTrue(export_primary(self.inputs, self.hashes, one, cp, 2))
        two = self.base / "two"; two.mkdir()
        cp2 = {"identity": "synthetic"}
        self.assertTrue(export_primary(self.inputs, self.hashes, two, cp2, 2))
        self.assertEqual(sha256(one / "primary_daily_returns.csv.gz"), sha256(two / "primary_daily_returns.csv.gz"))
        self.assertEqual(len(list(csv_rows(one / "primary_daily_returns.csv.gz"))), 8)
        self.assertEqual(cp["rows"], 8)

    def test_checkpoint_corruption_is_fatal(self):
        out = self.base / "corrupt"; out.mkdir()
        cp = {"identity": "synthetic"}
        export_primary(self.inputs, self.hashes, out, cp, 2, stop_after_chunks=1)
        p = out / "primary_daily_returns.csv.gz.partial"
        with p.open("r+b") as dst:
            dst.write(b"bad")
        with self.assertRaisesRegex(ValueError, "prefix changed"):
            export_primary(self.inputs, self.hashes, out, cp, 2)

    def test_full_merge_manifest_identity_adapter_and_survival_independence(self):
        out = self.base / "merged"
        before = fingerprints(self.inputs.values())
        report = merge(self.inputs, out, chunk_rows=2)
        self.assertEqual(report["primary_return_rows"], 8)
        self.assertFalse(report["formal_training_allowed"])
        self.assertEqual(report["quote_only_returns_synthesized"], 0)
        adapter = QuoteIdentityAdapter(out / "quote_identity_manifest.json")
        rows = list(adapter.window(["000001"], "2024-07-01", "2024-07-01", "2024-07-01"))
        self.assertIsNone(rows[0]["numeric"]["volume"])
        self.assertFalse(rows[0]["valid_mask"]["volume"])
        self.assertFalse(rows[0]["provider_return_observation"])
        with self.assertRaises(ValueError):
            list(adapter.window(["000001"], "2024-07-01", "2024-07-31", "2024-07-01"))
        ledger = list(csv_rows(out / "observed_candidate_evidence.csv.gz"))
        self.assertIn("900002", [r["stock_code"] for r in ledger])
        self.assertNotIn("900002", [r["stock_code"] for r in csv_rows(out / "primary_daily_returns.csv.gz")])
        observations = {"2024-07-01": parse_return("0.01")}
        candidates = list(candidate_rows(["2024-07-01", "2024-07-02", "2024-07-03"], "000001", observations,
                                         "synthetic", "2024-07-01", "2024-07-03", 2))
        self.assertEqual(len(candidates), 3)
        self.assertEqual(candidates[-1]["current_observation_present"], 0)
        self.assertEqual(before, fingerprints(self.inputs.values()))
        self.assertEqual(report, merge(self.inputs, out, chunk_rows=2))

    def test_restart_rejects_modified_sources_and_completed_outputs(self):
        out = self.base / "merged"
        merge(self.inputs, out, chunk_rows=2)
        self.ordinary[0]["source_row"] = "999"
        self.write_ordinary()
        with self.assertRaisesRegex(ValueError, "identity changed"):
            merge(self.inputs, out, chunk_rows=2)

    def test_readonly_database_rejects_writes(self):
        with closing(readonly(self.inputs["ordinary_db"])) as con:
            with self.assertRaises(sqlite3.OperationalError):
                con.execute("UPDATE old SET ret='0'")


if __name__ == "__main__":
    unittest.main()
