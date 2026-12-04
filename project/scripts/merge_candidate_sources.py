#!/usr/bin/env python3
"""Private CPU PRIMARY source export and lazy quote/identity evidence adapters.

Ordinary observations come ONLY from original DRET CSV, exhaustively checked
against audited SQLite.old. STAR observations come ONLY from corrected DRet.
Quotes never create a provider return observation. All security types remain
OBSERVED_UNVERIFIED. No training, network, calendar change or census assertion.
Restart uses the same input/code SHA256 identity, committed gzip members and an
atomic private checkpoint. Existing databases are opened mode=ro, never copied.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
import sqlite3
import sys
import zipfile
from collections import Counter
from contextlib import closing
from datetime import date
from pathlib import Path

from loss_targets import canonical_day, parse_return, source_key
from validation_io import csv_rows, environment, fingerprints, new_private_directory, sha256, unchanged
from normalize_daily_market import numeric

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from prepare_resset import iter_row_bodies, load_shared_strings, row_cells
from resset_xlsx_audit import workbook_sheet_path

VERSION = "primary-source-merge-v1"
CUTOFF = "2024-07-31"
STAR_START = "2019-07-22"
CSV_FIELDS = ["stock_code", "date", "return", "return_state", "return_valid_mask",
              "source_kind", "source_field", "source_sha256", "source_locator",
              "source_archive", "source_workbook", "source_row", "raw_company_code",
              "company_code", "company_code_field", "raw_security_code", "isin",
              "market_return_float", "market_return_total", "risk_free_rate",
              "industry_sector", "industry_group", "universe_status"]
OLD_FIELDS = ["stock_code", "date", "company_code", "raw_company_code", "return",
              "capital_return", "risk_free_rate", "market_return_float", "market_return_total",
              "industry_sector", "industry_group"]
QUOTE_MAP = {"stock_code": "StkCd", "date": "Date", "raw_company_code": "CompanyCode",
             "company_code": "ComCd", "raw_security_code": "R_SecuCode", "isin": "ISIN",
             "trading_stock_code": "StkCdoTrd", "close": "ClPr", "prev_close": "PrevClPr",
             "volume": "TrdVol", "amount": "TrdSum", "adj_close_1": "AdjClpr1",
             "adj_close_2": "AdjClpr2", "adjustment_factor": "Mcfacpr",
             "total_shares": "Fullshr", "float_shares": "Trdshr", "listed_float_shares": "Lsttrdshr",
             "turnover_total": "DFulTurnR", "turnover_float": "DTrdTurnR",
             "industry_sector": "CsrcIcCd1", "industry_group": "CsrcIcCd2",
             "listed_state": "Listedstate"}
DAILY_MAP = {k: v.lower() for k, v in QUOTE_MAP.items() if k not in
             {"trading_stock_code", "turnover_total", "turnover_float"}}
GAPS = ["independent_complete_historical_listing_delisting_A_share_identity_census",
        "official_Dret_Daret_units_dividends_adjustment_suspension_valuation_dictionary",
        "daily_tradability_and_terminal_cash_conversion_recovery_values",
        "point_in_time_identity_publication_availability_and_CompanyCode_ComCd_mapping",
        "ordinary_DRESSTK_2021_2024_ISIN_not_backfilled_from_future",
        "quote_only_candidates_not_provider_return_observations"]


def readonly(path):
    p = Path(path).resolve()
    for suffix in ("-wal", "-journal"):
        if p.with_name(p.name + suffix).exists():
            raise ValueError("Source database has a journal; require a closed audited snapshot")
    con = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA cache_size=-32768")
    return con


def atomic_json(path, value):
    path = Path(path)
    staged = path.with_name(path.name + ".pending")
    with staged.open("w", encoding="utf-8") as dst:
        json.dump(value, dst, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        dst.write("\n")
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(staged, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def defaults(root):
    root = Path(root).resolve()
    return {"ordinary_db": root / "dresstk-full-audit-resumed/source_comparison.sqlite",
            "ordinary_csv": root / "source-mapping-v3-20261124/daily_returns.csv.gz",
            "star_returns": root / "star-returns-redownload-20261204-v1/historical-return-audit.sqlite",
            "star_prices": root / "star-download-20261204-v1/STAR-audit.sqlite",
            "star_price_archive": root / "star-download-20261204-v1/raw/RESSET 科创板_科创板日行情.zip",
            "july_archive": root / "resset-supplement-download-20261203-v1/raw/RESSET 股票_日股票综合数据(2021-2025) (1).zip",
            "july_db": root / "resset-supplement-download-20261203-v1/supplement-audit.sqlite"}


def receipt_inputs(root, inputs):
    """Bind audited transformations to source hashes without copying raw data."""
    root = Path(root)
    files = []
    expected = {}
    def document(relative):
        p = root / relative
        files.append(p)
        return p, json.loads(p.read_text(encoding="utf-8"))
    _, original = document("source-mapping-v3-20261124/preparation_report.json")
    expected[str(inputs["ordinary_csv"])] = original["tables"]["daily_returns"]["output_sha256"]
    for name, digest in original["input_and_code_sha256"].items():
        # Preserve the original raw DRET receipt chain, not unrelated shareholders.
        if "日收益(" in name:
            files.append(Path(name)); expected[name] = digest
    _, resumed = document("dresstk-full-audit-resumed/resume-provenance.json")
    for name, digest in resumed["source_hashes"].items():
        files.append(Path(name)); expected[name] = digest
    _, final = document("dresstk-full-audit-resumed/final-gap-summary.json")
    for name, digest in final["evidence_sha256"].items():
        p = root / "dresstk-full-audit-resumed" / name
        files.append(p); expected[str(p)] = digest
    for relative, archive in [
        ("star-returns-redownload-20261204-v1/returns-full-profile.json", None),
        ("star-download-20261204-v1/prices-full-profile.json", inputs["star_price_archive"]),
        ("resset-supplement-download-20261203-v1/market-audit-report.json", inputs["july_archive"]),
        ("star-master-download-20261204-v1/stock-master-audit-report.json", None)]:
        p, doc = document(relative)
        if archive is None:
            archive = p.parent / "raw" / doc["file"]
        files.append(archive); expected[str(archive)] = doc["sha256"]
    for relative in ["star-returns-redownload-20261204-v1/historical-return-verification-summary.json",
                     "star-download-20261204-v1/STAR-verification-summary.json",
                     "resset-supplement-download-20261203-v1/verification-summary.json",
                     "star-master-download-20261204-v1/reverse-date-coverage-check.json"]:
        document(relative)
    return files, expected


def assert_table_keys(con, table, stock_column):
    # Also catches synthetic non-PK inputs; no INSERT OR IGNORE is used here.
    if con.execute(f"SELECT 1 FROM {table} GROUP BY {stock_column},date HAVING count(*)>1 LIMIT 1").fetchone():
        raise ValueError("Duplicate exact source keys")
    if con.execute(f"SELECT 1 FROM {table} WHERE {stock_column} IS NULL OR date IS NULL LIMIT 1").fetchone():
        raise ValueError("Null source key")


class OriginalValidator:
    """One security's old values plus compact seen-day bitmaps, not a DB copy."""
    def __init__(self, con):
        self.con = con
        self.stock = None
        self.values = {}
        self.seen = {}
        self.origin = date(1900, 1, 1).toordinal()

    def mark(self, stock, day):
        source_key(stock, day)
        offset = date.fromisoformat(day).toordinal() - self.origin
        if not 0 <= offset < 100000:
            raise ValueError("Source date outside supported validation range")
        bits = self.seen.setdefault(stock, bytearray(12500))
        byte, bit = divmod(offset, 8)
        if bits[byte] & (1 << bit):
            raise ValueError("Duplicate exact ordinary CSV key")
        bits[byte] |= 1 << bit

    def validate(self, row):
        stock, day = row["stock_code"], row["date"]
        if stock != self.stock:
            self.values = {r[1]: r for r in self.con.execute("SELECT * FROM old WHERE stock=?", (stock,))}
            self.stock = stock
        expected = self.values.get(day)
        if expected is None or tuple(row[k] for k in OLD_FIELDS) != expected:
            raise ValueError("Original ordinary CSV disagrees with audited old table")


def primary_row(row, source_kind, digest, locator):
    raw = row.get("return")
    observation = parse_return(raw)
    result = {k: row.get(k, "") for k in CSV_FIELDS}
    result.update(return_state=observation.state, return_valid_mask=int(observation.state == "valid"),
                  source_kind=source_kind, source_field="Dret" if source_kind == "ordinary_original_DRET" else "DRet",
                  source_sha256=digest, source_locator=locator, universe_status="OBSERVED_UNVERIFIED")
    result["return"] = observation.raw  # Preserve nonfinite spellings; validity mask stays false.
    return result


def primary_rows(inputs, hashes, checkpoint, cutoff=CUTOFF):
    """Original provider order, then sorted STAR. No quote-return fallback."""
    canonical_day(cutoff)
    if cutoff > CUTOFF:
        raise ValueError("Source cutoff cannot extend beyond 2024-07-31")
    with closing(readonly(inputs["ordinary_db"])) as ordinary, closing(readonly(inputs["star_returns"])) as star:
        assert_table_keys(ordinary, "old", "stock")
        assert_table_keys(star, "returns", "stock")
        ordinary.execute("ATTACH DATABASE ? AS corrected_star", (Path(inputs["star_returns"]).resolve().as_uri() + "?mode=ro",))
        overlap = ordinary.execute("SELECT o.ret,s.value FROM old o JOIN corrected_star.returns s "
                                   "ON s.stock=o.stock AND s.date=o.date WHERE s.date BETWEEN ? AND ? LIMIT 1",
                                   (STAR_START, cutoff)).fetchone()
        if overlap:
            raise ValueError("Overlapping PRIMARY exact keys rejected (including conflicting source values)")
        validator = OriginalValidator(ordinary)
        n = 0
        for n, row in enumerate(csv_rows(inputs["ordinary_csv"]), 1):
            if not set(OLD_FIELDS) <= row.keys() or None in row or any(row[k] is None for k in OLD_FIELDS):
                raise ValueError("Incomplete ordinary source CSV schema/row")
            validator.mark(row["stock_code"], row["date"])
            # Replayed keys rebuild duplicate evidence even when committed output is skipped.
            if n <= checkpoint.get("ordinary_ordinal", 0):
                continue
            validator.validate(row)
            if row["date"] <= cutoff:
                yield primary_row(row, "ordinary_original_DRET", hashes[str(inputs["ordinary_csv"])], f"csv_record:{n}"), {"ordinary_ordinal": n}
        if n != ordinary.execute("SELECT count(*) FROM old").fetchone()[0]:
            raise ValueError("Ordinary CSV/old table row population mismatch")
        after = checkpoint.get("star_key", ["", ""])
        query = "SELECT * FROM returns WHERE date BETWEEN ? AND ? AND (stock,date)>(?,?) ORDER BY stock,date"
        for stock, day, raw, company, comcd, secu, isin in star.execute(query, (STAR_START, cutoff, *after)):
            source_key(stock, day)
            row = {"stock_code": stock, "date": day, "return": raw, "raw_company_code": company,
                   "company_code": comcd, "company_code_field": "ComCd", "raw_security_code": secu, "isin": isin}
            yield primary_row(row, "STAR_corrected_DRet", hashes[str(inputs["star_returns"])],
                              "returns_exact_stock_date"), {"ordinary_ordinal": n, "star_key": [stock, day]}


def verified_prefix(path, segments):
    total = 0
    with path.open("rb") as src:
        for segment in segments:
            payload = src.read(segment["bytes"])
            if len(payload) != segment["bytes"] or hashlib.sha256(payload).hexdigest() != segment["sha256"]:
                raise ValueError("Committed gzip checkpoint prefix changed")
            total += len(payload)
    return total


def export_primary(inputs, hashes, output, checkpoint, chunk_rows=50000, cutoff=CUTOFF, stop_after_chunks=None):
    """One deterministic multi-member gzip, atomic fsync checkpoint per chunk."""
    if not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError("Positive checkpoint chunk size required")
    output = Path(output)
    partial, final = output / "primary_daily_returns.csv.gz.partial", output / "primary_daily_returns.csv.gz"
    cp_path = output / "checkpoint.json"
    segments = checkpoint.setdefault("segments", [])
    checkpoint.setdefault("rows", 0)
    checkpoint.setdefault("return_states", {})
    checkpoint.setdefault("source_counts", {})
    if final.exists():
        verified_prefix(final, segments)
        if final.stat().st_size != sum(s["bytes"] for s in segments):
            raise ValueError("Final source bytes disagree with checkpoint")
        digest = sha256(final)
        if checkpoint.get("primary_sha256", digest) != digest:
            raise ValueError("Immutable PRIMARY digest changed")
        checkpoint.update(phase="PRIMARY_exported", primary_sha256=digest)
        atomic_json(cp_path, checkpoint)
        return True
    if not partial.exists():
        if segments:
            raise ValueError("Checkpoint output is missing")
        with partial.open("xb"):
            pass
    size = verified_prefix(partial, segments)
    with partial.open("r+b") as dst:
        dst.truncate(size)  # Only incomplete bytes in this new output, never input files.
        dst.seek(size)
        iterator = iter(primary_rows(inputs, hashes, checkpoint, cutoff))
        chunks = 0
        while True:
            text = io.StringIO(newline="")
            writer = csv.DictWriter(text, fieldnames=CSV_FIELDS, lineterminator="\n")
            if checkpoint["rows"] == 0:
                writer.writeheader()
            counts, states = Counter(), Counter()
            progress = {}
            n = 0
            for _ in range(chunk_rows):
                item = next(iterator, None)
                if item is None:
                    break
                row, marker = item
                writer.writerow(row)
                progress.update(marker)
                n += 1
                counts[row["source_kind"]] += 1
                states[row["return_state"]] += 1
                checkpoint["date_min"] = min(row["date"], checkpoint.get("date_min", row["date"]))
                checkpoint["date_max"] = max(row["date"], checkpoint.get("date_max", row["date"]))
            if not n:
                break
            payload = gzip.compress(text.getvalue().encode("utf-8"), compresslevel=6, mtime=0)
            dst.write(payload); dst.flush(); os.fsync(dst.fileno())
            segments.append({"bytes": len(payload), "rows": n, "sha256": hashlib.sha256(payload).hexdigest()})
            checkpoint.update(progress)
            checkpoint["rows"] += n
            checkpoint["source_counts"] = dict(Counter(checkpoint["source_counts"]) + counts)
            checkpoint["return_states"] = dict(Counter(checkpoint["return_states"]) + states)
            checkpoint["phase"] = "exporting_PRIMARY"
            atomic_json(cp_path, checkpoint)
            chunks += 1
            if chunks % 10 == 0:
                print(json.dumps({"phase": "exporting_PRIMARY", "committed_rows": checkpoint["rows"]}), flush=True)
            if stop_after_chunks is not None and chunks >= stop_after_chunks:
                iterator.close()
                return False
    if not checkpoint["rows"]:
        raise ValueError("Empty merged PRIMARY source")
    # Completing the source iterator (not merely a full chunk) validates counts.
    os.replace(partial, final)
    final.chmod(0o400)
    checkpoint.update(phase="PRIMARY_exported", primary_sha256=sha256(final))
    atomic_json(cp_path, checkpoint)
    return True


def archive_rows(path, requested):
    """Reuse audited XLSX decoder; read inner workbooks in RAM, not input dirs."""
    with zipfile.ZipFile(path) as outer:
        names = outer.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive member")
        for name in names:
            if not name.lower().endswith(".xlsx"):
                continue
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as book:
                shared = load_shared_strings(book)
                with book.open(workbook_sheet_path(book)) as stream:
                    rows = iter_row_bodies(stream, b"")
                    headers = row_cells(next(rows), set(range(256)), shared)
                    mapping = {}
                    for field, suffix in requested.items():
                        matches = [i for i, h in headers.items() if h.casefold() == suffix.casefold() or
                                   h.casefold().endswith("_" + suffix.casefold())]
                        if len(matches) > 1:
                            raise ValueError("Ambiguous archive field")
                        if matches:
                            mapping[matches[0]] = field
                    if not {"stock_code", "date"} <= set(mapping.values()):
                        raise ValueError("Archive missing explicit source keys")
                    for ordinal, raw in enumerate(rows, 2):
                        values = row_cells(raw, set(mapping), shared)
                        if values:
                            yield {mapping[i]: v for i, v in values.items()}, f"{name}:row:{ordinal}"


def build_quote_extension(inputs, output, cutoff=CUTOFF):
    """Store ONLY missing quote adapters (July and STAR volume/amount), no returns."""
    path = Path(output) / "quote_extensions.sqlite"
    with closing(sqlite3.connect(path)) as con:
        con.execute("PRAGMA synchronous=FULL")
        con.execute("CREATE TABLE IF NOT EXISTS quotes(kind TEXT,stock TEXT,date TEXT,raw_json TEXT,locator TEXT,"
                    "PRIMARY KEY(kind,stock,date)) WITHOUT ROWID")
        con.execute("CREATE TABLE IF NOT EXISTS progress(kind TEXT PRIMARY KEY,ordinal INTEGER,done INTEGER,scanned INTEGER,kept INTEGER)")
        for kind, archive_key, db_key in [("ordinary_July_quote", "july_archive", "july_db"),
                                           ("STAR_quote", "star_price_archive", "star_prices")]:
            saved = con.execute("SELECT ordinal,done,scanned,kept FROM progress WHERE kind=?", (kind,)).fetchone() or (0, 0, 0, 0)
            if saved[1]:
                continue
            requested = dict(QUOTE_MAP)
            if kind == "ordinary_July_quote":
                requested.update(audit_return="Dret", audit_capital="Daret")
            scanned, kept = saved[2], saved[3]
            with closing(readonly(inputs[db_key])) as audit:
                for ordinal, (row, locator) in enumerate(archive_rows(inputs[archive_key], requested), 1):
                    if ordinal <= saved[0]:
                        continue
                    stock, day = source_key(row["stock_code"], row["date"])
                    scanned += 1
                    lower = "2024-07-01" if kind == "ordinary_July_quote" else STAR_START
                    if lower <= day <= cutoff:
                        if kind == "ordinary_July_quote":
                            expected = audit.execute("SELECT * FROM supplement_market WHERE stock=? AND date=?", (stock, day)).fetchone()
                            observed = (stock, day, row.get("audit_return", ""), row.get("audit_capital", ""), row.get("isin", ""))
                        else:
                            expected = audit.execute("SELECT * FROM prices WHERE stock=? AND date=?", (stock, day)).fetchone()
                            observed = tuple(row.get(k, "") for k in ["stock_code", "date", "close", "raw_company_code", "company_code", "raw_security_code", "isin"])
                        if observed != expected:
                            raise ValueError("Quote archive disagrees with audited quote database")
                        row.pop("audit_return", None); row.pop("audit_capital", None)
                        try:
                            con.execute("INSERT INTO quotes VALUES(?,?,?,?,?)", (kind, stock, day, json.dumps(row, ensure_ascii=False, sort_keys=True), locator))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError("Duplicate exact quote source keys") from exc
                        kept += 1
                    if ordinal % 5000 == 0:
                        con.execute("INSERT OR REPLACE INTO progress VALUES(?,?,?,?,?)", (kind, ordinal, 0, scanned, kept))
                        con.commit()
                con.execute("INSERT OR REPLACE INTO progress VALUES(?,?,?,?,?)", (kind, scanned, 1, scanned, kept))
                con.commit()
                print(json.dumps({"phase": "quote_adapter", "source_kind": kind, "scanned": scanned, "kept": kept}), flush=True)
        profiles = {kind: {"source_rows_scanned": scanned, "quote_rows_retained": kept}
                    for kind, scanned, kept in con.execute("SELECT kind,scanned,kept FROM progress")}
    return path, profiles


def first_evidence_ledger(inputs, quote_path, output, cutoff):
    """Source-specific earliest observation only. No lastDate/survival filter."""
    ledger = Path(output) / "observed_candidate_evidence.csv.gz"
    rows = []
    with closing(readonly(inputs["ordinary_db"])) as con:
        for table, stockcol, kind, evidence in [("old", "stock", "ordinary_original_DRET", "return_observation"),
                                               ("daily", "stkcd", "ordinary_base_quote", "quote_observation")]:
            rows.extend((s, d, kind, evidence) for s, d in con.execute(
                f"SELECT {stockcol},min(date) FROM {table} WHERE date<=? GROUP BY {stockcol}", (cutoff,)))
    with closing(readonly(inputs["star_returns"])) as con:
        rows.extend((s, d, "STAR_corrected_DRet", "return_observation") for s, d in con.execute(
            "SELECT stock,min(date) FROM returns WHERE date BETWEEN ? AND ? GROUP BY stock", (STAR_START, cutoff)))
    with closing(readonly(quote_path)) as con:
        rows.extend((s, d, k, "quote_observation") for k, s, d in con.execute("SELECT kind,stock,min(date) FROM quotes GROUP BY kind,stock"))
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["stock_code", "first_observed_date", "source_kind", "evidence", "universe_status", "certified"])
    for row in sorted(rows):
        writer.writerow([*row, "OBSERVED_UNVERIFIED", 0])
    with ledger.open("wb") as dst:
        dst.write(gzip.compress(text.getvalue().encode(), mtime=0))
    return ledger, {"source_specific_ledger_rows": len(rows), "distinct_observed_security_keys": len({r[0] for r in rows}),
                    "distinct_return_observed_security_keys": len({r[0] for r in rows if r[3] == "return_observation"}),
                    "quote_only_observed_security_keys": len({r[0] for r in rows} - {r[0] for r in rows if r[3] == "return_observation"})}


class QuoteIdentityAdapter:
    """Exact date-bound lazy evidence, raw fields plus nullable numeric masks.

    This supplies quotes/identities, NOT the build_loss_panel return observations.
    Market context, industry identity, daily tradability and availability remain
    uncertified. Identical namespaces are never inferred or zero-padded.
    """
    def __init__(self, manifest):
        self.document = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if self.document["version"] != VERSION:
            raise ValueError("Unsupported quote adapter manifest")
        for source in self.document["quote_sources"]:
            if sha256(source["path"]) != source["sha256"]:
                raise ValueError("Quote source SHA256 changed")

    def window(self, stocks, start, end, asof):
        for d in (start, end, asof):
            canonical_day(d)
        if not start <= end <= asof <= self.document["cutoff"]:
            raise ValueError("Quote window must be historical and inside frozen source cutoff")
        stocks = sorted(set(stocks))
        for stock in stocks:
            source_key(stock, start)
        previous = {}
        for source in self.document["quote_sources"]:
            with closing(readonly(source["path"])) as con:
                for stock in stocks:
                    if source["kind"] == "ordinary_base_quote":
                        cols = list(DAILY_MAP.values())
                        query = f"SELECT {','.join(cols)},source_ordinal FROM daily WHERE stkcd=? AND date BETWEEN ? AND ? ORDER BY date"
                        iterator = ((dict(zip(DAILY_MAP, row[:-1])), f"daily.source_ordinal:{row[-1]}", source["kind"])
                                    for row in con.execute(query, (stock, start, end)))
                    else:
                        iterator = ((json.loads(raw), locator, kind) for kind, raw, locator in con.execute(
                            "SELECT kind,raw_json,locator FROM quotes WHERE stock=? AND date BETWEEN ? AND ? ORDER BY date,kind", (stock, start, end)))
                    for row, locator, kind in iterator:
                        key = source_key(row["stock_code"], row["date"])
                        if key in previous:
                            shared = previous[key].keys() & row.keys()
                            if any(previous[key][k] != row[k] for k in shared):
                                raise ValueError("Conflicting overlapping exact quote keys; no silent field mixing")
                        previous[key] = row
                        values = {k: numeric(row.get(k, "")) for k in ("close", "volume", "amount", "total_shares", "float_shares")}
                        yield {"raw": row, "numeric": values,
                               "valid_mask": {k: v is not None for k, v in values.items()},
                               "source_kind": kind, "source_sha256": source["sha256"], "source_locator": locator,
                               "universe_status": "OBSERVED_UNVERIFIED", "identity_certified": False,
                               "availability_certified": False, "provider_return_observation": False}


def merge(inputs, output_dir, *, root=None, cutoff=CUTOFF, chunk_rows=50000):
    os.umask(0o077)
    output = Path(output_dir).expanduser().resolve()
    canonical_day(cutoff)
    if cutoff > CUTOFF:
        raise ValueError("No source after 2024-07-31 allowed")
    if output.exists():
        if not (output / "checkpoint.json").is_file():
            raise FileExistsError("Output exists without this merge's restart checkpoint")
    else:
        new_private_directory(output)
    output.chmod(0o700)
    # One autonomous owner. Lock survives interruptions as a harmless private file.
    with (output / "merge.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = {k: Path(v).resolve() for k, v in inputs.items()}
        sources = list(inputs.values()) + [Path(__file__).resolve(), Path(__file__).with_name("test_merge_candidate_sources.py"),
                   Path(__file__).with_name("validation_io.py"), Path(__file__).with_name("loss_targets.py"),
                   Path(__file__).with_name("normalize_daily_market.py"),
                   Path(__file__).resolve().parents[2] / "scripts/prepare_resset.py",
                   Path(__file__).resolve().parents[2] / "scripts/resset_xlsx_audit.py"]
        expected = {}
        if root is not None:
            receipts, expected = receipt_inputs(root, inputs)
            sources += receipts
        before = fingerprints(sorted(set(sources)))
        for path, digest in expected.items():
            if before[str(Path(path).resolve())] != digest:
                raise ValueError("Audited source receipt hash mismatch")
        identity_doc = {"version": VERSION, "cutoff": cutoff, "chunk_rows": chunk_rows, "input_and_code_sha256": before}
        identity = hashlib.sha256(json.dumps(identity_doc, sort_keys=True).encode()).hexdigest()
        cp_path = output / "checkpoint.json"
        if cp_path.exists():
            checkpoint = json.loads(cp_path.read_text())
            if checkpoint["identity"] != identity:
                raise ValueError("Restart input/code/settings SHA256 identity changed")
        else:
            checkpoint = {"identity": identity, "phase": "initialized", "identity_inputs": identity_doc}
            atomic_json(cp_path, checkpoint)
        report_path = output / "source_merge_report.json"
        if checkpoint.get("phase") == "complete":
            if sha256(report_path) != checkpoint["report_sha256"]:
                raise ValueError("Completed report digest changed")
            report = json.loads(report_path.read_text())
            for name, digest in report["output_sha256"].items():
                if sha256(output / name) != digest:
                    raise ValueError("Immutable completed merge output changed")
            return report
        export_primary(inputs, before, output, checkpoint, chunk_rows, cutoff)
        quote_path, quote_counts = build_quote_extension(inputs, output, cutoff)
        ledger, ledger_counts = first_evidence_ledger(inputs, quote_path, output, cutoff)
        unchanged(before)
        manifest = {"version": VERSION, "cutoff": cutoff, "primary_return_file": str(output / "primary_daily_returns.csv.gz"),
                    "primary_sha256": checkpoint["primary_sha256"], "universe_status": "OBSERVED_UNVERIFIED",
                    "quote_sources": [{"kind": "ordinary_base_quote", "path": str(inputs["ordinary_db"]), "sha256": before[str(inputs["ordinary_db"])]},
                                      {"kind": "quote_extensions", "path": str(quote_path), "sha256": sha256(quote_path)}],
                    "quote_archive_sha256": {k: before[str(inputs[k])] for k in ("july_archive", "star_price_archive")},
                    "identity_namespaces": {"raw_company_code": "CompanyCode", "company_code": "ComCd/Comcd", "raw_security_code": "R_SecuCode", "isin": "ISIN"},
                    "ordinary_original_provenance_csv": str(inputs["ordinary_csv"]),
                    "ordinary_original_provenance_sha256": before[str(inputs["ordinary_csv"])],
                    "candidate_evidence_ledger": str(ledger), "candidate_evidence_ledger_sha256": sha256(ledger),
                    "membership_rule": "source_specific_first_observation<=asof; carry forward; never lastDate or future completeness",
                    "quote_only_ledger_is_not_return_panel_membership": True, "identity_is_observation_date_bound_not_backfilled": True,
                    "master_evidence_scope": "STAR latest stockmaster 626/research 575 audited listing matches; reference only, not PIT or independent census",
                    "no_feature_windows_materialized": True, "official_identity_certified": False, "formal_training_allowed": False,
                    "adapter": "merge_candidate_sources.QuoteIdentityAdapter.window(stocks,start,end,asof)",
                    "required_missing_evidence": GAPS, "input_and_code_sha256": before}
        atomic_json(output / "quote_identity_manifest.json", manifest)
        products = [output / "primary_daily_returns.csv.gz", quote_path, ledger, output / "quote_identity_manifest.json"]
        output_hashes = {p.name: sha256(p) for p in products}
        report = {"version": VERSION, "status": "CPU_SOURCE_MERGE_COMPLETE_UNCERTIFIED", "cutoff": cutoff,
                  "primary_return_rows": checkpoint["rows"], "primary_source_counts": checkpoint["source_counts"],
                  "return_states": checkpoint["return_states"], "source_date_min": checkpoint["date_min"], "source_date_max": checkpoint["date_max"],
                  "quote_counts": quote_counts, "candidate_evidence_counts": ledger_counts,
                  "primary_source_order": "original_ordinary_provider_order_then_STAR_exact_stock_date_sorted",
                  "exact_keys_unique": True, "conflicting_primary_overlap_rejected": True,
                  "ordinary_original_old_all_fields_checked": True, "quote_return_fallback_allowed": False,
                  "quote_only_returns_synthesized": 0, "future_lastDate_used_for_membership": False,
                  "survival_or_complete_history_filter_used": False, "universe_status": "OBSERVED_UNVERIFIED",
                  "A_share_identity_certified": False, "full_listing_census_certified": False, "formal_training_allowed": False,
                  "raw_records_private": True, "input_sources_unchanged": True, "read_only_input_databases": True,
                  "input_and_code_sha256": before, "receipt_chain_sha256_checked": root is not None,
                  "output_sha256": output_hashes, "checkpoint_identity": identity, "required_missing_evidence": GAPS,
                  "environment": environment()}
        atomic_json(report_path, report)
        for path in [*products, report_path]:
            path.chmod(0o400)
        checkpoint.update(phase="complete", output_sha256=output_hashes, report_sha256=sha256(report_path))
        atomic_json(cp_path, checkpoint)
        print(json.dumps({k: report[k] for k in ("status", "primary_return_rows", "primary_source_counts", "return_states", "output_sha256")}), flush=True)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, default=Path("/home/admin/workspace/.thesis-validation"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=50000)
    args = parser.parse_args()
    merge(defaults(args.private_root), args.output_dir, root=args.private_root, chunk_rows=args.chunk_rows)


if __name__ == "__main__":
    main()
