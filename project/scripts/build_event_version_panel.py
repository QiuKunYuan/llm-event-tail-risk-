#!/usr/bin/env python3
"""Recover original RESSET event candidates, never certify historical versions.

CPU/stdlb XLSX recovery reuses the existing parser. All raw candidates/duplicates are
retained privately. Dates are InfoPubDt -> next observed MARKET session, never EndDt
or IInfoPubDt; missing stock codes stay unmapped. CompanyCode is not ComCd. Candidate
families/order are diagnostic, not proven revision lineage, and never risk features.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import date
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from prepare_resset import (TABLES, ROW_RE, iter_row_bodies, load_shared_strings,
                            resolve_columns, row_cells, TableSpec)
from resset_xlsx_audit import count_rows_fast, workbook_sheet_path
from point_in_time import available_session
from build_fold_index import certified_calendar
from validation_io import fingerprints, new_private_directory, sha256, unchanged
from frozen_event_cache_io import atomic_json, digest_json, text_hash, unavailable_cache

SCHEMA = "original-source-event-candidate-v1"
DEFAULT_ROOT = Path("/home/admin/workspace/RESSET论文数据")
DEFAULT_CALENDAR = Path("/home/admin/workspace/.thesis-validation/label-reference-20261124/market_calendar.json")
DEFAULT_OUTPUT = Path("/home/admin/workspace/.thesis-validation/autonomous-cpu-prep-20261204/events-v1")
BASE_FIELDS = ["event_id", "kind", "source_archive", "source_workbook", "source_sheet", "source_row",
               "source_observation_id", "source_nobs", "info_source", "company_code", "company_code_field",
               "raw_company_code", "raw_company_code_field", "stock_code", "stock_code_field", "mapping_status",
               "publication_date", "raw_publication_date", "available_date", "date_status", "report_date",
               "first_publication_date", "forecast_object", "body", "body_sha256", "body_components_json",
               "raw_content_sha256", "content_sha256", "candidate_family_id", "family_basis",
               "historical_version_certified", "revision_lineage_certified", "body_available_candidate",
               "event_json_valid", "raw_source_json"]
LEDGER_FIELDS = ["event_id", "kind", "candidate_family_id", "candidate_version_order", "publication_date",
                 "available_date", "body_sha256", "content_sha256", "raw_content_sha256", "source_observation_id",
                 "source_nobs", "source_archive", "source_workbook", "source_row", "historical_version_certified",
                 "revision_lineage_certified", "order_is_offline_diagnostic_not_feature"]
NATIVE_FIELDS = ["date", "stock_code", "lawsuit_native_available_candidate", "newest_lawsuit_age_sessions"] + [
    f"lawsuit_{metric}_{window}" for window in (5, 20, 60) for metric in ("count", "min_age", "max_age")]


def event_spec(kind):
    old = next(s for s in TABLES if s.key == kind + "_events")
    aliases = dict(old.source_aliases)
    aliases.update(source_observation_id=("观测ID()_ID", "观测ID_ID", "ID"),
                   source_nobs=("观测序号_nobs", "nobs"),
                   raw_company_code=("公司代码()_CompanyCode", "公司代码_CompanyCode"),
                   info_source=("信息来源_InfoSource", "InfoSource"))
    if kind == "lawsuit":
        aliases.update(subject_name=("事件主体名称_SubNm",), object_name=("交易对象名称_ObjNm",),
                       release_method=("披露方式()_RlsMtd",), behavior_method=("行为方式()_ActWay",))
    # No required stock/body fields: missing candidates must survive source recovery.
    return TableSpec(old.key, old.archive_tokens, tuple(aliases), aliases)


def iso_date(value):
    raw = value.strip()
    if not raw: return "", "missing_publication"
    try:
        d = date.fromisoformat(raw)
        if d.isoformat() != raw: raise ValueError("not canonical")
        return raw, "date_only"
    except ValueError:
        return "", "invalid_or_unverified_timestamp_publication"


def candidate(row, provenance, sessions):
    """Build one row-local identity; no future records or current crosswalk consulted."""
    kind = provenance["kind"]
    publication, status = iso_date(row.get("publication_date", ""))
    available = ""
    if publication:
        if publication < sessions[0]: status = "before_observed_calendar_no_join"
        else:
            available = available_session(publication, sessions) or ""
            if not available: status = "no_next_observed_market_session"
    company = row.get("company_code", "").strip()
    alternate = row.get("raw_company_code", "").strip()
    stock = row.get("stock_code", "").strip()
    # Preserve explicit codes as provided (including leading zeros); no zfill/current map.
    mapping = "explicit_source_stock_candidate_NOT_certified" if stock else "unmapped_missing_explicit_stock"
    report = row.get("report_date", "").strip()
    obj = row.get("forecast_object", "").strip()
    first = row.get("first_publication_date", "").strip()
    raw = provenance["raw_source"]
    raw_hash = digest_json(raw)
    source_id = {k: provenance[k] for k in ("kind", "source_archive", "source_workbook", "source_sheet", "source_row")}
    event_id = digest_json({"schema": SCHEMA, "source": source_id, "raw_content_sha256": raw_hash})
    components = ({"forecast_text": row.get("forecast_text", "")} if kind == "earnings" else
                  {key: row.get(key, "") for key in ("event_text", "behavior_text", "latest_status")})
    # NewestAdv belongs to this candidate's InfoPubDt only, never earliest IInfoPubDt.
    body = "\n".join(value for value in components.values() if value.strip())
    namespace = ("ComCd", company) if company else ("CompanyCode", alternate) if alternate else ("source_row", event_id)
    family_parts = ([report, obj] if kind == "earnings" else
                    [first, row.get("event_subject", ""), row.get("subject_name", ""), row.get("object_name", "")])
    complete_family = bool(company or alternate) and (bool(report and obj) if kind == "earnings" else bool(first))
    family = digest_json({"kind": kind, "company_namespace_and_code": namespace,
                          "candidate_parts": family_parts if complete_family else [event_id]})
    basis = ("company_namespace_reportperiod_forecastobject_candidate" if kind == "earnings" else
             "company_namespace_firstpublication_subject_object_candidate_NOT_case_identity") if complete_family else "isolated_incomplete_family"
    # Semantic duplicate identity excludes database observation IDs/nobs/latest company names,
    # but includes namespace, explicit stock, dates and all event-specific source values.
    semantic = {k: v for k, v in row.items() if k not in {"source_nobs", "source_observation_id", "info_source"}}
    content_hash = digest_json({"kind": kind, "values": semantic})
    result = {"event_id": event_id, **source_id,
              "source_observation_id": row.get("source_observation_id", ""), "source_nobs": row.get("source_nobs", ""),
              "info_source": row.get("info_source", ""), "company_code": company,
              "company_code_field": provenance["resolved_headers"].get("company_code", ""),
              "raw_company_code": alternate, "raw_company_code_field": provenance["resolved_headers"].get("raw_company_code", ""),
              "stock_code": stock, "stock_code_field": provenance["resolved_headers"].get("stock_code", ""),
              "mapping_status": mapping, "publication_date": publication,
              "raw_publication_date": row.get("publication_date", ""), "available_date": available, "date_status": status,
              "report_date": report, "first_publication_date": first, "forecast_object": obj, "body": body,
              "body_sha256": text_hash(body), "body_components_json": json.dumps(components, ensure_ascii=False),
              "raw_content_sha256": raw_hash, "content_sha256": content_hash, "candidate_family_id": family,
              "family_basis": basis, "historical_version_certified": 0, "revision_lineage_certified": 0,
              "body_available_candidate": int(bool(body.strip() and available)), "event_json_valid": 0,
              "raw_source_json": json.dumps(raw, ensure_ascii=False, sort_keys=True)}
    return result


def recover_workbook(workbook, archive_name, member, kind, sessions, audit):
    """Reuse existing stdlib streaming XLSX/cell/alias helpers, retain physical row refs."""
    spec = event_spec(kind)
    with zipfile.ZipFile(workbook) as book:
        sheet = workbook_sheet_path(book)
        shared = load_shared_strings(book)
        audit["independent_rows_including_header"] = count_rows_fast(book, sheet)
        with book.open(sheet) as stream:
            initial = stream.read(256 * 1024)
            header = next(ROW_RE.finditer(initial), None)
            if header is None: raise ValueError("No XLSX header in initial block")
            headers = {col: value.strip() for col, value in row_cells(header.group(1), set(range(512)), shared).items()}
            if len(headers.values()) != len(set(headers.values())): raise ValueError("Duplicate raw XLSX header")
            resolved = resolve_columns(headers, spec)
            if "publication_date" not in resolved: raise ValueError("InfoPubDt header absent; no fallback permitted")
            audit.update(source_sheet=sheet, resolved_headers={k: headers[v] for k, v in resolved.items()},
                         all_headers=list(headers.values()), missing_optional_fields=sorted(set(spec.source_aliases) - set(resolved)))
            for body in iter_row_bodies(stream, initial[header.end():]):
                source_rows = set(re.findall(rb'\br="[A-Z]+(\d+)"', body))
                if len(source_rows) != 1: raise ValueError("Missing/inconsistent physical worksheet row references")
                values = row_cells(body, set(headers), shared)
                raw = {name: values.get(col, "") for col, name in headers.items()}
                row = {name: values.get(col, "") for name, col in resolved.items()}
                provenance = {"kind": kind, "source_archive": archive_name, "source_workbook": member,
                              "source_sheet": sheet, "source_row": int(next(iter(source_rows))),
                              "raw_source": raw, "resolved_headers": audit["resolved_headers"]}
                yield candidate(row, provenance, sessions)


@contextmanager
def atomic_gzip(path):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as compressed:
                import io
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                    yield text
            raw.flush(); os.fsync(raw.fileno())
        os.replace(temp, path)
        path.chmod(0o600)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def create_database(path):
    con = sqlite3.connect(path)
    declarations = ",".join('"' + f + '" ' + ("INTEGER" if f in {"source_row", "historical_version_certified",
        "revision_lineage_certified", "body_available_candidate", "event_json_valid"} else "TEXT") for f in BASE_FIELDS)
    con.execute("CREATE TABLE events (" + declarations + ", PRIMARY KEY(event_id))")
    con.execute("CREATE UNIQUE INDEX source_row ON events(kind,source_archive,source_workbook,source_sheet,source_row)")
    return con


class AsOfEventPanel:
    """Only candidate source versions visible by cutoff; duplicates collapse *as of*.

    Families are optional diagnostic grouping, never a certified latest revision view.
    Missing mappings/dates are excluded from joins, not deleted from the source ledger.
    """
    def __init__(self, con, sessions):
        self.con = con; self.sessions = sessions; self.positions = {d: i for i, d in enumerate(sessions)}

    def cutoff(self, day):
        if day not in self.positions: raise ValueError("As-of cutoff must be an observed MARKET session")
        return self.positions[day]

    def versions(self, stock, day, kind=None, family_latest_candidates=False):
        self.cutoff(day)
        if not stock: return []
        sql = "SELECT * FROM events WHERE stock_code=? AND publication_date!='' AND publication_date<=? AND available_date!='' AND available_date<=?"
        parameters = [stock, day, day]
        if kind is not None:
            if kind not in {"earnings", "lawsuit"}: raise ValueError("Unknown event kind")
            sql += " AND kind=?"; parameters.append(kind)
        sql += " ORDER BY available_date,publication_date,event_id"
        fields = [d[0] for d in self.con.execute(sql, parameters).description]
        values = [dict(zip(fields, row)) for row in self.con.execute(sql, parameters)]
        if family_latest_candidates:
            families = {}
            for row in values: families[row["candidate_family_id"]] = row
            return list(families.values())
        return values

    def lawsuit_features(self, stock, day):
        cutoff = self.cutoff(day)
        newest = self.con.execute("SELECT MAX(available_date) FROM events WHERE kind='lawsuit' AND stock_code=? AND stock_code!='' AND available_date!='' AND available_date<=? AND publication_date<=?", (stock, day, day)).fetchone()[0]
        result = {"date": day, "stock_code": stock, "lawsuit_native_available_candidate": int(newest is not None),
                  "newest_lawsuit_age_sessions": cutoff - self.positions[newest] if newest else ""}
        for window in (5, 20, 60):
            lower = self.sessions[max(0, cutoff - window + 1)]
            rows = self.con.execute("SELECT DISTINCT content_sha256,available_date FROM events WHERE kind='lawsuit' AND stock_code=? AND stock_code!='' AND publication_date<=? AND available_date>=? AND available_date<=?", (stock, day, lower, day))
            ages = [cutoff - self.positions[available] for _, available in rows]
            result.update({f"lawsuit_count_{window}": len(ages), f"lawsuit_min_age_{window}": min(ages) if ages else "",
                           f"lawsuit_max_age_{window}": max(ages) if ages else ""})
        return result


def export_ledgers(con, output):
    with atomic_gzip(output / "event_candidates.csv.gz") as stream:
        writer = csv.writer(stream, lineterminator="\n"); writer.writerow(BASE_FIELDS)
        for row in con.execute("SELECT " + ",".join(BASE_FIELDS) + " FROM events ORDER BY kind,source_archive,source_workbook,source_row"):
            writer.writerow(row)
    with atomic_gzip(output / "candidate_family_version_ledger.csv.gz") as stream:
        writer = csv.DictWriter(stream, fieldnames=LEDGER_FIELDS, lineterminator="\n"); writer.writeheader()
        family, order = None, 0
        fields = [f for f in LEDGER_FIELDS if f not in {"candidate_version_order", "order_is_offline_diagnostic_not_feature"}]
        for values in con.execute("SELECT " + ",".join(fields) + " FROM events ORDER BY candidate_family_id,publication_date,available_date,event_id"):
            row = dict(zip(fields, values))
            if row["candidate_family_id"] != family: family, order = row["candidate_family_id"], 0
            order += 1
            writer.writerow(row | {"candidate_version_order": order, "order_is_offline_diagnostic_not_feature": 1})
    # All body-ready candidates survive regardless of predicted JSON status; no gold joined.
    count = 0
    with atomic_gzip(output / "frozen_producer_ready_inputs.jsonl.gz") as stream:
        fields = ["event_id", "kind", "stock_code", "publication_date", "available_date", "body", "body_sha256",
                  "source_archive", "source_workbook", "source_row", "historical_version_certified"]
        for values in con.execute("SELECT " + ",".join(fields) + " FROM events WHERE stock_code!='' AND body_available_candidate=1 ORDER BY available_date,event_id"):
            stream.write(json.dumps(dict(zip(fields, values)), ensure_ascii=False) + "\n"); count += 1
    return count


def export_native_panel(con, sessions, output, start, end):
    query = AsOfEventPanel(con, sessions)
    # Streaming active population starts only on first observable lawsuit, not its future last date.
    arrivals = {}
    for stock, available in con.execute("SELECT stock_code,MIN(available_date) FROM events WHERE kind='lawsuit' AND stock_code!='' AND available_date!='' GROUP BY stock_code"):
        arrivals.setdefault(available, []).append(stock)
    active = set(); newest = {}; totals = Counter(); daily = {}
    # Bulk date-cut queries avoid millions of per-stock SQL round trips. The public
    # per-stock API remains an independent as-of reference. Never read future rows.
    with atomic_gzip(output / "lawsuit_native_asof_5_20_60.csv.gz") as stream:
        writer = csv.DictWriter(stream, fieldnames=NATIVE_FIELDS, lineterminator="\n"); writer.writeheader()
        for cutoff, day in enumerate(sessions):
            active.update(arrivals.get(day, []))
            for stock, in con.execute("SELECT DISTINCT stock_code FROM events WHERE kind='lawsuit' AND stock_code!='' AND available_date=? AND publication_date<=?", (day, day)):
                newest[stock] = cutoff
            if not start <= day <= end: continue
            lower = sessions[max(0, cutoff - 59)]
            recent = {}
            for stock, content, available in con.execute("SELECT DISTINCT stock_code,content_sha256,available_date FROM events WHERE kind='lawsuit' AND stock_code!='' AND publication_date<=? AND available_date>=? AND available_date<=?", (day, lower, day)):
                recent.setdefault(stock, []).append(cutoff - query.positions[available])
            counts = Counter(rows=0, stocks_with_lawsuit_5=0, stocks_with_lawsuit_20=0, stocks_with_lawsuit_60=0)
            for stock in sorted(active):
                row = {"date": day, "stock_code": stock, "lawsuit_native_available_candidate": 1,
                       "newest_lawsuit_age_sessions": cutoff - newest[stock]}
                for window in (5, 20, 60):
                    ages = [age for age in recent.get(stock, ()) if age < window]
                    row.update({f"lawsuit_count_{window}": len(ages), f"lawsuit_min_age_{window}": min(ages) if ages else "",
                                f"lawsuit_max_age_{window}": max(ages) if ages else ""})
                    counts[f"stocks_with_lawsuit_{window}"] += bool(ages)
                writer.writerow(row); counts["rows"] += 1
            daily[day] = dict(counts); totals.update(counts)
    atomic_json(output / "native_daily_coverage.json", {"coverage": daily, "totals": dict(totals),
                "population": "only stocks with a lawsuit already available by each date; not an A-share census",
                "window_definition": "age in MARKET sessions 0..window-1 inclusive; distinct content hashes as of cutoff",
                "earnings_mask_dependency": False, "json_or_body_success_dependency": False,
                "historical_version_certified": False})
    return dict(totals)


def build_panel(source_root=DEFAULT_ROOT, calendar=DEFAULT_CALENDAR, output_dir=DEFAULT_OUTPUT,
                research_start="2017-02-06", research_end="2024-07-24"):
    started = time.perf_counter()
    root, calendar = Path(source_root).resolve(), Path(calendar).resolve()
    target = Path(output_dir).resolve()
    if target == root or root in target.parents: raise ValueError("Never write to original source tree")
    sessions = certified_calendar(json.loads(calendar.read_text(encoding="utf-8")))
    if not sessions[0] <= research_start <= research_end <= sessions[-1]: raise ValueError("Study window outside calendar")
    date.fromisoformat(research_start); date.fromisoformat(research_end)
    archives = {}
    for kind in ("earnings", "lawsuit"):
        token = "业绩预告" if kind == "earnings" else "诉讼仲裁"
        matches = sorted((root / "01-事件文本").glob("*" + token + "*.zip"))
        if len(matches) != 1: raise ValueError("Exactly one ordinary original event ZIP per kind required")
        archives[kind] = matches[0]
    code = [Path(__file__), REPO / "scripts/prepare_resset.py", REPO / "scripts/resset_xlsx_audit.py"] + [
        Path(__file__).with_name(name + ".py") for name in
        ("point_in_time", "build_fold_index", "validation_io", "extraction_schema", "annotation_validation", "risk_batch_contract", "frozen_event_cache_io")]
    before = fingerprints([*archives.values(), calendar, *code])
    output = new_private_directory(target); output.chmod(0o700)
    checkpoint = output / "checkpoint.json"
    atomic_json(checkpoint, {"schema": SCHEMA, "stage": "started", "complete": False, "input_and_code_sha256": before})
    con = create_database(output / "event_candidates.sqlite")
    workbooks = []; counts = Counter(); availability = Counter(); mappings = Counter(); years = Counter()
    try:
        for kind, archive_path in archives.items():
            with zipfile.ZipFile(archive_path) as archive:
                members = [m for m in archive.infolist() if m.filename.lower().endswith(".xlsx")]
                if not members: raise ValueError("Original archive contains no XLSX")
                for member in members:
                    expected = "EARPREANNCMT" if kind == "earnings" else "SUITARBTR_EXT"
                    if expected not in member.filename: raise ValueError("Unexpected original workbook family")
                    audit = {"kind": kind, "source_archive": str(archive_path.relative_to(root)), "source_workbook": member.filename, "rows": 0}
                    with tempfile.NamedTemporaryFile(suffix=".xlsx", dir=output) as temp:
                        with archive.open(member) as source: shutil.copyfileobj(source, temp)
                        temp.flush()
                        for row in recover_workbook(Path(temp.name), audit["source_archive"], member.filename, kind, sessions, audit):
                            con.execute("INSERT INTO events VALUES (" + ",".join("?" for _ in BASE_FIELDS) + ")", [row[f] for f in BASE_FIELDS])
                            counts[kind] += 1; audit["rows"] += 1
                            counts[kind + "_source_id_nonempty"] += bool(row["source_observation_id"])
                            counts[kind + "_source_nobs_nonempty"] += bool(row["source_nobs"])
                            counts[kind + "_body_nonempty"] += bool(row["body"].strip())
                            counts[kind + "_body_ready_explicit_stock"] += bool(row["body_available_candidate"] and row["stock_code"])
                            counts[kind + "_study_publication_rows"] += bool(research_start <= row["publication_date"] <= research_end)
                            availability[kind + "|" + row["date_status"]] += 1
                            mappings[kind + "|" + row["mapping_status"]] += 1
                            years[kind + "|" + (row["publication_date"][:4] or "missing")] += 1
                    if audit["rows"] + 1 != audit["independent_rows_including_header"]:
                        raise ValueError("Incomplete recovery: independent worksheet row count differs")
                    con.commit(); workbooks.append(audit)
                    atomic_json(checkpoint, {"schema": SCHEMA, "stage": "source_workbook_committed", "complete": False,
                                            "workbooks": workbooks, "counts": dict(counts), "input_and_code_sha256": before})
        con.execute("CREATE INDEX event_asof ON events(kind,stock_code,available_date,publication_date,content_sha256)")
        con.execute("CREATE INDEX event_daily_asof ON events(kind,available_date,stock_code,publication_date,content_sha256)")
        con.execute("CREATE INDEX family_versions ON events(candidate_family_id,publication_date,available_date,event_id)")
        con.commit()
        duplicate_summary = {}
        for kind in archives:
            duplicate_summary[kind] = {}
            for field in ("raw_content_sha256", "content_sha256", "body_sha256", "source_observation_id"):
                groups, extra = con.execute("SELECT COUNT(*),COALESCE(SUM(n-1),0) FROM (SELECT COUNT(*) n FROM events WHERE kind=? AND " + field + "!='' GROUP BY " + field + " HAVING COUNT(*)>1)", (kind,)).fetchone()
                duplicate_summary[kind][field] = {"duplicate_groups": groups, "extra_rows_retained": extra}
        family_summary = {"families": con.execute("SELECT COUNT(DISTINCT candidate_family_id) FROM events").fetchone()[0],
                          "multi_candidate_families": con.execute("SELECT COUNT(*) FROM (SELECT candidate_family_id FROM events GROUP BY candidate_family_id HAVING COUNT(*)>1)").fetchone()[0],
                          "multi_publication_candidate_families": con.execute("SELECT COUNT(*) FROM (SELECT candidate_family_id FROM events WHERE publication_date!='' GROUP BY candidate_family_id HAVING COUNT(DISTINCT publication_date)>1)").fetchone()[0]}
        ready_count = export_ledgers(con, output)
        atomic_json(checkpoint, {"stage": "candidate_ledgers_published", "complete": False, "counts": dict(counts),
                                "ready_inputs": ready_count, "workbooks": workbooks, "input_and_code_sha256": before,
                                "study_window": {"start": research_start, "end": research_end},
                                "published_ledger_sha256": {name: sha256(output / name) for name in
                                    ("event_candidates.csv.gz", "candidate_family_version_ledger.csv.gz", "frozen_producer_ready_inputs.jsonl.gz")}})
        native = export_native_panel(con, sessions, output, research_start, research_end)
        unavailable_cache(output / "frozen_event_cache.json")
        atomic_json(output / "frozen_producer_gate.json", {"schema": "frozen-producer-gate-v1", "gpu_run": False,
                    "real_qwen_cache_available": False, "full_gpu_producer_implemented": False,
                    "ready_input_artifact": "frozen_producer_ready_inputs.jsonl.gz", "ready_candidate_bodies": ready_count,
                    "cpu_writer": str(Path(__file__).with_name("frozen_event_cache_io.py")),
                    "required": ["exact complete local frozen model/config/adapter bundle SHA256", "local tokenizer bundle SHA256",
                                 "exact chat template SHA256", "frozen hidden layer and truncation policy",
                                 "audited body-only token range/character offsets and prompt/role/attention arrays",
                                 "actual producer hidden states; predicted JSON separate; no gold/confidence",
                                 "external producer inference evidence (not certified by CPU range validation)"],
                    "historical_version_certified": False, "formal_training_allowed": False})
        unchanged(before)
        con.close(); con = None
        artifacts = {p.name: sha256(p) for p in output.iterdir() if p.is_file() and p.name != "checkpoint.json"}
        report = {"schema": SCHEMA, "scope": "full_original_source_candidates_NOT_historical_disclosure_certification",
                  "counts": dict(counts), "workbooks": workbooks, "date_coverage": dict(availability), "mapping_coverage": dict(mappings),
                  "publication_year_counts": dict(sorted(years.items())), "duplicates_retained": duplicate_summary,
                  "candidate_families": family_summary, "native_lawsuit_panel": native,
                  "study_window": {"start": research_start, "end": research_end},
                  "calendar": {"source": str(calendar), "sessions": len(sessions), "first": sessions[0], "last": sessions[-1],
                               "scope": "existing DRET full-market/factor session crosscheck, not historical publication certification"},
                  "source_observation_id_is_disclosure_version_certification": False,
                  "historical_version_certified": False, "revision_lineage_certified": False,
                  "source_files_unchanged": True, "missing_stock_codes_backfilled": False,
                  "reportdate_used_as_publication": False, "latest_status_backfilled_to_firstpublication": False,
                  "future_outcome_or_gold_or_confidence_features": False,
                  "body_excluded_on_json_failure": False, "real_qwen_cache_available": False, "gpu_run": False,
                  "formal_training_allowed": False, "input_and_code_sha256": before, "artifacts_sha256": artifacts,
                  "elapsed_seconds": time.perf_counter() - started}
        atomic_json(output / "event_panel_report.json", report)
        atomic_json(checkpoint, {"schema": SCHEMA, "stage": "completed", "complete": True, "source_files_unchanged": True,
                                "artifacts_sha256": artifacts | {"event_panel_report.json": sha256(output / "event_panel_report.json")}})
        for p in output.iterdir():
            if p.is_file(): p.chmod(0o600)
        print(json.dumps({"counts": dict(counts), "native_panel_rows": native.get("rows", 0),
                          "historical_version_certified": False, "real_qwen_cache_available": False,
                          "report": str(output / "event_panel_report.json")}, ensure_ascii=False), flush=True)
        return report
    except Exception as exc:
        if con is not None: con.close()
        atomic_json(checkpoint, {"schema": SCHEMA, "stage": "failed", "complete": False,
                                "error_type": type(exc).__name__, "error": str(exc), "input_and_code_sha256": before})
        raise


def resume_panel(output_dir, *, recovery_identity=None):
    """Finish a durable ledger checkpoint; reject changed inputs or published ledgers.

    An older interrupted checkpoint lacking identities requires an explicit recovery
    identity copied from its recorded startup checkpoint. Never infer original hashes.
    Only this owned builder may have changed to improve CPU query execution; the prior
    builder SHA is retained. This is not disclosure/version or inference certification.
    """
    started = time.perf_counter()
    output = Path(output_dir).resolve()
    if output == REPO or REPO in output.parents: raise ValueError("Private output required")
    checkpoint = output / "checkpoint.json"
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    if state.get("stage") != "candidate_ledgers_published" or state.get("complete"):
        raise ValueError("Resume requires the complete candidate-ledger checkpoint")
    binding = state
    if not state.get("input_and_code_sha256"):
        if recovery_identity is None: raise ValueError("Startup recovery identity required; cannot invent provenance")
        binding = json.loads(Path(recovery_identity).read_text(encoding="utf-8"))
    previous = binding["input_and_code_sha256"]
    own = str(Path(__file__).resolve())
    unchanged({p: h for p, h in previous.items() if p != own})
    before = previous | {own: sha256(own)}
    for name, expected in binding["published_ledger_sha256"].items():
        if sha256(output / name) != expected: raise ValueError("Published ledger changed before resume")
    calendar = next(Path(p) for p in before if Path(p).name == "market_calendar.json")
    sessions = certified_calendar(json.loads(calendar.read_text(encoding="utf-8")))
    window = binding["study_window"]; start, end = window["start"], window["end"]
    con = sqlite3.connect(output / "event_candidates.sqlite")
    try:
        if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok": raise ValueError("Interrupted SQLite integrity failure")
        counts = dict(state["counts"])
        for kind in ("earnings", "lawsuit"):
            if con.execute("SELECT COUNT(*) FROM events WHERE kind=?", (kind,)).fetchone()[0] != counts[kind]:
                raise ValueError("Interrupted source counts differ from committed checkpoint")
        con.execute("CREATE INDEX IF NOT EXISTS event_daily_asof ON events(kind,available_date,stock_code,publication_date,content_sha256)")
        con.commit()
        # Preserve, never use, an interrupted derived gzip temporary product.
        preserved = []
        for partial in output.glob(".lawsuit_native_asof_5_20_60.csv.gz.*"):
            target = partial.with_name("interrupted_derived_native_partial_not_used_" + partial.name.rsplit(".", 1)[-1])
            partial.rename(target); preserved.append(target.name)
        atomic_json(checkpoint, state | {"input_and_code_sha256": before, "published_ledger_sha256": binding["published_ledger_sha256"],
                    "study_window": window, "previous_builder_sha256": previous[own], "resume_in_progress": True})
        native = export_native_panel(con, sessions, output, start, end)
        unavailable_cache(output / "frozen_event_cache.json")
        ready = state["ready_inputs"]
        atomic_json(output / "frozen_producer_gate.json", {"schema": "frozen-producer-gate-v1", "gpu_run": False,
                    "real_qwen_cache_available": False, "full_gpu_producer_implemented": False,
                    "ready_input_artifact": "frozen_producer_ready_inputs.jsonl.gz", "ready_candidate_bodies": ready,
                    "ready_inputs_sha256": sha256(output / "frozen_producer_ready_inputs.jsonl.gz"),
                    "cpu_writer": str(Path(__file__).with_name("frozen_event_cache_io.py")),
                    "required": ["complete local model/tokenizer/template artifact SHA256 bundles", "audited body-only token roles/offsets/range",
                                 "actual externally produced frozen hidden states", "separate strict predicted JSON, no gold/confidence",
                                 "external producer inference evidence; CPU checks are not inference certification"],
                    "historical_version_certified": False, "formal_training_allowed": False})
        coverage = {kind + "|" + status: n for kind, status, n in con.execute("SELECT kind,date_status,COUNT(*) FROM events GROUP BY kind,date_status")}
        mappings = {kind + "|" + status: n for kind, status, n in con.execute("SELECT kind,mapping_status,COUNT(*) FROM events GROUP BY kind,mapping_status")}
        years = {kind + "|" + year: n for kind, year, n in con.execute("SELECT kind,SUBSTR(publication_date,1,4),COUNT(*) FROM events GROUP BY kind,SUBSTR(publication_date,1,4)")}
        duplicates = {}
        for kind in ("earnings", "lawsuit"):
            duplicates[kind] = {}
            for field in ("raw_content_sha256", "content_sha256", "body_sha256", "source_observation_id"):
                groups, extra = con.execute("SELECT COUNT(*),COALESCE(SUM(n-1),0) FROM (SELECT COUNT(*) n FROM events WHERE kind=? AND " + field + "!='' GROUP BY " + field + " HAVING COUNT(*)>1)", (kind,)).fetchone()
                duplicates[kind][field] = {"duplicate_groups": groups, "extra_rows_retained": extra}
        families = {"families": con.execute("SELECT COUNT(DISTINCT candidate_family_id) FROM events").fetchone()[0],
                    "multi_candidate_families": con.execute("SELECT COUNT(*) FROM (SELECT candidate_family_id FROM events GROUP BY candidate_family_id HAVING COUNT(*)>1)").fetchone()[0],
                    "multi_publication_candidate_families": con.execute("SELECT COUNT(*) FROM (SELECT candidate_family_id FROM events WHERE publication_date!='' GROUP BY candidate_family_id HAVING COUNT(DISTINCT publication_date)>1)").fetchone()[0]}
        con.close(); con = None
        unchanged(before)
        artifacts = {p.name: sha256(p) for p in output.iterdir() if p.is_file() and p.name != "checkpoint.json"}
        report = {"schema": SCHEMA, "scope": "full_original_source_candidates_NOT_historical_disclosure_certification",
                  "counts": counts, "workbooks": binding.get("workbooks", []), "date_coverage": coverage, "mapping_coverage": mappings,
                  "publication_year_counts": years, "duplicates_retained": duplicates, "candidate_families": families,
                  "native_lawsuit_panel": native, "study_window": window,
                  "calendar": {"source": str(calendar), "sessions": len(sessions), "first": sessions[0], "last": sessions[-1]},
                  "source_files_unchanged": True, "missing_stock_codes_backfilled": False, "reportdate_used_as_publication": False,
                  "latest_status_backfilled_to_firstpublication": False, "source_observation_id_is_disclosure_version_certification": False,
                  "historical_version_certified": False, "revision_lineage_certified": False,
                  "future_outcome_or_gold_or_confidence_features": False, "body_excluded_on_json_failure": False,
                  "real_qwen_cache_available": False, "gpu_run": False, "formal_training_allowed": False,
                  "input_and_code_sha256": before, "artifacts_sha256": artifacts, "previous_builder_sha256": previous[own],
                  "tool_time_limit_interruption_resumed": True, "preserved_interrupted_derived_products_not_inputs": preserved,
                  "elapsed_resume_seconds": time.perf_counter() - started}
        atomic_json(output / "event_panel_report.json", report)
        atomic_json(checkpoint, {"schema": SCHEMA, "stage": "completed", "complete": True, "source_files_unchanged": True,
                    "tool_time_limit_interruption_resumed": True,
                    "artifacts_sha256": artifacts | {"event_panel_report.json": sha256(output / "event_panel_report.json")}})
        for p in output.iterdir():
            if p.is_file(): p.chmod(0o600)
        print(json.dumps({"counts": counts, "native_panel_rows": native["rows"], "report": str(output / "event_panel_report.json"),
                          "resumed_after_tool_time_limit": True, "real_qwen_cache_available": False}), flush=True)
        return report
    finally:
        if con is not None: con.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--calendar", type=Path, default=DEFAULT_CALENDAR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--research-start", default="2017-02-06")
    p.add_argument("--research-end", default="2024-07-24")
    p.add_argument("--resume", action="store_true", help="finish a committed candidate-ledger checkpoint")
    p.add_argument("--recovery-identity", type=Path, help="recorded startup identity for a legacy interrupted checkpoint")
    a = p.parse_args()
    if a.resume: resume_panel(a.output_dir, recovery_identity=a.recovery_identity)
    else: build_panel(a.source_root, a.calendar, a.output_dir, a.research_start, a.research_end)


if __name__ == "__main__": main()
