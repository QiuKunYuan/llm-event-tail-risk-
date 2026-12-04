"""CPU-only, private RESSET disclosure/edge candidates; NEVER a certified graph.

Raw CSV records (76 original variables plus workbook/row provenance) are immutable.
The logical source_row_position is one-based, excluding the CSV header, and survives
restart. A disclosure candidate is keyed by BOTH issuer namespaces, report date,
publication date and InfoSource. SHSer/ShrSer_Type are retained ROW fields, not
version/list identifiers. Acode is an observed security code, NOT an issuer alias.

Strict structure requires all original rows, exactly ranks 1..10, unique raw-GDID
(or row-private unknown) pairs, nonnegative finite holdings, a common positive
total-share denominator, fraction-scale PctTotShr, compatible bases/order/sum.
Repeated ranks are separately profiled as possible ties, identity conflicts,
exact repeats or mixed holdings; never truncate, split by series or deduplicate.
Structure does NOT certify list semantics, historical vintage or entity identity.

Snapshots first choose the latest PUBLIC report, then its latest PUBLIC version
(next market session after InfoPubDt). Ambiguous simultaneous candidates and
non-strict latest candidates block that issuer; no silent older-list fallback.
They replace entire lists, never accumulate edges. All raw-GDID nodes are only
candidates. Missing GDID creates a unique private unknown, NEVER a name merge.
Latest company names are retained in raw records, never used as historical names.

Optional --certificates accepts a PRIVATE JSON array. See certificate_schema.json
for the review-only schema. Independent hashed documents must support issuer /
security mapping, group/list/version/public availability and EACH entity. Checking
syntax, hashes and references cannot establish reviewer independence or semantics:
even documentary-complete submissions DO NOT turn accepted/accepted_complete true.
This builder has no formal export. An independent, separately governed integration
is required; formal_graph_gate rejects every artifact produced here.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import gzip
import hashlib
import itertools
import json
import math
import os
import sqlite3
import sys
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
sys.path.insert(0, str(REPO / "scripts"))
from prepare_resset import TABLES, TableSpec, resolve_columns  # noqa: E402
from point_in_time import available_session  # noqa: E402

SOURCE_DIR = WORKSPACE / ".thesis-validation/shareholders-redownload-20261124/full-source-audit-v2"
DEFAULT_OUTPUT = WORKSPACE / ".thesis-validation/autonomous-cpu-prep-20261204/holdings-graph-v1"
DEFAULT_CALENDAR = WORKSPACE / ".thesis-validation/label-reference-20261124/market_calendar.json"
START, CUTOFF = "2015-01-01", "2024-07-24"
ASOFS = ("2021-06-30", "2021-12-31", "2022-06-30", "2022-12-30",
         "2023-06-30", "2023-12-29", "2024-06-28", "2024-07-24")
RAW_FIELDS = tuple("CompanyCode ComCd LComNm A_StkCd B_StkCd H_StkCd LstFlg YrFlg QtrFlg EndDt InfoPubDt InfoSource InfoTypeCd OrgDisSHFlg SHSer ShrSer_Type GDID ShRank SHLst SHAttrib SHChrctCd SHChrct SHTypeCd SHType SHQual_QDII SHQual_QFII SHQual_RQFII SecuInnerCode SecuCd SecuAbbr HoldSumChg HoldSumChgRt RestrTrdShr UnstrTrdShr RefinLoanShr UnsPctTotShr UnsPctATrdShr ShrChrctStat HoldChgTp ComFullShr TrdShr ComStateShr ComLPShr HoldSum PctTotShr PctTrdShr A_TrdShr HoldAShrSum HoldAPctTrdAShr RestrainedAShr UnstintedAShr B_TrdShr HoldBShrSum H_TrdShr HoldHShrSum HoldOtherShrSum HoldShrASum RestrainedShrA UnstintedShrA HoldShrBSum RestrainedShrB UnstintedShrB HoldShrCSum HoldShrDSum HoldOtherComShrSum PrefShrWithVotRight VotRightVol VotRightRt SpcVotRightVol PledgeInvSum FreInvSum PFStat ConctRel ConctStat ActCcrtStat Notes".split())
TOL = 1e-6


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(encoded(value).encode("utf-8")).hexdigest()


@contextlib.contextmanager
def atomic_file(path, compressed=False):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as raw:
        if compressed:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                import io
                with io.TextIOWrapper(gz, encoding="utf-8", newline="") as text:
                    yield text
        else:
            import io
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            try:
                yield text
                text.flush()
            finally:
                text.detach()
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json(path, value):
    with atomic_file(path) as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def numeric(value):
    try:
        n = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return n if math.isfinite(n) else None


def integer(value):
    n = numeric(value)
    return int(n) if n is not None and n.is_integer() else None


def iso_date(value):
    try:
        return date.fromisoformat(value).isoformat()
    except (ValueError, TypeError):
        return None


def source_columns(headers, original_headers):
    """Resolve original aliases, then translate their verified positions to raw CSV.

    The redownload CSV uses variable-only names; its audit preserves Chinese
    original headers. Do NOT substitute guessed normalized CSV/model mappings.
    """
    if len(headers) != 78 or set(headers) != set(RAW_FIELDS) | {"source_workbook", "source_row"}:
        raise ValueError("Expected exact raw 76 variables plus two provenance fields")
    if len(set(headers)) != len(headers):
        raise ValueError("Duplicate raw CSV header")
    original = {int(k): v for k, v in original_headers.items()}
    if len(original) != 76:
        raise ValueError("Original header registry must contain all 76 fields")
    raw_at = {}
    for position, header in original.items():
        matches = [v for v in RAW_FIELDS if header == v or header.endswith("_" + v)]
        if not matches:
            raise ValueError("Unknown original source header")
        raw_at[position] = max(matches, key=len)
    if len(set(raw_at.values())) != 76 or set(raw_at.values()) != set(RAW_FIELDS):
        raise ValueError("Original source header registry is not a one-to-one raw76 mapping")
    base = next(s for s in TABLES if s.key == "shareholders")
    company_aliases = next(s for s in TABLES if s.key == "daily_returns").source_aliases["raw_company_code"]
    spec = TableSpec(base.key, base.archive_tokens, base.output_fields,
                     dict(base.source_aliases, raw_company_code=company_aliases))
    resolved = resolve_columns(original, spec)
    required = {"company_code", "raw_company_code", "stock_code", "report_date", "publication_date",
                "holder_rank", "holder_id", "holder_name", "holder_attribute", "holder_series",
                "holder_series_by_type", "info_source", "info_type_code", "original_disclosure_flag",
                "holding_shares", "total_shares", "pct_total"}
    if not required <= set(resolved):
        raise ValueError("Original source aliases missing: " + str(sorted(required - set(resolved))))
    return {field: raw_at[position] for field, position in resolved.items()}


def holder_node(raw, position, source_hash):
    # No strip/case-fold/name fallback/numeric coercion of raw GDID.
    if raw["GDID"]:
        return "candidate_raw_GDID:" + raw["GDID"]
    return "private_unknown:" + source_hash + ":" + str(position)


def candidate_record(raw, position, columns, sessions, source_hash):
    r = {k: raw[v] for k, v in columns.items()}
    publication, report = iso_date(r["publication_date"]), iso_date(r["report_date"])
    errors = []
    if report is None or not START <= report <= CUTOFF:
        errors.append("report_date_out_of_scope_or_invalid")
    if report is not None and publication is not None and report > publication:
        errors.append("report_after_publication")
    for key in ("raw_company_code", "company_code", "info_source"):
        if not r[key]:
            errors.append("missing_" + key)
    rank, share = integer(r["holder_rank"]), numeric(r["pct_total"])
    hold, total = numeric(r["holding_shares"]), numeric(r["total_shares"])
    if rank is None or not 1 <= rank <= 10:
        errors.append("rank_outside_1_to_10_or_invalid")
    if share is None or not 0 <= share <= 1:
        errors.append("pct_total_not_finite_fraction_0_to_1")
    if hold is None or hold < 0:
        errors.append("holding_shares_not_finite_nonnegative")
    if total is None or total <= 0:
        errors.append("total_shares_not_finite_positive")
    if hold is not None and total is not None and total > 0 and share is not None:
        if abs(hold / total - share) > TOL:
            errors.append("incompatible_total_share_basis_no_rescaling")
    available = available_session(publication, sessions) if publication else None
    if available is None:
        errors.append("next_public_market_session_unavailable")
    # Invalid report/key rows remain in the row ledger with no disclosure group.
    groupable = report is not None and all(r[k] for k in ("raw_company_code", "company_code", "info_source"))
    key = [r["raw_company_code"], r["company_code"], report, publication, r["info_source"]]
    return {"position": position, "group_id": digest(key) if groupable else None,
            "key": key, "available_date": available, "raw": raw, "rank": rank,
            "share": share, "hold": hold, "total": total, "attribute": integer(r["holder_attribute"]),
            "holder_node": holder_node(raw, position, source_hash), "errors": errors}


def classify_group(records):
    """Profile all rows, with ties distinct from conflicts and strict structure."""
    reasons = set(itertools.chain.from_iterable(r["errors"] for r in records))
    ranks = Counter(r["rank"] for r in records)
    repeated = {rank for rank, n in ranks.items() if n > 1}
    by_rank = defaultdict(list)
    for r in records:
        by_rank[r["rank"]].append(r)
    possible_tie = identity_conflict = exact_repeat = mixed_holdings = False
    for rank in repeated:
        rows = by_rank[rank]
        identities = {(r["raw"]["GDID"], r["raw"]["SHLst"]) for r in rows}
        values = {(r["share"], r["hold"], r["total"]) for r in rows}
        identity_conflict |= len(identities) > 1
        possible_tie |= (len(identities) > 1 and len(values) == 1 and
                         all(r["share"] is not None and r["hold"] is not None for r in rows))
        mixed_holdings |= len(values) > 1
        exact_repeat |= len({encoded({k: r["raw"][k] for k in RAW_FIELDS}) for r in rows}) < len(rows)
    if len(records) != 10 or set(ranks) != set(range(1, 11)) or repeated:
        reasons.add("not_exactly_ten_singleton_ranks")
    if len({r["holder_node"] for r in records}) != len(records):
        reasons.add("duplicate_issuer_holder_pair")
    totals = {r["total"] for r in records}
    if len(totals) != 1:
        reasons.add("mixed_total_share_denominators")
    stocks = {r["raw"]["A_StkCd"] for r in records}
    if len(stocks) != 1:
        reasons.add("conflicting_observed_Acode_within_candidate")
    shares = [r["share"] for r in records]
    if all(s is not None and 0 <= s <= 1 for s in shares):
        if sum(shares) > 1 + TOL:
            reasons.add("pct_total_sum_above_one")
        if not repeated and all(r["rank"] is not None for r in records):
            ordered = sorted(records, key=lambda r: r["rank"])
            if any(a["share"] + TOL < b["share"] for a, b in zip(ordered, ordered[1:])):
                reasons.add("rank_share_order_conflict")
    return {"row_count": len(records), "rank_counts": {str(k): v for k, v in ranks.items()},
            "complete_structure_only": not reasons, "block_reasons": sorted(reasons),
            "repeated_ranks": bool(repeated), "possible_equal_holding_ties": possible_tie,
            "same_rank_identity_field_conflicts": identity_conflict,
            "same_rank_exact_raw_repeats": exact_repeat, "same_rank_mixed_holdings": mixed_holdings,
            "missing_GDID_rows": sum(not r["raw"]["GDID"] for r in records),
            "accepted": False, "accepted_complete": False, "source_certified": False}


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS candidate_rows(
 source_row_position INTEGER PRIMARY KEY, source_sha256 TEXT NOT NULL,
 group_id TEXT, holder_node TEXT NOT NULL, rank INTEGER, share REAL, hold REAL,
 total REAL, attribute INTEGER, raw_json TEXT NOT NULL, errors_json TEXT NOT NULL,
 accepted INTEGER NOT NULL DEFAULT 0 CHECK(accepted=0),
 accepted_complete INTEGER NOT NULL DEFAULT 0 CHECK(accepted_complete=0));
CREATE TABLE IF NOT EXISTS disclosures(
 group_id TEXT PRIMARY KEY, raw_CompanyCode TEXT NOT NULL, raw_ComCd TEXT NOT NULL,
 report_date TEXT NOT NULL, publication_date TEXT NOT NULL, info_source TEXT NOT NULL,
 available_date TEXT, complete_structure_only INTEGER NOT NULL,
 profile_json TEXT NOT NULL,
 accepted INTEGER NOT NULL DEFAULT 0 CHECK(accepted=0),
 accepted_complete INTEGER NOT NULL DEFAULT 0 CHECK(accepted_complete=0));
"""


def meta(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def set_meta(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, encoded(value)))


def parse_source(db, source, columns, sessions, source_hash, output, expected_rows, chunk_size):
    if meta(db, "parse_complete", False):
        return
    checkpoint = meta(db, "parsed_position", 0)
    counts = Counter(meta(db, "parse_counts", {}))
    batch = []
    def commit(position, finished=False):
        db.executemany("INSERT INTO candidate_rows(source_row_position,source_sha256,group_id,holder_node,rank,share,hold,total,attribute,raw_json,errors_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
        set_meta(db, "parsed_position", position)
        set_meta(db, "parse_counts", dict(counts))
        if finished:
            set_meta(db, "parse_complete", True)
        db.commit()  # row ledger AND counters advance in the SAME transaction.
        batch.clear()
        write_json(output / "checkpoint.json", {"stage": "parsed" if finished else "parsing",
                   "source_sha256": source_hash, "source_row_position": position,
                   "counts": dict(counts), "formal_graph_available": False})
    position = 0
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for position, raw in enumerate(reader, 1):
            if None in raw or any(v is None for v in raw.values()):
                raise ValueError("Malformed CSV record at logical position " + str(position))
            if position <= checkpoint:
                continue
            counts["source_rows"] += 1
            publication = iso_date(raw[columns["publication_date"]])
            flags = (integer(raw[columns["info_type_code"]]) == 1 and
                     integer(raw[columns["original_disclosure_flag"]]) == 1)
            if flags:
                counts["main_list_rows_all_dates"] += 1
            if flags and publication is not None and START <= publication <= CUTOFF:
                counts["candidate_rows_publication_in_scope"] += 1
                rec = candidate_record(raw, position, columns, sessions, source_hash)
                counts["rows_without_group_keys"] += rec["group_id"] is None
                counts["candidate_rows_missing_GDID"] += not raw["GDID"]
                counts["candidate_enterprise_attribute_rows_2_NOT_certified"] += rec["attribute"] == 2
                counts["candidate_non_natural_attribute_rows_2_or_3_NOT_certified"] += rec["attribute"] in (2, 3)
                for error in rec["errors"]:
                    counts["row_issue_" + error] += 1
                batch.append((position, source_hash, rec["group_id"], rec["holder_node"], rec["rank"],
                              rec["share"], rec["hold"], rec["total"], rec["attribute"],
                              encoded(raw), encoded(rec["errors"])))
            if position % chunk_size == 0:
                commit(position)
    if position != expected_rows:
        raise ValueError(f"Full-source row count mismatch: {position} != {expected_rows}")
    commit(position, True)


def db_record(row):
    position, group_id, node, rank, share, hold, total, attribute, raw, errors = row
    return {"position": position, "group_id": group_id, "holder_node": node, "rank": rank,
            "share": share, "hold": hold, "total": total, "attribute": attribute,
            "raw": json.loads(raw), "errors": json.loads(errors)}


ROW_SELECT = "source_row_position,group_id,holder_node,rank,share,hold,total,attribute,raw_json,errors_json"


def build_disclosures(db, sessions, output):
    if meta(db, "groups_complete", False):
        return
    db.execute("CREATE INDEX IF NOT EXISTS candidate_group_position ON candidate_rows(group_id,source_row_position)")
    db.commit()
    after = meta(db, "group_checkpoint", "")
    counts = Counter(meta(db, "group_counts", {}))
    cursor = db.execute("SELECT " + ROW_SELECT + " FROM candidate_rows WHERE group_id>? ORDER BY group_id,source_row_position", (after,))
    processed = 0
    for group_id, rows in itertools.groupby(cursor, key=lambda r: r[1]):
        records = [db_record(row) for row in rows]
        raw = records[0]["raw"]
        profile = classify_group(records)
        available = available_session(raw["InfoPubDt"], sessions)
        db.execute("INSERT INTO disclosures(group_id,raw_CompanyCode,raw_ComCd,report_date,publication_date,info_source,available_date,complete_structure_only,profile_json) VALUES (?,?,?,?,?,?,?,?,?)",
                   (group_id, raw["CompanyCode"], raw["ComCd"], iso_date(raw["EndDt"]),
                    iso_date(raw["InfoPubDt"]), raw["InfoSource"], available,
                    int(profile["complete_structure_only"]), encoded(profile)))
        counts["candidate_disclosures"] += 1
        counts["candidate_group_size_" + str(len(records))] += 1
        counts["complete_structure_only_NOT_source_certified"] += profile["complete_structure_only"]
        for key in ("repeated_ranks", "possible_equal_holding_ties", "same_rank_identity_field_conflicts",
                    "same_rank_exact_raw_repeats", "same_rank_mixed_holdings"):
            counts[key] += profile[key]
        for reason in profile["block_reasons"]:
            counts["group_issue_" + reason] += 1
        after = group_id
        processed += 1
        if processed % 2000 == 0:
            set_meta(db, "group_checkpoint", after)
            set_meta(db, "group_counts", dict(counts))
            db.commit()
            write_json(output / "checkpoint.json", {"stage": "grouping", "completed_groups": counts["candidate_disclosures"], "formal_graph_available": False})
    set_meta(db, "group_checkpoint", after)
    set_meta(db, "group_counts", dict(counts))
    set_meta(db, "groups_complete", True)
    db.execute("CREATE INDEX IF NOT EXISTS public_disclosure ON disclosures(available_date,raw_ComCd,report_date)")
    db.commit()


def select_latest(disclosures, asof):
    """Latest report precedence; latest public version only; ties remain blocked."""
    latest = {}
    for group in disclosures:
        if not group["available_date"] or group["available_date"] > asof:
            continue
        priority = (group["report_date"], group["available_date"], group["publication_date"])
        old = latest.get(group["issuer_node"])
        if old is None or priority > old[0]:
            latest[group["issuer_node"]] = (priority, [group])
        elif priority == old[0]:
            old[1].append(group)
    selected, blocked = {}, Counter()
    for issuer, (_, groups) in latest.items():
        if len(groups) != 1:
            blocked["ambiguous_latest_public_candidates"] += 1
        elif not groups[0]["complete_structure_only"]:
            blocked["latest_public_candidate_not_strict_structure"] += 1
        else:
            selected[issuer] = groups[0]
    return selected, dict(blocked), len(latest)


def validate_edges(edges):
    seen = set()
    for e in edges:
        s = e["share"]
        if s is None or not math.isfinite(s) or not 0 <= s <= 1:
            raise ValueError("Candidate shares must be finite nonnegative fractions, without rescaling")
        pair = (e["issuer_node"], e["holder_node"])
        if pair in seen:
            raise ValueError("Duplicate issuer-holder pair; do not silently deduplicate")
        seen.add(pair)
        if e.get("accepted", False) or e.get("accepted_complete", False):
            raise ValueError("This candidate builder may not approve edges")


def leave_target_self_out(edges, company_values):
    """Private structural capability only; no fitting or financial optimization.

    Return peer weighted means per edge and peer mass. Zero-share edges contribute
    nothing, a single-owner holder has zero cross-company mass. Duplicate pairs or
    any negative/mixed invalid shares fail rather than cancel/renormalize them.
    """
    validate_edges(edges)
    sums, masses = defaultdict(float), defaultdict(float)
    for e in edges:
        value = company_values[e["issuer_node"]]
        if not math.isfinite(value):
            raise ValueError("Nonfinite company value")
        sums[e["holder_node"]] += value * e["share"]
        masses[e["holder_node"]] += e["share"]
    result = []
    for e in edges:
        peer_mass = max(0., masses[e["holder_node"]] - e["share"])
        peer_sum = sums[e["holder_node"]] - company_values[e["issuer_node"]] * e["share"]
        result.append((peer_sum / peer_mass if peer_mass > 1e-15 else 0., peer_mass))
    return result


def graph_stats(edges):
    """Count the actual materialized POSITIVE-WEIGHT bipartite candidate graph."""
    validate_edges(edges)
    positive = [e for e in edges if e["share"] > 0]
    issuer_degree, holder_degree = Counter(), Counter()
    parent, size = {}, {}
    def find(node):
        parent.setdefault(node, node)
        size.setdefault(node, 1)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    for e in positive:
        c, h = e["issuer_node"], e["holder_node"]
        issuer_degree[c] += 1
        holder_degree[h] += 1
        union(("issuer", c), ("holder", h))
    component = defaultdict(lambda: [0, 0])
    for node in parent:
        component[find(node)][node[0] == "holder"] += 1
    component_sizes = Counter((c, h) for c, h in component.values())
    shared = {h for h, d in holder_degree.items() if d >= 2}
    exposed = {e["issuer_node"] for e in positive if e["holder_node"] in shared}
    largest = max(component.values(), key=lambda v: sum(v), default=[0, 0])
    return {"materialized_edges_including_zero": len(edges), "positive_weight_edges": len(positive),
            "zero_weight_rows": len(edges) - len(positive),
            "issuer_nodes": len(issuer_degree), "holder_candidate_nodes": len(holder_degree),
            "raw_GDID_candidate_nodes_NOT_certified": sum(h.startswith("candidate_raw_GDID:") for h in holder_degree),
            "private_unknown_nodes": sum(h.startswith("private_unknown:") for h in holder_degree),
            "shared_holder_candidates_degree_ge_2_NOT_certified_institutions": len(shared),
            "single_owner_holder_candidates": sum(d == 1 for d in holder_degree.values()),
            "issuers_with_leave_target_out_peer_evidence": len(exposed),
            "edges_with_leave_target_out_peer_evidence": sum(e["holder_node"] in shared for e in positive),
            "issuer_degree_histogram": dict(sorted(Counter(issuer_degree.values()).items())),
            "holder_degree_histogram": dict(sorted(Counter(holder_degree.values()).items())),
            "max_holder_degree": max(holder_degree.values(), default=0),
            "components": len(component), "largest_component_issuers": largest[0],
            "largest_component_holder_candidates": largest[1],
            "component_size_histogram": [{"issuers": c, "holders": h, "components": n}
                                          for (c, h), n in sorted(component_sizes.items())],
            "company_pair_holder_incidence_NOT_distinct_projected_pairs": sum(d * (d - 1) // 2 for d in holder_degree.values()),
            "unique_issuer_holder_pairs": True, "accepted_edges": 0, "formal_graph_available": False}


def formal_graph_gate(artifact):
    """Hard stop: rank structure / raw GDID / submitted certificates give no authority."""
    raise PermissionError("Candidate-only holdings cannot enter the formal model gate; independent source/version/issuer/entity acceptance is unavailable")


CERTIFICATE_SCHEMA = {
    "schema_version": 1, "mode": "documentary_review_only_no_auto_approval",
    "input": "JSON array of submissions; raw identifiers and documents stay outside Git",
    "required_submission_fields": ["schema_version", "source_sha256", "group_id", "source_row_positions", "issuer", "group_version", "entities"],
    "issuer": {"CompanyCode": "exact raw namespace", "ComCd": "exact raw namespace",
               "predicted_stock_code": "separately supported security code, not CompanyCode/ComCd fallback", "evidence": "document reference"},
    "group_version": {"version_id": "independent original disclosure/version identity", "list_type": "top10_total",
                      "complete": True, "report_date": "YYYY-MM-DD", "publication_date": "YYYY-MM-DD",
                      "available_date": "verified next market session", "evidence": "document reference"},
    "entities": [{"source_row_position": "integer for EACH original row", "GDID": "exact raw, may be empty",
                  "entity_id": "independently audited entity, NOT inferred from name/raw GDID",
                  "entity_kind": "institution/product/nominee/natural_person/private_unknown",
                  "institution_eligible": "explicit boolean, private_unknown must be false", "evidence": "document reference"}],
    "document_reference": {"path": "absolute private independent document, not source/candidate output",
                           "sha256": "64 hex file hash", "locator": "page/table/section",
                           "reviewer": "independent reviewer identity", "reviewed_on": "YYYY-MM-DD", "independent": True},
    "authority_limit": "Hash/schema consistency is NOT semantic/independence validation. Even documentary-complete submissions remain accepted=false and formal_graph_available=false."
}


def check_document(reference, source, output):
    if not isinstance(reference, dict):
        return False
    try:
        p = Path(reference["path"]).resolve()
        if not p.is_absolute() or p == source.resolve() or p.is_relative_to(output.resolve()) or p.is_relative_to(REPO):
            return False
        return (reference.get("independent") is True and bool(reference.get("reviewer")) and
                bool(reference.get("locator")) and iso_date(reference.get("reviewed_on")) is not None and
                p.is_file() and sha256(p) == reference.get("sha256"))
    except (KeyError, TypeError, OSError):
        return False


def review_certificate(db, submission, source_hash, source, output):
    reasons = []
    if not isinstance(submission, dict):
        return {"documentary_complete": False, "block_reasons": ["invalid_submission"], "accepted": False}
    if submission.get("schema_version") != 1 or submission.get("source_sha256") != source_hash:
        reasons.append("schema_or_source_hash_mismatch")
    row = db.execute("SELECT raw_CompanyCode,raw_ComCd,report_date,publication_date,available_date,complete_structure_only FROM disclosures WHERE group_id=?", (str(submission.get("group_id", "")),)).fetchone()
    if row is None:
        reasons.append("unknown_candidate_group")
    else:
        rows = list(db.execute("SELECT source_row_position,raw_json FROM candidate_rows WHERE group_id=? ORDER BY source_row_position", (submission["group_id"],)))
        expected_positions = [r[0] for r in rows]
        if submission.get("source_row_positions") != expected_positions:
            reasons.append("row_membership_mismatch")
        issuer = submission.get("issuer", {})
        if not isinstance(issuer, dict):
            issuer = {}
        observed = {json.loads(r[1])["A_StkCd"] for r in rows}
        if (issuer.get("CompanyCode") != row[0] or issuer.get("ComCd") != row[1] or
            not issuer.get("predicted_stock_code") or observed != {issuer.get("predicted_stock_code")} or
            not check_document(issuer.get("evidence"), source, output)):
            reasons.append("missing_independent_issuer_security_evidence")
        version = submission.get("group_version", {})
        if not isinstance(version, dict):
            version = {}
        if (not version.get("version_id") or version.get("list_type") != "top10_total" or
            version.get("complete") is not True or version.get("report_date") != row[2] or
            version.get("publication_date") != row[3] or version.get("available_date") != row[4] or
            not check_document(version.get("evidence"), source, output)):
            reasons.append("missing_independent_group_version_public_availability_evidence")
        if not row[5]:
            reasons.append("not_strict_structure_unresolved_candidate")
        entities = submission.get("entities", [])
        if not isinstance(entities, list) or any(not isinstance(e, dict) for e in entities):
            entities = []
        positions = [e.get("source_row_position") for e in entities]
        if positions != expected_positions:
            reasons.append("missing_or_duplicate_entity_row_evidence")
        else:
            for (_, raw), entity in zip(rows, entities):
                r = json.loads(raw)
                if (entity.get("GDID") != r["GDID"] or not entity.get("entity_id") or
                    entity.get("entity_kind") not in {"institution", "product", "nominee", "natural_person", "private_unknown"} or
                    not isinstance(entity.get("institution_eligible"), bool) or
                    (not r["GDID"] and (entity.get("entity_kind") != "private_unknown" or entity.get("institution_eligible") is not False)) or
                    not check_document(entity.get("evidence"), source, output)):
                    reasons.append("missing_independent_entity_evidence")
                    break
    return {"documentary_complete": not reasons, "block_reasons": reasons,
            "independent_semantic_review_still_required": True,
            "accepted": False, "accepted_complete": False, "formal_graph_available": False}


def materialize_snapshots(db, sessions, asofs, source_hash, output):
    disclosures = []
    for row in db.execute("SELECT group_id,raw_CompanyCode,raw_ComCd,report_date,publication_date,available_date,complete_structure_only FROM disclosures"):
        gid, raw_company, comcd, report, publication, available, complete = row
        disclosures.append({"group_id": gid, "raw_CompanyCode": raw_company, "raw_ComCd": comcd,
                            "issuer_node": "candidate_ComCd:" + comcd, "report_date": report,
                            "publication_date": publication, "available_date": available,
                            "complete_structure_only": bool(complete)})
    reports = []
    manifest = []
    for asof in asofs:
        if asof not in sessions or not START <= asof <= CUTOFF:
            raise ValueError("As-of must be an actual observed market session within the frozen source scope")
        selected, blocked, observed_issuers = select_latest(disclosures, asof)
        edges = []
        ages, report_dates, availability_dates = [], Counter(), Counter()
        path = output / ("private_candidate_edges_" + asof + ".jsonl.gz")
        with atomic_file(path, compressed=True) as f:
            for issuer, group in sorted(selected.items()):
                ages.append(bisect_right(sessions, asof) - bisect_right(sessions, group["available_date"]))
                report_dates[group["report_date"]] += 1
                availability_dates[group["available_date"]] += 1
                rows = db.execute("SELECT " + ROW_SELECT + " FROM candidate_rows WHERE group_id=? ORDER BY source_row_position", (group["group_id"],))
                for row in rows:
                    rec = db_record(row)
                    edge = {"issuer_node": issuer, "holder_node": rec["holder_node"], "share": rec["share"],
                            "holder_attribute": rec["attribute"], "source_sha256": source_hash,
                            "source_row_position": rec["position"], "group_id": group["group_id"],
                            "raw_CompanyCode": group["raw_CompanyCode"], "raw_ComCd": group["raw_ComCd"],
                            "observed_Acode_NOT_certified_predicted_stock": rec["raw"]["A_StkCd"],
                            "report_date": group["report_date"], "publication_date": group["publication_date"],
                            "available_date": group["available_date"], "asof": asof,
                            "complete_structure_only": True, "accepted": False, "accepted_complete": False,
                            "raw": rec["raw"]}
                    f.write(encoded(edge) + "\n")
                    # Names/raw provenance stay in private file, not aggregate reports.
                    edges.append({k: edge[k] for k in ("issuer_node", "holder_node", "share", "holder_attribute", "accepted", "accepted_complete")})
        all_stats = graph_stats(edges)
        non_natural = graph_stats([e for e in edges if e["holder_attribute"] in (2, 3)])
        enterprise = graph_stats([e for e in edges if e["holder_attribute"] == 2])
        reports.append({"asof": asof, "observed_public_candidate_issuers": observed_issuers,
                        "selected_strict_structure_issuers_NOT_certified": len(selected),
                        "blocked_issuers_by_reason": blocked,
                        "coverage_of_observed_candidate_issuers": len(selected) / observed_issuers if observed_issuers else 0.,
                        "report_date_counts": dict(sorted(report_dates.items())),
                        "available_date_counts": dict(sorted(availability_dates.items())),
                        "availability_age_market_sessions_histogram": dict(sorted(Counter(ages).items())),
                        "all_holder_candidate_graph": all_stats,
                        "non_natural_attributes_2_or_3_candidate_graph_NOT_certified_institutions": non_natural,
                        "enterprise_attribute_2_candidate_graph_NOT_certified_institutions": enterprise,
                        "formal_graph_available": False})
        manifest.append({"file": path.name, "sha256": sha256(path), "rows": len(edges), "private": True})
        write_json(output / "checkpoint.json", {"stage": "snapshots", "last_completed_asof": asof,
                   "source_sha256": source_hash, "formal_graph_available": False})
    return reports, manifest


def run(args):
    os.umask(0o077)
    source, output = args.input.resolve(), args.output_dir.resolve()
    if output.is_relative_to(REPO) or any((p / ".git").exists() for p in (output, *output.parents)):
        raise ValueError("Edges/names/IDs and candidate outputs MUST stay outside Git")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(output, 0o700)
    with (output / ".run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.perf_counter()
        original_audit = json.loads(args.source_audit.read_text(encoding="utf-8"))
        if tuple(original_audit.get("raw_variables", [])) != RAW_FIELDS:
            raise ValueError("Audit registry raw76 variables changed")
        header_sets = [w["headers"] for w in original_audit["workbooks"]]
        if not header_sets or any(h != header_sets[0] for h in header_sets):
            raise ValueError("Original workbook headers are inconsistent")
        with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as f:
            headers = next(csv.reader(f))
        columns = source_columns(headers, header_sets[0])
        calendar = json.loads(args.calendar.read_text(encoding="utf-8"))
        sessions = calendar["sessions"]
        if not sessions or sessions != sorted(set(sessions)) or any(iso_date(s) != s for s in sessions):
            raise ValueError("Calendar must be unique sorted ISO observed market sessions")
        if sessions[0] > "2015-01-05" or sessions[-1] <= CUTOFF:
            raise ValueError("Calendar does not cover the source interval and next-session boundary")
        paths = [source, args.source_audit.resolve(), args.calendar.resolve(), Path(__file__).resolve(),
                 REPO / "scripts/prepare_resset.py", REPO / "project/scripts/point_in_time.py",
                 REPO / "project/scripts/audit_shareholder_disclosures.py",
                 REPO / "project/scripts/audit_shareholder_rank_duplicates.py",
                 REPO / "project/scripts/research_model.py"]
        if args.certificates:
            paths.append(args.certificates.resolve())
        before = {str(p): sha256(p) for p in paths}
        source_hash = before[str(source)]
        if source_hash != original_audit["processed_raw_csv"]["sha256"]:
            raise ValueError("Source SHA256 does not match original full-source audit")
        signature = {"fingerprints": before, "expected_rows": args.expected_rows, "asofs": list(args.asof),
                     "scope": [START, CUTOFF], "alias_mapping": columns, "schema_version": 1}
        database = output / "private_candidate_ledger.sqlite3"
        fresh = not database.exists()
        db = sqlite3.connect(database)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA cache_size=-65536")
            db.executescript(SCHEMA)
            old_signature = meta(db, "run_signature")
            if old_signature is not None and old_signature != signature:
                raise ValueError("Checkpoint inputs/code/config differ; refuse mixed-vintage restart")
            if not fresh and old_signature is None:
                raise ValueError("Existing ledger has no trusted restart signature")
            set_meta(db, "run_signature", signature)
            db.commit()
            write_json(output / "run_manifest.json", {"scope": "PRIVATE_CANDIDATES_ONLY", **signature,
                       "formal_graph_available": False, "accepted_edges": 0})
            write_json(output / "certificate_schema.json", CERTIFICATE_SCHEMA)
            parse_source(db, source, columns, sessions, source_hash, output, args.expected_rows, args.chunk_size)
            build_disclosures(db, sessions, output)
            certificate_reviews = []
            if args.certificates:
                submissions = json.loads(args.certificates.read_text(encoding="utf-8"))
                if not isinstance(submissions, list):
                    raise ValueError("Certificate input must be a JSON array")
                certificate_reviews = [review_certificate(db, s, source_hash, source, output) for s in submissions]
                write_json(output / "private_certificate_reviews.json", certificate_reviews)
            snapshots, artifacts = materialize_snapshots(db, sessions, args.asof, source_hash, output)
            zero = db.execute("SELECT COUNT(*) FROM candidate_rows WHERE accepted!=0 OR accepted_complete!=0").fetchone()[0]
            if zero:
                raise RuntimeError("Candidate ledger contains unauthorized approval")
            report = {"scope": "actual_full_source_CPU_parse_and_private_structural_bipartite_candidates_NOT_formal_graph",
                      "source_sha256": source_hash, "raw_original_variable_count": 76, "provenance_field_count": 2,
                      "source_row_position_definition": "one-based logical CSV data record, header excluded",
                      "publication_scope": [START, CUTOFF], "effective_publication": "next observed market session, never same-day or UpDt",
                      "candidate_group_key": ["raw_CompanyCode", "raw_ComCd", "EndDt", "InfoPubDt", "InfoSource"],
                      "issuer_namespace": "raw ComCd candidate; raw CompanyCode and observed Acode retained separately, no identity bridge acceptance",
                      "holder_namespace": "exact raw GDID candidates, missing GDID unique private source-row unknowns; no name merges",
                      "share_scale": "PctTotShr unchanged fraction 0..1; NEVER divided by 100; incompatible bases blocked",
                      "parse_counts": meta(db, "parse_counts"), "group_counts": meta(db, "group_counts"),
                      "snapshot_selection": "latest observable report date first, then public version; all rows replace, ambiguous/latest nonstrict blocked without stale fallback",
                      "snapshots": snapshots, "private_snapshot_artifacts": artifacts,
                      "unavailable_requested_periods": [{"period": "2024-year-end", "reason": "source research cutoff 2024-07-24; no fabricated end-2024 snapshot"}],
                      "certificate_submissions": len(certificate_reviews),
                      "documentary_complete_submissions_NOT_accepted": sum(r["documentary_complete"] for r in certificate_reviews),
                      "certificate_authority": "review only, independent semantic/issuer/entity/version acceptance still unavailable",
                      "accepted_edges": 0, "accepted_complete_groups": 0, "formal_graph_available": False,
                      "input_and_code_sha256": before, "source_unchanged": None,
                      "elapsed_seconds_this_invocation": round(time.perf_counter() - started, 3)}
            db.commit()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            db.close()
        after = {str(p): sha256(p) for p in paths}
        if after != before:
            raise RuntimeError("Source/calendar/code changed during run; results not finalized")
        report["source_unchanged"] = True
        report["private_ledger_sha256"] = sha256(database)
        write_json(output / "aggregate_graph_stats.json", report)
        write_json(output / "checkpoint.json", {"stage": "complete", "source_sha256": source_hash,
                   "source_row_position": report["parse_counts"]["source_rows"], "formal_graph_available": False})
        print(encoded({"output": str(output), "source_rows": report["parse_counts"]["source_rows"],
                       "candidate_rows": report["parse_counts"]["candidate_rows_publication_in_scope"],
                       "groups": report["group_counts"]["candidate_disclosures"], "snapshot_dates": list(args.asof),
                       "accepted_edges": 0, "formal_graph_available": False, "source_unchanged": True}))
        return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=SOURCE_DIR / "shareholders_all_raw_fields.csv.gz")
    p.add_argument("--source-audit", type=Path, default=SOURCE_DIR / "audit_report.json")
    p.add_argument("--calendar", type=Path, default=DEFAULT_CALENDAR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--expected-rows", type=int, default=3607689)
    p.add_argument("--asof", nargs="+", default=list(ASOFS))
    p.add_argument("--chunk-size", type=int, default=20000)
    p.add_argument("--certificates", type=Path, help="Optional private review-only JSON array; NEVER auto-approves")
    return p


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.chunk_size < 1 or arguments.expected_rows < 1:
        raise SystemExit("Positive chunk-size and expected-rows are required")
    run(arguments)
