"""Phase 2 A/B benchmark: v2 ML-First (layout + semantics + uncaged arbiter) vs v1 baseline."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from paperforge_ocr.arbiter import create_ocr_arbiter  # noqa: E402
from paperforge_ocr.layout import order_document_blocks  # noqa: E402
from paperforge_ocr.providers import PreParsedProvider  # noqa: E402
from paperforge_ocr.semantics import (  # noqa: E402
    assign_seed_roles,
    post_match_normalize,
    pre_match_normalize,
)

FULL_PAYLOAD_KEYS = ("37LK5T97", "5MAW65YD", "8CCATQE3", "DWQQK2YB", "PJBMGVTF", "VAMSAZMG")
EXPECTATION_KEYS = ("6FGDBFQN", "CAQNW9Q2", "DWQQK2YB", "K7R8PEKW")


def _default_fixtures_dir() -> Path | None:
    sibling = (
        REPO_ROOT.parent.parent
        / "Med"
        / "Research"
        / "99_System"
        / "LiteraturePipeline"
        / "github-release"
        / "tests"
        / "fixtures"
        / "ocr_real_papers"
    )
    return sibling if sibling.is_dir() else None


def _raw_doc_to_dicts(payload_path: Path, doc_id: str) -> tuple[list[dict[str, Any]], int]:
    doc = PreParsedProvider().parse_document(payload_path, doc_id=doc_id)
    rows: list[dict[str, Any]] = []
    for rp in doc.pages:
        for blk in rp.blocks:
            rb = blk.raw_bbox or blk.bbox.denormalize("provider", rp.width, rp.height)
            rows.append(
                {
                    "block_id": blk.block_id,
                    "page": blk.page,
                    "raw_label": blk.raw_label,
                    "raw_order": blk.raw_order,
                    "text": blk.text,
                    "bbox": rb.to_list(),
                    "page_width": rp.width,
                    "page_height": rp.height,
                }
            )
    return rows, len(doc.pages)


def _trace_to_input_dicts(trace_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    with trace_path.open("r", encoding="utf-8-sig") as fh:
        trace_rows = list(csv.DictReader(fh))
    inputs: list[dict[str, Any]] = []
    max_pg = 1
    for r in trace_rows:
        pg = int(r.get("page") or 1)
        max_pg = max(max_pg, pg)
        bb = ast.literal_eval(r["bbox"]) if r.get("bbox") else [0, 0, 0, 0]
        inputs.append(
            {
                "block_id": f"p{pg}_b{r['block_id']}",
                "page": pg,
                "raw_label": r.get("raw_label", "text"),
                "text": r.get("content_preview", ""),
                "bbox": [float(x) for x in bb[:4]],
                "page_width": 1200.0,
                "page_height": 1600.0,
            }
        )
    return inputs, trace_rows, max_pg


def _zone_equiv(v2_zone: str, expected_zone: str) -> bool:
    mapping = {
        "FRONTMATTER": {"frontmatter_zone", "frontmatter_side_zone"},
        "ABSTRACT": {"body_zone", "abstract_zone"},
        "BODY": {"body_zone"},
        "REFERENCES": {"reference_zone"},
        "BACKMATTER": {"post_reference_backmatter_zone", "tail_nonref_hold_zone", "body_zone"},
    }
    return expected_zone in mapping.get(v2_zone, set()) or v2_zone.lower() == expected_zone.lower()


def _role_equiv(actual: str, expected: str) -> bool:
    if actual == expected:
        return True
    # Stage-boundary equivalents before Phase 3 object association runs
    if expected == "figure_caption_candidate" and actual in {"figure_caption", "figure_caption_candidate"}:
        return True
    if expected == "table_caption_candidate" and actual in {"table_caption", "table_caption_candidate"}:
        return True
    if expected == "frontmatter_support" and actual in {"frontmatter_noise", "body_paragraph", "footnote"}:
        return True
    return False


def _eval_expectations(
    rows: list[dict[str, Any]],
    exp_path: Path,
    *,
    is_v1_trace: bool = False,
) -> tuple[int, int, list[str]]:
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    by_page: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        pg = int(r.get("page") or 0)
        by_page.setdefault(pg, []).append(r)

    passed = 0
    total = 0
    misses: list[str] = []
    for pg_str, pdata in (exp.get("pages") or {}).items():
        pg = int(pg_str)
        pblocks = by_page.get(pg, [])
        for a in pdata.get("assertions") or []:
            needle = a.get("text_equals") or a.get("text_contains")
            if not needle:
                continue
            total += 1
            hit = None
            for b in pblocks:
                txt = str(b.get("content_preview" if is_v1_trace else "text") or "")
                if needle.lower() in txt.lower():
                    hit = b
                    break
            if hit is None:
                misses.append(f"p{pg}: missing '{needle[:35]}'")
                continue
            role = str(hit.get("role") or "")
            zone = str(hit.get("zone") or "")
            ok = True
            if "expected_role" in a and not _role_equiv(role, a["expected_role"]):
                ok = False
            if "expected_role_any_of" in a and role not in a["expected_role_any_of"] and not any(
                _role_equiv(role, er) for er in a["expected_role_any_of"]
            ):
                ok = False
            if "expected_zone" in a:
                if is_v1_trace:
                    if zone != a["expected_zone"]:
                        ok = False
                elif not _zone_equiv(zone, a["expected_zone"]):
                    ok = False
            if ok:
                passed += 1
            else:
                misses.append(f"p{pg}: '{needle[:30]}' got role={role} zone={zone} vs {a.get('expected_role') or a.get('expected_role_any_of')}")
    return passed, total, misses


def run_benchmark(fixtures_dir: Path) -> dict[str, Any]:
    payload_results: list[dict[str, Any]] = []
    for key in FULL_PAYLOAD_KEYS:
        ppath = fixtures_dir / key / "ocr_payload.json"
        if not ppath.is_file():
            continue
        raw_rows, n_pages = _raw_doc_to_dicts(ppath, key)

        t_ord0 = time.perf_counter()
        ordered_rows, _ = order_document_blocks(raw_rows)
        ord_ms = (time.perf_counter() - t_ord0) * 1000.0

        seeded = assign_seed_roles(ordered_rows)

        # Arm A: Caged (legacy 4-slice restriction)
        arb_a = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
        rows_a, ds_a = pre_match_normalize(seeded)
        decs_a = arb_a.arbitrate_roles(rows_a, uncaged=False)
        rows_a, _ = post_match_normalize(rows_a, None, None, document_structure=ds_a)

        # Arm B: Uncaged ML-First
        arb_b = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
        t_ml0 = time.perf_counter()
        rows_b, ds_b = pre_match_normalize(seeded, arbiter=arb_b)
        decs_b = arb_b.arbitrate_roles(rows_b, uncaged=True)
        rows_b, _ = post_match_normalize(rows_b, None, None, document_structure=ds_b)
        ml_ms = (time.perf_counter() - t_ml0) * 1000.0

        unk_a = sum(1 for r in rows_a if r.get("role") == "unknown_structural")
        unk_b = sum(1 for r in rows_b if r.get("role") == "unknown_structural")
        payload_results.append(
            {
                "key": key,
                "pages": n_pages,
                "blocks": len(raw_rows),
                "order_ms_per_pg": round(ord_ms / max(1, n_pages), 4),
                "ml_ms_per_pg": round(ml_ms / max(1, n_pages), 4),
                "caged_decisions": len(decs_a),
                "uncaged_decisions": len(decs_b),
                "unknown_caged": unk_a,
                "unknown_uncaged": unk_b,
            }
        )

    expectation_results: list[dict[str, Any]] = []
    for key in EXPECTATION_KEYS:
        exp_path = fixtures_dir / key / "expectations.json"
        trace_path = fixtures_dir / key / "block_trace.csv"
        if not exp_path.is_file() or not trace_path.is_file():
            continue
        inputs, trace_rows, n_pages = _trace_to_input_dicts(trace_path)
        v1_pass, v1_tot, _ = _eval_expectations(trace_rows, exp_path, is_v1_trace=True)

        # Prefer full ocr_payload.json if available for v2
        payload_path = fixtures_dir / key / "ocr_payload.json"
        if payload_path.is_file():
            inputs, n_pages = _raw_doc_to_dicts(payload_path, key)

        ordered, _ = order_document_blocks(inputs)
        seeded = assign_seed_roles(ordered)
        arb = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
        v2_rows, ds = pre_match_normalize(seeded, arbiter=arb)
        v2_rows, _ = post_match_normalize(v2_rows, None, None, document_structure=ds, arbiter=arb)
        v2_pass, v2_tot, misses = _eval_expectations(v2_rows, exp_path, is_v1_trace=False)

        expectation_results.append(
            {
                "key": key,
                "pages": n_pages,
                "v1_passed": v1_pass,
                "v1_total": v1_tot,
                "v2_passed": v2_pass,
                "v2_total": v2_tot,
                "sample_misses": misses[:3],
            }
        )

    return {"payloads": payload_results, "expectations": expectation_results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 A/B benchmark")
    parser.add_argument("--fixtures-dir", type=Path, default=_default_fixtures_dir())
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.fixtures_dir is None or not args.fixtures_dir.is_dir():
        print("Fixtures directory not found; pass --fixtures-dir.", file=sys.stderr)
        return 1

    report = run_benchmark(args.fixtures_dir)
    print("=== Phase 2 Full Payload Benchmark (6 papers) ===")
    for r in report["payloads"]:
        print(
            f"  {r['key']:8s} | {r['pages']:2d}p {r['blocks']:3d}b | "
            f"order={r['order_ms_per_pg']:.3f} ms/pg | ml_norm={r['ml_ms_per_pg']:.3f} ms/pg | "
            f"decs(caged={r['caged_decisions']} vs uncaged={r['uncaged_decisions']}) | "
            f"unknown(caged={r['unknown_caged']} vs uncaged={r['unknown_uncaged']})"
        )
    print("\n=== Phase 2 Expectations A/B Check ===")
    for e in report["expectations"]:
        print(
            f"  {e['key']:8s} | {e['pages']:2d}p | "
            f"v1_baseline={e['v1_passed']}/{e['v1_total']} | "
            f"v2_phase2={e['v2_passed']}/{e['v2_total']}"
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
