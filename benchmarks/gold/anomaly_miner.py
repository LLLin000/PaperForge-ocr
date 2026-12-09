"""Zero-API Anomaly Miner for discovering subtle structural OCR failures.

Scans PaperForge-ocr bundles or a vault OCR directory to surface candidate
pages exhibiting:
  - P0: Swallowed headings / cross-page block_id collisions
  - P0: Multiple numbered figure captions collapsed into fewer figures
  - P1: High-length prose blocks swallowed as figure_inner_text / _object_consumed
  - P1: Low page text retention vs canonical/blocks.raw.jsonl
  - P2: Unmatched figure legends / unmatched table captions / cross-column jumps
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from gold.anti_swallow import audit_structured_payload_anti_swallow  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def scan_bundle_anomalies(
    bundle_dir: Path,
    *,
    paper_key: str | None = None,
    long_inner_text_chars: int = 80,
) -> list[dict[str, Any]]:
    """Scan one bundle directory and return prioritized page-level anomaly candidates."""
    key = paper_key or bundle_dir.name
    root = bundle_dir / ".pfocr-bundle" if (bundle_dir / ".pfocr-bundle").is_dir() else bundle_dir
    blocks = _read_jsonl(root / "derived" / "blocks.structured.jsonl")
    if not blocks:
        blocks = _read_jsonl(bundle_dir / "structure" / "blocks.structured.jsonl")
    raw_blocks = _read_jsonl(bundle_dir / "canonical" / "blocks.raw.jsonl")
    if not raw_blocks:
        raw_blocks = _read_jsonl(root / "canonical" / "blocks.raw.jsonl")

    fig_p = root / "derived" / "figure_inventory.json"
    if not fig_p.is_file():
        fig_p = bundle_dir / "structure" / "figure_inventory.json"
    tbl_p = root / "derived" / "table_inventory.json"
    if not tbl_p.is_file():
        tbl_p = bundle_dir / "structure" / "table_inventory.json"
    rmap_p = root / "exports" / "render-map.json"
    if not rmap_p.is_file():
        rmap_p = bundle_dir / "render" / "render-map.json"

    fig_inv = json.loads(fig_p.read_text(encoding="utf-8")) if fig_p.is_file() else {}
    tbl_inv = json.loads(tbl_p.read_text(encoding="utf-8")) if tbl_p.is_file() else {}
    rmap = json.loads(rmap_p.read_text(encoding="utf-8")) if rmap_p.is_file() else {}

    emitted_keys = {
        (int(eb.get("page") or 0), str(eb.get("block_id") or ""))
        for eb in (rmap.get("emitted_blocks") or ())
        if isinstance(eb, Mapping) and eb.get("block_id") is not None
    }
    if not emitted_keys:
        emitted_keys = {
            (int(b.get("page") or 0), str(b.get("block_id") or ""))
            for b in blocks
            if b.get("render_default", True) and not b.get("_object_consumed")
        }

    gate = audit_structured_payload_anti_swallow(
        blocks=blocks,
        raw_blocks=raw_blocks,
        fig_inv=fig_inv,
        tbl_inv=tbl_inv,
        emitted_keys=emitted_keys,
        paper_id=key,
    )

    page_reasons: dict[int, list[dict[str, Any]]] = defaultdict(list)
    failures = gate["failures"]

    for item in failures["swallowed_headings"]:
        page_reasons[int(item["page"])].append({"severity": "P0", "type": "swallowed_heading", "detail": item})
    for item in failures["cross_page_collisions"]:
        page_reasons[int(item["page"])].append({"severity": "P0", "type": "cross_page_id_collision", "detail": item})
    for item in failures["caption_collapses"]:
        page_reasons[int(item["page"])].append({"severity": "P0", "type": "multi_caption_figure_collapse", "detail": item})
    for item in failures["silent_object_drops"]:
        page_reasons[int(item["page"])].append({"severity": "P0", "type": "silent_object_drop", "detail": item})
    for item in failures["low_retention_pages"]:
        page_reasons[int(item["page"])].append({"severity": "P1", "type": "low_page_retention", "detail": item})

    for b in blocks:
        pg = int(b.get("page") or 0)
        text = str(b.get("text") or "")
        tlen = len(text.strip())
        if str(b.get("role") or "") == "figure_inner_text" and tlen >= long_inner_text_chars:
            page_reasons[pg].append(
                {
                    "severity": "P1",
                    "type": "long_inner_text_swallow_candidate",
                    "detail": {
                        "block_id": str(b.get("block_id") or ""),
                        "text_len": tlen,
                        "text_preview": text[:100],
                    },
                }
            )

    for u in fig_inv.get("unmatched_legends") or ():
        if isinstance(u, Mapping):
            page_reasons[int(u.get("page") or 0)].append(
                {"severity": "P2", "type": "unmatched_figure_legend", "detail": {"block_id": str(u.get("block_id") or "")}}
            )
    for u in tbl_inv.get("unmatched_captions") or ():
        if isinstance(u, Mapping):
            page_reasons[int(u.get("page") or 0)].append(
                {"severity": "P2", "type": "unmatched_table_caption", "detail": {"block_id": str(u.get("block_id") or "")}}
            )

    sev_rank = {"P0": 0, "P1": 1, "P2": 2}
    candidates: list[dict[str, Any]] = []
    for pg, reasons in sorted(page_reasons.items()):
        top_sev = min((r["severity"] for r in reasons), key=lambda s: sev_rank.get(s, 9))
        candidates.append(
            {
                "key": key,
                "page": pg,
                "top_severity": top_sev,
                "reason": reasons[0]["type"],
                "anomaly_count": len(reasons),
                "anomalies": reasons,
            }
        )
    return candidates


def mine_anomalies_across_dir(
    root_dir: Path,
    *,
    keys: Sequence[str] | None = None,
    limit_papers: int = 200,
) -> dict[str, Any]:
    """Scan up to ``limit_papers`` bundles under ``root_dir`` and return sorted anomalies."""
    key_set = set(keys) if keys else None
    all_candidates: list[dict[str, Any]] = []
    scanned = 0

    for pdir in sorted(root_dir.iterdir()):
        if not pdir.is_dir():
            continue
        if key_set is not None and pdir.name not in key_set:
            continue
        scanned += 1
        all_candidates.extend(scan_bundle_anomalies(pdir, paper_key=pdir.name))
        if scanned >= limit_papers:
            break

    sev_rank = {"P0": 0, "P1": 1, "P2": 2}
    all_candidates.sort(key=lambda c: (sev_rank.get(c["top_severity"], 9), -c["anomaly_count"], c["key"], c["page"]))
    type_counts: Counter[str] = Counter()
    sev_counts: Counter[str] = Counter()
    for c in all_candidates:
        sev_counts[c["top_severity"]] += 1
        for a in c["anomalies"]:
            type_counts[a["type"]] += 1

    return {
        "papers_scanned": scanned,
        "anomalous_pages_found": len(all_candidates),
        "severity_counts": dict(sev_counts),
        "type_counts": dict(type_counts),
        "candidates": all_candidates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-API Anomaly Miner for PaperForge-ocr bundles.")
    parser.add_argument(
        "--bundles-dir",
        type=Path,
        default=Path(os.environ["PFOCR_VAULT_OCR_DIR"]) if os.environ.get("PFOCR_VAULT_OCR_DIR") else None,
    )
    parser.add_argument("--limit-papers", type=int, default=150)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.bundles_dir is None or not args.bundles_dir.is_dir():
        print("Skipped: --bundles-dir (or PFOCR_VAULT_OCR_DIR) is required.", file=sys.stderr)
        return 0

    report = mine_anomalies_across_dir(args.bundles_dir, limit_papers=args.limit_papers)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Scanned {report['papers_scanned']} bundles -> {report['anomalous_pages_found']} anomalous pages "
        f"(severities={report['severity_counts']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
