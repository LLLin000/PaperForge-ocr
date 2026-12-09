"""Resumable Set-of-Mark VLM Teacher Distillation Runner (strictly read-only on OCR vault).

Reads `GEMINI_API_KEY` from environment (never writes API keys to disk).
Annotates complex multi-panel figure pages from `som_distillation_split.json`
using neutral raw-only numbered bounding boxes (zero V3 bias) and appends verified
JSONL labels to `som_teacher_labels.jsonl`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_ML_DIR = Path(__file__).resolve().parents[1]
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from common import (  # noqa: E402
    add_common_data_args,
    build_pdf_map,
    render_page_rgb,
    require_dir,
    resolve_pdf_path,
)

PROMPT = """You are an expert scientific document layout annotator.
Look at the attached academic paper page image with numbered bounding boxes (#id).
Red boxes are raw visual regions (figures/charts/images/tables); blue boxes are raw text/caption/formula/heading regions.
Return ONLY valid JSON (no markdown fences) with this exact schema:
{
  "figures": [
    {
      "figure_idx": 1,
      "asset_ids": [int, ...],
      "inner_text_ids": [int, ...],
      "caption_ids": [int, ...]
    }
  ],
  "tables": [
    {
      "table_idx": 1,
      "asset_ids": [int, ...],
      "caption_ids": [int, ...]
    }
  ],
  "body_or_formula_ids": [int, ...],
  "notes": "brief 1-sentence visual justification"
}
Rules:
- Group all sub-panels (A, B, C...) that belong to the same figure into ONE figure object's asset_ids. If there are 2 separate figures on the page (e.g., Fig 2 and Fig 3), output 2 separate figure objects.
- Put axis labels, panel letters (A/B/C), chart legends, scale labels, and text visually INSIDE or ATTACHED to a figure into that figure's inner_text_ids.
- Put figure captions (including split continuation blocks of the same caption) into that figure's caption_ids. If a figure's caption is on another page, leave caption_ids as [].
- NEVER put normal article body paragraphs, section headings, or equations from another column into inner_text_ids; put them in body_or_formula_ids.
- Every block id from the provided list should appear in exactly one place (figure asset/inner/caption, table asset/caption, or body_or_formula_ids).
"""


def make_unbiased_som_jpeg(
    ocr_root: Path,
    paper_key: str,
    page_num: int,
    pdf_path: Path,
    *,
    source: str = "raw",
) -> tuple[str, list[dict[str, Any]]]:
    """Render a 125 DPI Set-of-Mark JPEG with unbiased raw block IDs."""
    from PIL import Image, ImageDraw, ImageFont

    if source == "structured":
        src_path = ocr_root / paper_key / "structure" / "blocks.structured.jsonl"
    else:
        src_path = ocr_root / paper_key / "canonical" / "blocks.raw.jsonl"
    blocks = [
        json.loads(line)
        for line in src_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if source == "structured":
        pblocks = [
            b
            for b in blocks
            if int(b.get("page") or 0) == page_num
            and b.get("role") not in ("noise", "frontmatter_noise", "reference_item")
        ]
    else:
        pblocks = [b for b in blocks if int(b.get("page") or 0) == page_num]

    try:
        arr = render_page_rgb(pdf_path, page_num, dpi=125.0)
    except Exception:
        return "", []
    img = Image.fromarray(arr)

    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    manifest: list[dict[str, Any]] = []
    w_img, h_img = img.width, img.height
    for b in pblocks:
        bb = b.get("bbox")
        pw, ph = float(b.get("page_width") or 0), float(b.get("page_height") or 0)
        if not (isinstance(bb, list) and len(bb) == 4 and pw > 0 and ph > 0):
            continue
        x0, y0 = int(bb[0] / pw * w_img), int(bb[1] / ph * h_img)
        x1, y1 = int(bb[2] / pw * w_img), int(bb[3] / ph * h_img)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        bid = b.get("block_id")
        if bid is None:
            continue
        rl = str(b.get("raw_label") or "")
        col = (220, 38, 38) if rl in ("image", "figure", "chart", "table") else (37, 99, 235)
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tag = f"#{bid}"
        draw.rectangle([x0, max(0, y0 - 15), min(w_img, x0 + len(tag) * 8 + 6), max(15, y0)], fill=col)
        draw.text((x0 + 3, max(0, y0 - 14)), tag, fill=(255, 255, 255), font=font)
        manifest.append(
            {
                "id": bid,
                "raw_label": rl,
                "bbox_norm": [
                    round(bb[0] / pw, 3),
                    round(bb[1] / ph, 3),
                    round(bb[2] / pw, 3),
                    round(bb[3] / ph, 3),
                ],
                "text": (b.get("text") or "")[:120],
            }
        )

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii"), manifest


def call_gemini(
    api_key: str,
    model: str,
    b64_jpeg: str,
    manifest: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    """Call Gemini generateContent endpoint with structured JSON response."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": PROMPT + "\nBlocks:\n" + json.dumps(manifest, ensure_ascii=False)},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_jpeg}},
                ],
            }
        ],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    for attempt in range(4):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                res = json.loads(r.read().decode("utf-8"))
            txt = res["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(txt)
            return parsed, "ok"
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")
            if e.code == 429:
                if "PerDay" in body or "quota" in body.lower():
                    if attempt < 2:
                        time.sleep(15 * (attempt + 1))
                        continue
                    return None, f"quota_429:{body[:160]}"
                time.sleep(10 * (attempt + 1))
                continue
            if e.code in (500, 502, 503, 504):
                time.sleep(6 * (attempt + 1))
                continue
            return None, f"http_{e.code}:{body[:160]}"
        except Exception as exc:
            if attempt < 2:
                time.sleep(5)
                continue
            return None, f"err:{exc}"
    return None, "retries_exhausted"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run resumable Set-of-Mark VLM teacher distillation on split pages."
    )
    add_common_data_args(parser, include_pdf_root=True, include_db=True)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Input SoM split JSON (default: <data-dir>/som_distillation_split.json).",
    )
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=None,
        help="Output teacher labels JSONL (default: <data-dir>/som_teacher_labels.jsonl).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_TEACHER_MODEL", "gemini-3.5-flash-lite"),
        help="Primary Gemini model ID (env: GEMINI_TEACHER_MODEL).",
    )
    parser.add_argument(
        "--fallback-models",
        default=os.environ.get("GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.1-flash-lite-preview"),
        help="Comma-separated fallback models on quota exhaustion (env: GEMINI_FALLBACK_MODELS).",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=int(os.environ.get("SOM_MAX_TRAIN", "200")),
        help="Maximum train split pages to annotate (env: SOM_MAX_TRAIN).",
    )
    parser.add_argument(
        "--max-eval",
        type=int,
        default=int(os.environ.get("SOM_MAX_EVAL", "100")),
        help="Maximum eval split pages to annotate (env: SOM_MAX_EVAL).",
    )
    parser.add_argument(
        "--pace-sec",
        type=float,
        default=float(os.environ.get("SOM_PACE_SEC", "2.0")),
        help="Delay in seconds between API calls (env: SOM_PACE_SEC).",
    )
    parser.add_argument(
        "--source",
        choices=("raw", "structured"),
        default="raw",
        help="Block source for SoM overlay: 'raw' (canonical/blocks.raw.jsonl, unbiased) or 'structured'.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GEMINI_API_KEY env var not set.", file=sys.stderr)
        sys.exit(2)

    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    split_json = args.split_file or (args.data_dir / "som_distillation_split.json")
    out_jsonl = args.out_jsonl or (args.data_dir / "som_teacher_labels.jsonl")
    if not split_json.is_file():
        raise FileNotFoundError(f"Split file not found: {split_json}")

    active_model = args.model
    fallback_models = [m.strip() for m in args.fallback_models.split(",") if m.strip()]

    split = json.loads(split_json.read_text(encoding="utf-8"))
    pdf_map = build_pdf_map(args.db_path)

    done: set[tuple[str, int]] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["key"], int(r["page"])))

    eval_items = [{**r, "split": "eval"} for r in split["eval"][: args.max_eval]]
    train_items = [{**r, "split": "train"} for r in split["train"][: args.max_train]]

    queue: list[dict[str, Any]] = []
    ti = ei = 0
    while ti < len(train_items) or ei < len(eval_items):
        if ei < len(eval_items):
            queue.append(eval_items[ei])
            ei += 1
        if ti < len(train_items):
            queue.append(train_items[ti])
            ti += 1

    print(
        f"Teacher={active_model} | Queue={len(queue)} pages "
        f"(train={len(train_items)}, eval={len(eval_items)}) | already_done={len(done)}",
        flush=True,
    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    consecutive_quota = 0
    with open(out_jsonl, "a", encoding="utf-8") as out_fh:
        for idx, item in enumerate(queue, 1):
            k, pg = item["key"], int(item["page"])
            if (k, pg) in done:
                continue
            pdf_p = resolve_pdf_path(
                k,
                ocr_root,
                pdf_root=args.pdf_root,
                vault_dir=args.vault_dir,
                db_map=pdf_map,
            )
            if not pdf_p:
                print(f"  [{idx}/{len(queue)}] SKIP {k} p{pg}: pdf not found", flush=True)
                continue
            b64, manifest = make_unbiased_som_jpeg(ocr_root, k, pg, pdf_p, source=args.source)
            if not b64 or len(manifest) < 2:
                continue
            t0 = time.perf_counter()
            parsed, status = call_gemini(api_key, active_model, b64, manifest)
            dt = time.perf_counter() - t0
            if parsed is None:
                print(f"  [{idx}/{len(queue)}] FAIL {k} p{pg} ({item['split']}): {status}", flush=True)
                if "quota_429" in status:
                    consecutive_quota += 1
                    if consecutive_quota >= 2:
                        if fallback_models:
                            next_m = fallback_models.pop(0)
                            print(f"Quota reached on {active_model}; switching Teacher to {next_m}!", flush=True)
                            active_model = next_m
                            consecutive_quota = 0
                            parsed2, status2 = call_gemini(api_key, active_model, b64, manifest)
                            if parsed2 is not None:
                                parsed = parsed2
                            else:
                                print(f"  [{idx}/{len(queue)}] FAIL_FB {k} p{pg}: {status2}", flush=True)
                                continue
                        else:
                            print("All teacher quotas reached; stopping cleanly.", flush=True)
                            break
                if parsed is None:
                    continue
            consecutive_quota = 0
            valid_ids = {m["id"] for m in manifest}
            rec = {
                "key": k,
                "page": pg,
                "split": item["split"],
                "journal": item["journal"],
                "stratum": item["stratum"],
                "teacher_model": active_model,
                "block_ids": sorted(valid_ids, key=lambda x: str(x)),
                "teacher": parsed,
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
            done.add((k, pg))
            ok_count += 1
            n_fig = len(parsed.get("figures") or [])
            print(
                f"  [{idx}/{len(queue)}] OK {k} p{pg} ({item['split']}/{item['stratum']}) "
                f"-> figs={n_fig}, blks={len(manifest)} ({dt:.1f}s) | total_saved={len(done)}",
                flush=True,
            )
            time.sleep(args.pace_sec)

    print(f"Finished batch: newly_annotated={ok_count}, total_saved={len(done)} -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
