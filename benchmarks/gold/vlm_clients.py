"""Heterogeneous VLM clients for Dual-Check Structural Gold Annotation.

Supports:
  - Gemini (`GEMINI_API_KEY`, default `gemini-3.5-flash-lite`)
  - SiliconFlow VL (`SILICONFLOW_API_KEY`, default `Qwen/Qwen3-VL-32B-Instruct`)

Keys are read strictly from environment variables and NEVER persisted to disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

STRUCTURAL_GOLD_PROMPT = """You are an expert scientific document layout & structure annotator.
You are given TWO images of the same academic paper page:
1. Clean original PDF page (for unobstructed font size, bold/italic headings, captions, borders).
2. Set-of-Mark overlay with numbered raw OCR bounding boxes (#id). Red boxes are raw visual regions; blue boxes are raw text/heading/caption/formula/other regions.

Classify EVERY block id in the provided Blocks JSON list and reconstruct all figures and tables.
Return ONLY valid JSON (no markdown fences) with this exact schema:
{
  "paper_title_ids": ["string"],
  "frontmatter_meta_ids": ["string"],
  "headings": [
    {"id": "string", "level": "H1|H2|H3|abstract_heading"}
  ],
  "figures": [
    {
      "figure_idx": 1,
      "asset_ids": ["string"],
      "inner_text_ids": ["string"],
      "caption_ids": ["string"]
    }
  ],
  "tables": [
    {
      "table_idx": 1,
      "asset_ids": ["string"],
      "caption_ids": ["string"]
    }
  ],
  "body_or_formula_ids": ["string"],
  "reference_ids": ["string"],
  "chrome_noise_ids": ["string"],
  "callout_box_ids": ["string"],
  "other_ids": ["string"],
  "uncertain_ids": ["string"],
  "notes": "brief 1-sentence justification"
}
Strict rules:
- Use string IDs matching the `id` field in Blocks exactly.
- Every block id from Blocks MUST appear in EXACTLY ONE field (`paper_title_ids`, `frontmatter_meta_ids`, `headings`, `figures` asset/inner/caption, `tables` asset/caption, `body_or_formula_ids`, `reference_ids`, `chrome_noise_ids`, `callout_box_ids`, `other_ids`, or `uncertain_ids`).
- `paper_title_ids`: ONLY the main paper title (and bilingual secondary title if present on page 1 / post-cover title page). NEVER put running page headers, article-type kickers (`Original Article`, `Review`), section headings (`Key Points`, `Introduction`, `ARTICLE INFO`), or author lists here.
- `frontmatter_meta_ids`: Frontmatter metadata blocks ONLY (page 1 or page 2 after a cover page): author names, affiliations, correspondence/emails, ORCID/DOI/classification codes, article-type labels (`Review`, `Original Investigation`, `Original Article`), metadata panel sub-headers (`ARTICLE INFO`, `History`, `Keywords`), `Article history` / received-accepted dates, `Keywords` / `【关键词】`, and copyright/open-access banners. Do NOT put end-of-article backmatter sections (`Funding`, `Acknowledgments`, `Author Contributions`, `Conflicts of Interest`, `Ethics`, `Data Availability`, `Supplementary Material`) or highlight/key-points summary boxes here.
- `headings`: Section titles (`1. Introduction`, `Materials and Methods`, `Results`, `Discussion`, `Abstract`, `S U M M A R Y`, `References`) and end-of-article backmatter headings (`Acknowledgments`, `Funding`, `Conflicts of Interest`, `Author Contributions`). NEVER put running page headers, `Table N` caption labels, `ARTICLE INFO`, or callout-box titles (`Highlights`, `Key Points`, `Research in Context`) into `headings` or `paper_title_ids`.
- Separate figures (e.g. Fig. 1 and Fig. 2 side-by-side in two columns with distinct captions) MUST be separate objects in `figures`, NOT merged.
- Sub-panels (A, B, C...) sharing one figure caption belong in ONE figure object's `asset_ids`.
- Only axis labels, panel letters (A/B/C), legends, and scale bars visually inside/attached to a figure go into `inner_text_ids`. NEVER put body paragraphs or headings into `inner_text_ids`.
- `body_or_formula_ids`: Regular body prose, abstract prose (`S U M M A R Y`), display/boxed equations and equation numbers `(1)`, `(2)`, and end-of-article backmatter prose. NEVER mark boxed mathematical/statistical equations or worked examples as `figure_asset`.
- `reference_ids`: ALL numbered or unnumbered bibliography / reference list entries (e.g. `1. Author...`, `16. Luyten FP...`). Do NOT put reference entries in `body_or_formula_ids`.
- `chrome_noise_ids`: Running page headers, footers, page numbers, journal logos/stamps (`header_image`, `footer_image`), CrossMark / `Check for updates` badges, QR codes/banners, and vertical/margin submission watermarks.
- `callout_box_ids`: ALL blocks (headings, sub-headings, questions, bullet points, and summary prose) belonging to standalone highlight / callout / summary / boxed panels — whether visually bordered OR unbordered: `Highlights`, `Key Points` (`Question` / `Findings` / `Meaning`), `Research in Context` (`Evidence before this study` / `Added value` / `Implications`), `In Brief`, `Lay Summary`, `Clinical Perspective`, `What is already known` / `What this paper adds`, `Box 1` / `Box 2`..., `Editor's Note`. Do NOT put these blocks in `frontmatter_meta_ids`, `headings`, or `body_or_formula_ids`.
- `other_ids`: Non-callout special blocks only: graphical abstract images/captions, author-bio blocks, algorithms/pseudocode, or standalone supplementary links.
- If a block's role is genuinely ambiguous, put it in `uncertain_ids` rather than guessing.
"""

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON object from model output, tolerating optional markdown code fences."""
    txt = (raw_text or "").strip()
    if not txt:
        raise ValueError("Empty model response")
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    m = _JSON_FENCE_RE.search(txt)
    if m:
        parsed = json.loads(m.group(1))
        if isinstance(parsed, dict):
            return parsed
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(txt[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not extract JSON object from response: {txt[:160]}")


def build_structural_prompt(manifest: list[dict[str, Any]]) -> tuple[str, str]:
    prompt_text = STRUCTURAL_GOLD_PROMPT + "\nBlocks:\n" + json.dumps(manifest, ensure_ascii=False)
    digest = "sha256:" + hashlib.sha256(STRUCTURAL_GOLD_PROMPT.encode("utf-8")).hexdigest()
    return prompt_text, digest


@dataclass(frozen=True, slots=True)
class VLMResponse:
    provider: str
    model: str
    parsed: dict[str, Any] | None
    status: str
    elapsed_ms: float
    prompt_sha256: str


class VLMAnnotatorClient(Protocol):
    provider_name: str
    model_name: str

    def annotate_page(
        self,
        *,
        clean_jpeg_b64: str,
        som_jpeg_b64: str,
        manifest: list[dict[str, Any]],
    ) -> VLMResponse: ...


class GeminiVLMClient:
    """Gemini Developer / Express-compatible REST VLM client (reads ``GEMINI_API_KEY``)."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        fallback_models: list[str] | None = None,
        timeout_sec: int = 60,
    ) -> None:
        self._api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not self._api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set.")
        self.model_name = (model or os.environ.get("GEMINI_TEACHER_MODEL", "gemini-3.5-flash-lite")).strip()
        fb_raw = os.environ.get("GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.1-flash-lite-preview")
        self._fallbacks = list(fallback_models) if fallback_models is not None else [m.strip() for m in fb_raw.split(",") if m.strip()]
        self._timeout_sec = timeout_sec

    def annotate_page(
        self,
        *,
        clean_jpeg_b64: str,
        som_jpeg_b64: str,
        manifest: list[dict[str, Any]],
    ) -> VLMResponse:
        prompt_text, prompt_hash = build_structural_prompt(manifest)
        models_to_try = [self.model_name, *[m for m in self._fallbacks if m != self.model_name]]
        t0 = time.perf_counter()
        last_err = "unknown"

        for candidate_model in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:generateContent"
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": prompt_text},
                            {"inline_data": {"mime_type": "image/jpeg", "data": clean_jpeg_b64}},
                            {"inline_data": {"mime_type": "image/jpeg", "data": som_jpeg_b64}},
                        ],
                    }
                ],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            data = json.dumps(payload).encode("utf-8")
            headers = {"Content-Type": "application/json", "x-goog-api-key": self._api_key}

            quota_hit = False
            for attempt in range(3):
                req = urllib.request.Request(url, data=data, headers=headers)
                try:
                    with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    raw_txt = body["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = extract_json_object(raw_txt)
                    return VLMResponse(
                        provider=self.provider_name,
                        model=candidate_model,
                        parsed=parsed,
                        status="ok",
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        prompt_sha256=prompt_hash,
                    )
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", "ignore")
                    last_err = f"http_{exc.code}:{err_body[:160]}"
                    if exc.code == 429:
                        if "PerDay" in err_body or "quota" in err_body.lower():
                            quota_hit = True
                            break
                        time.sleep(8 * (attempt + 1))
                        continue
                    if exc.code in (500, 502, 503, 504):
                        time.sleep(4 * (attempt + 1))
                        continue
                    break
                except Exception as exc:
                    last_err = f"err:{type(exc).__name__}:{exc}"
                    time.sleep(2)
            if quota_hit:
                continue

        return VLMResponse(
            provider=self.provider_name,
            model=self.model_name,
            parsed=None,
            status=last_err,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            prompt_sha256=prompt_hash,
        )


class SiliconFlowVLMClient:
    """OpenAI-compatible SiliconFlow VL client (reads ``SILICONFLOW_API_KEY``).

    Defaults to ``Qwen/Qwen3-VL-32B-Instruct`` for high-accuracy low-cost
    cross-family verification (configurable via ``SILICONFLOW_MODEL`` / ``SILICONFLOW_BASE_URL``).
    """

    provider_name = "siliconflow"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout_sec: int = 90,
    ) -> None:
        self._api_key = (api_key or os.environ.get("SILICONFLOW_API_KEY", "")).strip()
        if not self._api_key:
            raise ValueError("SILICONFLOW_API_KEY environment variable is not set.")
        self.model_name = (model or os.environ.get("SILICONFLOW_MODEL", "Qwen/Qwen3-VL-32B-Instruct")).strip()
        self._base_url = (base_url or os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")).rstrip("/")
        self._timeout_sec = timeout_sec

    def annotate_page(
        self,
        *,
        clean_jpeg_b64: str,
        som_jpeg_b64: str,
        manifest: list[dict[str, Any]],
    ) -> VLMResponse:
        prompt_text, prompt_hash = build_structural_prompt(manifest)
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": self.model_name,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{clean_jpeg_b64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{som_jpeg_b64}"}},
                    ],
                }
            ],
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        t0 = time.perf_counter()
        last_err = "unknown"

        for attempt in range(3):
            req = urllib.request.Request(url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                raw_txt = body["choices"][0]["message"]["content"]
                parsed = extract_json_object(raw_txt)
                return VLMResponse(
                    provider=self.provider_name,
                    model=self.model_name,
                    parsed=parsed,
                    status="ok",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    prompt_sha256=prompt_hash,
                )
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", "ignore")
                last_err = f"http_{exc.code}:{err_body[:160]}"
                if exc.code in (429, 500, 502, 503, 504):
                    time.sleep(5 * (attempt + 1))
                    continue
                break
            except Exception as exc:
                last_err = f"err:{type(exc).__name__}:{exc}"
                time.sleep(3)

        return VLMResponse(
            provider=self.provider_name,
            model=self.model_name,
            parsed=None,
            status=last_err,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            prompt_sha256=prompt_hash,
        )
