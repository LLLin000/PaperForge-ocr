"""VOE engine orchestration: Stage 0 -> 1 -> 2 -> 3A -> 3D -> 3B -> 3C -> 4."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

from paperforge_ocr.evidence.float_regions import propose_float_regions
from paperforge_ocr.voe.assignment import (
    DocumentNumberingPrior,
    ObjectCluster,
    assign_child_texts,
    assign_cross_page_captions,
    assign_page_captions,
)
from paperforge_ocr.voe.captions import assemble_page_captions, build_caption_style_profile
from paperforge_ocr.voe.commit import (
    build_visual_object_graph,
    serialize_graph_to_legacy_inventories,
)
from paperforge_ocr.voe.proposals import build_asset_proposals, build_text_candidates
from paperforge_ocr.voe.provider import PipelineEvidenceProvider
from paperforge_ocr.voe.schema import (
    CaptionEdgeScore,
    CaptionUnit,
    ObjectProfile,
    PageEvidenceBundle,
    VisualObjectGraph,
)

__all__ = ["VOEAssociationResult", "run_voe_association"]


@dataclass(frozen=True, slots=True)
class VOEAssociationResult:
    graph: VisualObjectGraph
    figure_inventory: dict[str, Any]
    table_inventory: dict[str, Any]
    evidence_bundle: Any = None

    @property
    def ownership_conflicts_count(self) -> int:
        return int(self.figure_inventory.get("ownership_conflicts_count", 0) or 0)


def _call_by_names(fn: Any, candidates: Mapping[str, Any]) -> Any:
    """Call ``fn`` passing only parameters it declares (tolerant wiring)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**candidates)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**candidates)
    kwargs = {k: v for k, v in candidates.items() if k in params}
    required = [
        name
        for name, p in params.items()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    missing = [n for n in required if n not in kwargs]
    if missing:
        # Positional fallback in declaration order from candidate values.
        args = []
        for name in params:
            if name in kwargs:
                continue
            if name in candidates:
                args.append(candidates[name])
            elif params[name].default is inspect.Parameter.empty:
                raise TypeError(f"cannot bind parameter {name!r} for {fn!r}")
        return fn(*args, **kwargs)
    return fn(**kwargs)


def _normalize_profiles(raw: Any, assets: Sequence[Any]) -> dict[str, ObjectProfile]:
    out: dict[str, ObjectProfile] = {}
    if isinstance(raw, Mapping):
        for key, val in raw.items():
            if isinstance(val, ObjectProfile):
                out[str(key)] = val
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for asset, val in zip(assets, raw, strict=False):
            if isinstance(val, ObjectProfile):
                out[str(asset.proposal_id)] = val
    return out


def _fallback_profile(asset: Any) -> ObjectProfile:
    if getattr(asset, "has_table_html", False) or str(
        getattr(asset, "raw_label", "")
    ).lower() in ("table", "table_image"):
        return ObjectProfile(
            semantic_kind="table", representation="html_table", composition="single"
        )
    if str(getattr(asset, "raw_label", "")).lower() == "chart":
        return ObjectProfile(semantic_kind="chart", representation="raster")
    return ObjectProfile(semantic_kind="unknown", representation="raster")


def _fallback_clusters(
    bundle: PageEvidenceBundle,
    assets: Sequence[Any],
    profiles: Mapping[str, ObjectProfile],
) -> tuple[ObjectCluster, ...]:
    # ponytail: singleton fallback only until grouping helpers are callable.
    return tuple(
        ObjectCluster(
            cluster_id=f"cluster:{a.proposal_id}",
            page=int(bundle.page),
            bbox=a.bbox,
            assets=(a,),
            profile=profiles.get(str(a.proposal_id)) or _fallback_profile(a),
            float_region_ids=tuple(getattr(a, "float_region_ids", ()) or ()),
        )
        for a in assets
    )


def _group_page(
    *,
    bundle: PageEvidenceBundle,
    assets: Sequence[Any],
    float_regions: Sequence[Any],
    arbiter: Any,
    raw_rows: Sequence[Mapping[str, Any]],
    captions: Sequence[CaptionUnit] = (),
) -> tuple[ObjectCluster, ...]:
    try:
        from paperforge_ocr.voe.grouping import group_page_assets
    except Exception:
        return _fallback_clusters(bundle, assets, {})
    try:
        from paperforge_ocr.voe.scoring import score_asset_pair_edges, score_asset_profiles
    except Exception:  # pragma: no cover - scoring landed with grouping
        from paperforge_ocr.voe.grouping import (  # type: ignore[assignment]
            score_asset_pair_edges,
            score_asset_profiles,
        )

    common: dict[str, Any] = {
        "bundle": bundle,
        "page_bundle": bundle,
        "page_evidence_bundle": bundle,
        "page": int(bundle.page),
        "assets": assets,
        "asset_proposals": assets,
        "proposals": assets,
        "asset_pool": assets,
        "float_regions": float_regions,
        "arbiter": arbiter,
        "raw_page_blocks": list(raw_rows),
        "page_blocks": list(raw_rows),
        "live_rows": list(raw_rows),
        "captions": tuple(captions),
        "caption_units": tuple(captions),
        "structured_blocks": list(raw_rows),
    }
    profiles: dict[str, ObjectProfile] = {}
    try:
        profiles = _normalize_profiles(_call_by_names(score_asset_profiles, common), assets)
    except Exception:
        profiles = {}
    pair_edges: Any = ()
    try:
        pair_candidates = {
            **common,
            "profiles": profiles,
            "pair_edges": (),
            "pair_scores": (),
        }
        pair_edges = _call_by_names(score_asset_pair_edges, pair_candidates)
    except Exception:
        pair_edges = ()
    try:
        group_candidates = {
            **common,
            "profiles": profiles,
            "pair_edges": pair_edges,
            "pair_scores": pair_edges,
            "edges": pair_edges,
        }
        raw_clusters = _call_by_names(group_page_assets, group_candidates)
        return tuple(raw_clusters or ())
    except Exception:
        pass
    return _fallback_clusters(bundle, assets, profiles)


def _fallback_doc_prior(
    captions_by_page: Mapping[int, Sequence[CaptionUnit]],
) -> DocumentNumberingPrior:
    expected: dict[tuple[str, str], set[int]] = {}
    links: dict[tuple[int, str], tuple[int, str]] = {}
    for page in sorted(captions_by_page):
        seen_kind_num: dict[tuple[str, int], str] = {}
        for cap in captions_by_page[page]:
            ref = cap.caption_ref
            if ref is None or ref.number is None:
                continue
            key = (ref.kind, ref.namespace)
            expected.setdefault(key, set()).add(int(ref.number))
            if ref.is_continuation:
                prev = seen_kind_num.get((ref.kind, int(ref.number)))
                if prev is not None:
                    links[(int(page), cap.caption_id)] = (int(page), prev)
            seen_kind_num[(ref.kind, int(ref.number))] = cap.caption_id
    return DocumentNumberingPrior(
        expected_numbers_by_kind_ns={k: frozenset(v) for k, v in sorted(expected.items())},
        continuation_links=links,
        caption_prior_deltas={},
    )


def _doc_prior(
    *,
    captions_by_page: Mapping[int, Sequence[CaptionUnit]],
    bundles: Mapping[int, PageEvidenceBundle],
    arbiter: Any,
    live_rows: Sequence[Mapping[str, Any]],
) -> Any:
    flat = [c for page in sorted(captions_by_page) for c in captions_by_page[page]]
    candidates: dict[str, Any] = {
        "captions": flat,
        "all_captions": flat,
        "caption_units": flat,
        "captions_by_page": dict(captions_by_page),
        "bundles_by_page": dict(bundles),
        "bundles": list(bundles.values()),
        "evidence_bundle": None,
        "pages": sorted(bundles),
        "arbiter": arbiter,
        "live_rows": list(live_rows),
        "structured_blocks": list(live_rows),
    }
    try:
        from paperforge_ocr.voe.doc_prior import compute_document_numbering_prior

        result = _call_by_names(compute_document_numbering_prior, candidates)
        if result is not None:
            return result
    except Exception:
        pass
    return _fallback_doc_prior(captions_by_page)


def run_voe_association(
    live_rows: Sequence[Mapping[str, Any]],
    *,
    doc_id: str,
    doc_handle: Any = None,
    vector_layouts_by_page: Mapping[int, Any] | None = None,
    pdf_images_by_page: Mapping[int, Any] | None = None,
    page_dims_by_page: Mapping[int, tuple[float, float]] | None = None,
    arbiter: Any = None,
    repeating_chrome_keys: AbstractSet[tuple[int, str]] = frozenset(),
) -> VOEAssociationResult:
    provider = PipelineEvidenceProvider(
        doc_id,
        list(live_rows),
        doc_handle=doc_handle,
        vector_layouts_by_page=vector_layouts_by_page,  # type: ignore[arg-type]
        pdf_images_by_page=pdf_images_by_page,  # type: ignore[arg-type]
        arbiter=arbiter,
        page_dims_by_page=page_dims_by_page,
    )
    evidence = provider.build_bundle()
    bundles = dict(evidence.pages)

    rows_by_page: dict[int, list[Mapping[str, Any]]] = {}
    for row in live_rows:
        try:
            page = int(row.get("page") or row.get("page_num") or 1)
        except (TypeError, ValueError):
            page = 1
        rows_by_page.setdefault(page, []).append(row)

    style_profile = build_caption_style_profile([bundles[p] for p in sorted(bundles)])

    captions_by_page: dict[int, tuple[CaptionUnit, ...]] = {}
    clusters_by_page: dict[int, tuple[ObjectCluster, ...]] = {}
    text_candidates_by_page: dict[int, tuple[Any, ...]] = {}
    for page in sorted(bundles):
        bundle = bundles[page]
        float_regions = propose_float_regions(bundle)
        assets = build_asset_proposals(bundle, float_regions)
        captions_by_page[page] = assemble_page_captions(
            bundle,
            assets,
            style_profile,
            repeating_chrome_keys=repeating_chrome_keys,
        )
        text_candidates_by_page[page] = build_text_candidates(
            bundle, assets, float_regions
        )
        clusters_by_page[page] = _group_page(
            bundle=bundle,
            assets=assets,
            float_regions=float_regions,
            arbiter=arbiter,
            raw_rows=rows_by_page.get(page, ()),
            captions=captions_by_page[page],
        )

    doc_prior = _doc_prior(
        captions_by_page=captions_by_page,
        bundles=bundles,
        arbiter=arbiter,
        live_rows=live_rows,
    )

    all_clusters: list[Any] = []
    assigned_all: dict[str, list[tuple[CaptionUnit, Any]]] = {}
    unmatched_all: list[CaptionUnit] = []
    child_all: dict[str, list[Any]] = {}
    for page in sorted(bundles):
        bundle = bundles[page]
        clusters = clusters_by_page.get(page, ())
        all_clusters.extend(clusters)
        assigned, unmatched = assign_page_captions(
            bundle,
            clusters,
            captions_by_page.get(page, ()),
            doc_prior,
            rows_by_page.get(page, ()),
            arbiter=arbiter,
        )
        for cid, pairs in assigned.items():
            assigned_all[str(cid)] = list(pairs)
        unmatched_all.extend(unmatched)

    unmatched_clusters = [c for c in all_clusters if str(c.cluster_id) not in assigned_all]
    if unmatched_clusters and unmatched_all:
        xp_assigned, unmatched_all = assign_cross_page_captions(
            unmatched_clusters, unmatched_all, doc_prior
        )
        for cid, pairs in xp_assigned.items():
            assigned_all[str(cid)] = list(pairs)

    for page in sorted(bundles):
        bundle = bundles[page]
        clusters = clusters_by_page.get(page, ())
        page_assigned: dict[str, list[tuple[CaptionUnit, Any]]] = {}
        for _cid, _pairs in assigned_all.items():
            _filt = [(cap, sc) for cap, sc in _pairs if int(cap.page) == int(page)]
            if _filt:
                page_assigned[str(_cid)] = list(_filt)
        _formal_unmatched = [
            cap for cap in unmatched_all if int(cap.page) == int(page) and getattr(cap, "is_formal", False)
        ]
        if _formal_unmatched:
            page_assigned["__formal_unmatched_claim__"] = [
                (cap, CaptionEdgeScore(caption_id=cap.caption_id, cluster_id="", slot="primary_caption", probability=0.0))
                for cap in _formal_unmatched
            ]
        child_all.update(
            assign_child_texts(
                bundle,
                clusters,
                page_assigned,
                text_candidates_by_page.get(page, ()),
                rows_by_page.get(page, ()),
                arbiter=arbiter,
            )
        )
    _absorbed = {
        (int(ref.page), str(ref.block_id))
        for _refs in child_all.values()
        for ref in _refs
    }
    if _absorbed:
        unmatched_all = [
            cap for cap in unmatched_all
            if getattr(cap, "is_formal", False)
            or not any((int(cap.page), str(bid)) in _absorbed for bid in cap.source_block_ids)
        ]
    all_text_candidates = [
        c for page in sorted(text_candidates_by_page) for c in text_candidates_by_page[page]
    ]
    graph = build_visual_object_graph(
        doc_id=doc_id,
        bundles=bundles,
        clusters=tuple(all_clusters),
        assigned_captions=assigned_all,
        unmatched_captions=tuple(unmatched_all),
        child_texts=child_all,
        text_candidates=tuple(all_text_candidates),
        repeating_chrome_keys=frozenset(repeating_chrome_keys),
    )
    figure_inventory, table_inventory = serialize_graph_to_legacy_inventories(
        graph, live_rows
    )
    return VOEAssociationResult(
        graph=graph,
        figure_inventory=figure_inventory,
        table_inventory=table_inventory,
        evidence_bundle=evidence,
    )
