"""Contract tests for 4 explicit coordinate spaces and immutable BBox geometry."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from itertools import permutations

import pytest

from paperforge_ocr.ir import BBox, CoordinateSpace, CoordinateSpaceError


def test_coordinate_spaces_all_four_present() -> None:
    spaces = {s.value for s in CoordinateSpace}
    assert spaces == {"provider", "pdf_user", "page_normalized", "raster"}
    assert len(CoordinateSpace) == 4


def test_bbox_is_frozen_and_validates_finite_values() -> None:
    box = BBox(0.1, 0.2, 0.5, 0.6)
    assert box.space is CoordinateSpace.PAGE_NORMALIZED
    with pytest.raises(FrozenInstanceError):
        box.x0 = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        box.space = CoordinateSpace.RASTER  # type: ignore[misc]

    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            BBox(bad, 0.0, 1.0, 1.0)
        with pytest.raises(ValueError, match="finite"):
            BBox(0.0, 0.0, 1.0, bad)


def test_bbox_basic_metrics_and_clamping() -> None:
    box = BBox(0.1, 0.2, 0.5, 0.8, CoordinateSpace.PAGE_NORMALIZED)
    assert box.width == pytest.approx(0.4)
    assert box.height == pytest.approx(0.6)
    assert box.area == pytest.approx(0.24)
    assert not box.is_empty
    assert box.center == pytest.approx((0.3, 0.5))

    empty = BBox(0.5, 0.5, 0.5, 0.7)
    assert empty.is_empty
    assert empty.area == 0.0

    oob = BBox(-0.2, 0.1, 1.3, 0.9, CoordinateSpace.PAGE_NORMALIZED)
    clamped = oob.clamped()
    assert clamped == BBox(0.0, 0.1, 1.0, 0.9, CoordinateSpace.PAGE_NORMALIZED)


@pytest.mark.parametrize(
    ("space", "width", "height", "coords"),
    [
        (CoordinateSpace.PROVIDER, 1200.0, 1600.0, (120.0, 320.0, 600.0, 800.0)),
        (CoordinateSpace.PDF_USER, 612.0, 792.0, (72.0, 108.0, 306.0, 396.0)),
        (CoordinateSpace.RASTER, 1700.0, 2200.0, (170.0, 440.0, 850.0, 1100.0)),
    ],
)
def test_normalize_denormalize_roundtrip(
    space: CoordinateSpace,
    width: float,
    height: float,
    coords: tuple[float, float, float, float],
) -> None:
    original = BBox(*coords, space=space)
    norm = original.normalize(width, height)
    assert norm.space is CoordinateSpace.PAGE_NORMALIZED
    assert 0.0 <= norm.x0 <= norm.x1 <= 1.0
    assert 0.0 <= norm.y0 <= norm.y1 <= 1.0

    restored = norm.denormalize(space, width, height)
    assert restored.space is space
    assert restored.x0 == pytest.approx(original.x0)
    assert restored.y0 == pytest.approx(original.y0)
    assert restored.x1 == pytest.approx(original.x1)
    assert restored.y1 == pytest.approx(original.y1)


def test_normalize_denormalize_error_guards() -> None:
    norm = BBox(0.1, 0.2, 0.5, 0.6, CoordinateSpace.PAGE_NORMALIZED)
    with pytest.raises(CoordinateSpaceError):
        norm.normalize(612.0, 792.0)

    # ensure_normalized is idempotent for PAGE_NORMALIZED and normalizes other spaces
    assert norm.ensure_normalized(612.0, 792.0) == norm
    prov = BBox(100.0, 200.0, 500.0, 600.0, CoordinateSpace.PROVIDER)
    assert prov.ensure_normalized(1000.0, 1000.0) == BBox(0.1, 0.2, 0.5, 0.6)

    with pytest.raises(CoordinateSpaceError):
        prov.denormalize(CoordinateSpace.RASTER, 1000.0, 1000.0)
    with pytest.raises(CoordinateSpaceError):
        norm.denormalize(CoordinateSpace.PAGE_NORMALIZED, 1000.0, 1000.0)
    with pytest.raises(ValueError):
        prov.normalize(0.0, 100.0)
    with pytest.raises(ValueError):
        norm.denormalize(CoordinateSpace.RASTER, 100.0, -5.0)


@pytest.mark.parametrize(("space_a", "space_b"), list(permutations(CoordinateSpace, 2)))
def test_refuses_mixing_incompatible_coordinate_spaces(
    space_a: CoordinateSpace,
    space_b: CoordinateSpace,
) -> None:
    box_a = BBox(0.1, 0.1, 0.5, 0.5, space=space_a)
    box_b = BBox(0.2, 0.2, 0.6, 0.6, space=space_b)

    with pytest.raises(CoordinateSpaceError):
        box_a.require_same_space(box_b)
    with pytest.raises(CoordinateSpaceError):
        box_a.intersection(box_b)
    with pytest.raises(CoordinateSpaceError):
        box_a.union(box_b)
    with pytest.raises(CoordinateSpaceError):
        box_a.overlaps(box_b)
    with pytest.raises(CoordinateSpaceError):
        box_a.iou(box_b)
    with pytest.raises(CoordinateSpaceError):
        box_a.contains(box_b)


def test_iou_intersection_union_contains() -> None:
    a = BBox(0.0, 0.0, 0.4, 0.4, CoordinateSpace.PAGE_NORMALIZED)
    b = BBox(0.2, 0.2, 0.6, 0.6, CoordinateSpace.PAGE_NORMALIZED)
    disjoint = BBox(0.7, 0.7, 0.9, 0.9, CoordinateSpace.PAGE_NORMALIZED)
    inner = BBox(0.1, 0.1, 0.3, 0.3, CoordinateSpace.PAGE_NORMALIZED)

    inter = a.intersection(b)
    assert inter == BBox(0.2, 0.2, 0.4, 0.4, CoordinateSpace.PAGE_NORMALIZED)
    assert inter.area == pytest.approx(0.04)

    uni = a.union(b)
    assert uni == BBox(0.0, 0.0, 0.6, 0.6, CoordinateSpace.PAGE_NORMALIZED)

    expected_iou = 0.04 / (0.16 + 0.16 - 0.04)
    assert a.iou(b) == pytest.approx(expected_iou)
    assert a.overlaps(b)
    assert not a.overlaps(disjoint)
    assert a.iou(disjoint) == 0.0
    assert a.intersection(disjoint).is_empty
    assert a.contains(inner)
    assert not inner.contains(a)


def test_flip_y_scale_and_rotations() -> None:
    pdf_box = BBox(72.0, 100.0, 200.0, 250.0, CoordinateSpace.PDF_USER)
    flipped = pdf_box.flip_y(792.0)
    assert flipped == BBox(72.0, 542.0, 200.0, 692.0, CoordinateSpace.PDF_USER)
    assert flipped.flip_y(792.0) == pdf_box

    scaled = pdf_box.scale(2.0, 2.0, target_space=CoordinateSpace.RASTER)
    assert scaled == BBox(144.0, 200.0, 400.0, 500.0, CoordinateSpace.RASTER)

    # Normalized rotations roundtrip
    norm = BBox(0.1, 0.2, 0.4, 0.6, CoordinateSpace.PAGE_NORMALIZED)
    for deg in (0, 90, 180, 270):
        rot = norm.rotate_cw(deg)
        restored = rot.rotate_ccw(deg)
        assert restored.to_tuple() == pytest.approx(norm.to_tuple())

    # Rectangular non-normalized rotation roundtrip (90/270 swap width & height)
    w, h = 612.0, 792.0
    for deg in (0, 180):
        rot = pdf_box.rotate_cw(deg, w, h)
        assert rot.rotate_ccw(deg, w, h).to_tuple() == pytest.approx(pdf_box.to_tuple())
    for deg in (90, 270):
        rot = pdf_box.rotate_cw(deg, w, h)
        assert rot.rotate_ccw(deg, h, w).to_tuple() == pytest.approx(pdf_box.to_tuple())

    with pytest.raises(ValueError, match="90"):
        norm.rotate_cw(45)


def test_bbox_dict_and_xyxy_serialization() -> None:
    box = BBox.from_xyxy([10, 20, 30, 40], space=CoordinateSpace.RASTER)
    assert box.to_tuple() == (10.0, 20.0, 30.0, 40.0)
    assert box.to_list() == [10.0, 20.0, 30.0, 40.0]
    payload = box.to_dict()
    assert payload == {"x0": 10.0, "y0": 20.0, "x1": 30.0, "y1": 40.0, "space": "raster"}
    assert BBox.from_dict(payload) == box
