"""Explicit coordinate spaces and immutable bounding-box geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class CoordinateSpace(StrEnum):
    """Coordinate systems used across OCR, PDF, layout, and raster stages."""

    PROVIDER = "provider"
    PDF_USER = "pdf_user"
    PAGE_NORMALIZED = "page_normalized"
    RASTER = "raster"


class CoordinateSpaceError(ValueError):
    """Raised when incompatible coordinate spaces are combined or misused."""


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


@dataclass(frozen=True, slots=True)
class BBox:
    """Immutable 2D axis-aligned bounding box bound to an explicit CoordinateSpace."""

    x0: float
    y0: float
    x1: float
    y1: float
    space: CoordinateSpace = CoordinateSpace.PAGE_NORMALIZED

    def __post_init__(self) -> None:
        x0 = float(self.x0)
        y0 = float(self.y0)
        x1 = float(self.x1)
        y1 = float(self.y1)
        for name, val in (("x0", x0), ("y0", y0), ("x1", x1), ("y1", y1)):
            if not math.isfinite(val):
                raise ValueError(f"BBox coordinate {name} must be finite, got {val!r}")
        space = (
            self.space
            if isinstance(self.space, CoordinateSpace)
            else CoordinateSpace(str(self.space))
        )
        object.__setattr__(self, "x0", x0)
        object.__setattr__(self, "y0", y0)
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "space", space)

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def is_empty(self) -> bool:
        return self.x1 <= self.x0 or self.y1 <= self.y0

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)

    def require_same_space(self, other: BBox) -> None:
        if self.space != other.space:
            raise CoordinateSpaceError(
                f"Cannot mix coordinate spaces {self.space.value!r} and {other.space.value!r}"
            )

    def clamped(
        self,
        min_x: float = 0.0,
        min_y: float = 0.0,
        max_x: float = 1.0,
        max_y: float = 1.0,
    ) -> BBox:
        x0 = min(max(self.x0, min_x), max_x)
        y0 = min(max(self.y0, min_y), max_y)
        x1 = min(max(self.x1, min_x), max_x)
        y1 = min(max(self.y1, min_y), max_y)
        if x1 < x0:
            x1 = x0
        if y1 < y0:
            y1 = y0
        return BBox(x0, y0, x1, y1, space=self.space)

    def intersection(self, other: BBox) -> BBox:
        self.require_same_space(other)
        if self.is_empty or other.is_empty:
            return BBox(0.0, 0.0, 0.0, 0.0, space=self.space)
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return BBox(0.0, 0.0, 0.0, 0.0, space=self.space)
        return BBox(ix0, iy0, ix1, iy1, space=self.space)

    def union(self, other: BBox) -> BBox:
        self.require_same_space(other)
        if self.is_empty:
            return other
        if other.is_empty:
            return self
        return BBox(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
            space=self.space,
        )

    def overlaps(self, other: BBox) -> bool:
        return not self.intersection(other).is_empty

    def iou(self, other: BBox) -> float:
        self.require_same_space(other)
        if self.is_empty or other.is_empty:
            return 0.0
        inter_area = self.intersection(other).area
        if inter_area <= 0.0:
            return 0.0
        denom = self.area + other.area - inter_area
        return inter_area / denom if denom > 0.0 else 0.0

    def contains(self, other: BBox, *, tol: float = 0.0) -> bool:
        self.require_same_space(other)
        if self.is_empty or other.is_empty:
            return False
        return (
            self.x0 - tol <= other.x0
            and self.y0 - tol <= other.y0
            and other.x1 <= self.x1 + tol
            and other.y1 <= self.y1 + tol
        )

    def normalize(
        self,
        page_width: float,
        page_height: float,
        *,
        clamp: bool = True,
    ) -> BBox:
        """Convert from PROVIDER / PDF_USER / RASTER space into PAGE_NORMALIZED [0, 1]."""
        if self.space == CoordinateSpace.PAGE_NORMALIZED:
            raise CoordinateSpaceError(
                "BBox is already in PAGE_NORMALIZED space; use ensure_normalized() for idempotent handling"
            )
        if page_width <= 0.0 or page_height <= 0.0:
            raise ValueError(
                f"Page dimensions must be positive for normalization, got ({page_width}, {page_height})"
            )
        nx0 = self.x0 / page_width
        ny0 = self.y0 / page_height
        nx1 = self.x1 / page_width
        ny1 = self.y1 / page_height
        if clamp:
            nx0, ny0, nx1, ny1 = _clamp01(nx0), _clamp01(ny0), _clamp01(nx1), _clamp01(ny1)
        if nx1 < nx0:
            nx0, nx1 = nx1, nx0
        if ny1 < ny0:
            ny0, ny1 = ny1, ny0
        return BBox(nx0, ny0, nx1, ny1, space=CoordinateSpace.PAGE_NORMALIZED)

    def ensure_normalized(
        self,
        page_width: float,
        page_height: float,
        *,
        clamp: bool = True,
    ) -> BBox:
        """Return a PAGE_NORMALIZED box whether input is already normalized or in page units."""
        if self.space == CoordinateSpace.PAGE_NORMALIZED:
            return self.clamped(0.0, 0.0, 1.0, 1.0) if clamp else self
        return self.normalize(page_width, page_height, clamp=clamp)

    def denormalize(
        self,
        target_space: CoordinateSpace | str,
        width: float,
        height: float,
    ) -> BBox:
        """Convert from PAGE_NORMALIZED space into a concrete target space."""
        if self.space != CoordinateSpace.PAGE_NORMALIZED:
            raise CoordinateSpaceError(
                f"denormalize() requires PAGE_NORMALIZED input, got {self.space.value!r}"
            )
        target = (
            target_space
            if isinstance(target_space, CoordinateSpace)
            else CoordinateSpace(str(target_space))
        )
        if target == CoordinateSpace.PAGE_NORMALIZED:
            raise CoordinateSpaceError("Cannot denormalize into PAGE_NORMALIZED space")
        if width <= 0.0 or height <= 0.0:
            raise ValueError(f"Target dimensions must be positive, got ({width}, {height})")
        return BBox(
            self.x0 * width,
            self.y0 * height,
            self.x1 * width,
            self.y1 * height,
            space=target,
        )

    def scale(
        self,
        sx: float,
        sy: float,
        target_space: CoordinateSpace | None = None,
    ) -> BBox:
        if sx <= 0.0 or sy <= 0.0:
            raise ValueError(f"Scale factors must be positive, got ({sx}, {sy})")
        return BBox(
            self.x0 * sx,
            self.y0 * sy,
            self.x1 * sx,
            self.y1 * sy,
            space=target_space or self.space,
        )

    def flip_y(self, page_height: float, target_space: CoordinateSpace | None = None) -> BBox:
        """Convert between bottom-left (PDF user) and top-left Y-axis conventions."""
        if page_height <= 0.0:
            raise ValueError(f"page_height must be positive, got {page_height}")
        ny0 = page_height - self.y1
        ny1 = page_height - self.y0
        if ny1 < ny0:
            ny0, ny1 = ny1, ny0
        return BBox(self.x0, ny0, self.x1, ny1, space=target_space or self.space)

    def rotate_cw(
        self,
        degrees: int,
        page_width: float | None = None,
        page_height: float | None = None,
    ) -> BBox:
        """Rotate this bounding box clockwise by 0, 90, 180, or 270 degrees."""
        deg = int(degrees) % 360
        if deg not in (0, 90, 180, 270):
            raise ValueError(f"Rotation degrees must be a multiple of 90, got {degrees}")
        if deg == 0:
            return self
        if self.space == CoordinateSpace.PAGE_NORMALIZED:
            w = 1.0 if page_width is None else float(page_width)
            h = 1.0 if page_height is None else float(page_height)
        else:
            if page_width is None or page_height is None or page_width <= 0.0 or page_height <= 0.0:
                raise ValueError(
                    "Non-normalized BBox rotation requires positive page_width and page_height"
                )
            w = float(page_width)
            h = float(page_height)

        if deg == 90:
            return BBox(h - self.y1, self.x0, h - self.y0, self.x1, space=self.space)
        if deg == 180:
            return BBox(w - self.x1, h - self.y1, w - self.x0, h - self.y0, space=self.space)
        # deg == 270
        return BBox(self.y0, w - self.x1, self.y1, w - self.x0, space=self.space)

    def rotate_ccw(
        self,
        degrees: int,
        page_width: float | None = None,
        page_height: float | None = None,
    ) -> BBox:
        """Rotate this bounding box counter-clockwise by 0, 90, 180, or 270 degrees."""
        return self.rotate_cw((360 - (int(degrees) % 360)) % 360, page_width, page_height)

    def to_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    def to_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "space": self.space.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BBox:
        return cls(
            x0=float(data["x0"]),
            y0=float(data["y0"]),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
            space=CoordinateSpace(str(data.get("space", CoordinateSpace.PAGE_NORMALIZED.value))),
        )

    @classmethod
    def from_xyxy(
        cls,
        coords: tuple[float, float, float, float] | list[float],
        space: CoordinateSpace = CoordinateSpace.PAGE_NORMALIZED,
    ) -> BBox:
        if len(coords) < 4:
            raise ValueError(f"Expected at least 4 coordinates, got {len(coords)}")
        return cls(float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]), space=space)
