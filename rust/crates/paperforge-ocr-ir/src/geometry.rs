//! Explicit coordinate spaces and immutable bounding-box geometry.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Coordinate systems used across OCR, PDF, layout, and raster stages.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSpace {
    Provider,
    PdfUser,
    #[default]
    PageNormalized,
    Raster,
}

impl CoordinateSpace {
    /// Canonical lowercase wire name matching Python `CoordinateSpace.value`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Provider => "provider",
            Self::PdfUser => "pdf_user",
            Self::PageNormalized => "page_normalized",
            Self::Raster => "raster",
        }
    }
}

/// Errors raised when incompatible coordinate spaces or invalid coordinates are used.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum GeometryError {
    #[error("Cannot mix coordinate spaces {left:?} and {right:?}")]
    SpaceMismatch {
        left: CoordinateSpace,
        right: CoordinateSpace,
    },
    #[error(
        "BBox is already in PAGE_NORMALIZED space; use ensure_normalized() for idempotent handling"
    )]
    AlreadyNormalized,
    #[error("denormalize() requires PAGE_NORMALIZED input, got {0:?}")]
    RequiresNormalized(CoordinateSpace),
    #[error("Cannot denormalize into PAGE_NORMALIZED space")]
    InvalidDenormalizeTarget,
    #[error("BBox coordinate {name} must be finite, got {value}")]
    NonFinite { name: &'static str, value: f64 },
    #[error("Dimensions must be positive, got ({width}, {height})")]
    NonPositiveDimensions { width: f64, height: f64 },
    #[error("Rotation degrees must be a multiple of 90, got {0}")]
    InvalidRotation(i32),
    #[error("Non-normalized BBox rotation requires positive page_width and page_height")]
    MissingRotationDimensions,
}

#[inline]
fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

/// Plain 2D axis-aligned bounding box with fixed C ABI layout (`4 x f64`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl BBox {
    pub const ZERO: Self = Self {
        x0: 0.0,
        y0: 0.0,
        x1: 0.0,
        y1: 0.0,
    };

    /// Construct a validated finite bounding box.
    pub fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Result<Self, GeometryError> {
        for (name, val) in [("x0", x0), ("y0", y0), ("x1", x1), ("y1", y1)] {
            if !val.is_finite() {
                return Err(GeometryError::NonFinite { name, value: val });
            }
        }
        Ok(Self { x0, y0, x1, y1 })
    }

    #[inline]
    pub const fn from_xyxy(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self { x0, y0, x1, y1 }
    }

    #[inline]
    pub fn from_slice(coords: &[f64]) -> Option<Self> {
        if coords.len() < 4 {
            return None;
        }
        Self::new(coords[0], coords[1], coords[2], coords[3]).ok()
    }

    #[inline]
    pub fn width(self) -> f64 {
        (self.x1 - self.x0).max(0.0)
    }

    #[inline]
    pub fn height(self) -> f64 {
        (self.y1 - self.y0).max(0.0)
    }

    #[inline]
    pub fn area(self) -> f64 {
        self.width() * self.height()
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    #[inline]
    pub fn center(self) -> (f64, f64) {
        ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)
    }

    #[inline]
    pub fn clamped(self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        let x0 = self.x0.max(min_x).min(max_x);
        let y0 = self.y0.max(min_y).min(max_y);
        let x1 = self.x1.max(min_x).min(max_x).max(x0);
        let y1 = self.y1.max(min_y).min(max_y).max(y0);
        Self { x0, y0, x1, y1 }
    }

    #[inline]
    pub fn intersection(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::ZERO;
        }
        let ix0 = self.x0.max(other.x0);
        let iy0 = self.y0.max(other.y0);
        let ix1 = self.x1.min(other.x1);
        let iy1 = self.y1.min(other.y1);
        if ix1 <= ix0 || iy1 <= iy0 {
            Self::ZERO
        } else {
            Self {
                x0: ix0,
                y0: iy0,
                x1: ix1,
                y1: iy1,
            }
        }
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    #[inline]
    pub fn overlaps(self, other: Self) -> bool {
        !self.intersection(other).is_empty()
    }

    #[inline]
    pub fn iou(self, other: Self) -> f64 {
        if self.is_empty() || other.is_empty() {
            return 0.0;
        }
        let inter_area = self.intersection(other).area();
        if inter_area <= 0.0 {
            return 0.0;
        }
        let denom = self.area() + other.area() - inter_area;
        if denom > 0.0 {
            inter_area / denom
        } else {
            0.0
        }
    }

    #[inline]
    pub fn contains(self, other: Self, tol: f64) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        self.x0 - tol <= other.x0
            && self.y0 - tol <= other.y0
            && other.x1 <= self.x1 + tol
            && other.y1 <= self.y1 + tol
    }

    pub fn scale(self, sx: f64, sy: f64) -> Result<Self, GeometryError> {
        if sx <= 0.0 || sy <= 0.0 {
            return Err(GeometryError::NonPositiveDimensions {
                width: sx,
                height: sy,
            });
        }
        Ok(Self {
            x0: self.x0 * sx,
            y0: self.y0 * sy,
            x1: self.x1 * sx,
            y1: self.y1 * sy,
        })
    }

    pub fn flip_y(self, page_height: f64) -> Result<Self, GeometryError> {
        if page_height <= 0.0 {
            return Err(GeometryError::NonPositiveDimensions {
                width: 1.0,
                height: page_height,
            });
        }
        let mut ny0 = page_height - self.y1;
        let mut ny1 = page_height - self.y0;
        if ny1 < ny0 {
            std::mem::swap(&mut ny0, &mut ny1);
        }
        Ok(Self {
            x0: self.x0,
            y0: ny0,
            x1: self.x1,
            y1: ny1,
        })
    }

    pub fn rotate_cw(
        self,
        degrees: i32,
        page_width: f64,
        page_height: f64,
    ) -> Result<Self, GeometryError> {
        let deg = degrees.rem_euclid(360);
        match deg {
            0 => Ok(self),
            90 => Ok(Self {
                x0: page_height - self.y1,
                y0: self.x0,
                x1: page_height - self.y0,
                y1: self.x1,
            }),
            180 => Ok(Self {
                x0: page_width - self.x1,
                y0: page_height - self.y1,
                x1: page_width - self.x0,
                y1: page_height - self.y0,
            }),
            270 => Ok(Self {
                x0: self.y0,
                y0: page_width - self.x1,
                x1: self.y1,
                y1: page_width - self.x0,
            }),
            _ => Err(GeometryError::InvalidRotation(degrees)),
        }
    }

    pub fn rotate_ccw(
        self,
        degrees: i32,
        page_width: f64,
        page_height: f64,
    ) -> Result<Self, GeometryError> {
        let cw = (360 - degrees.rem_euclid(360)).rem_euclid(360);
        self.rotate_cw(cw, page_width, page_height)
    }

    #[inline]
    pub const fn to_array(self) -> [f64; 4] {
        [self.x0, self.y0, self.x1, self.y1]
    }
}

/// Space-tagged bounding box matching Python `ir.geometry.BBox` JSON shape.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpaceBBox {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    #[serde(default)]
    pub space: CoordinateSpace,
}

impl SpaceBBox {
    pub fn new(
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        space: CoordinateSpace,
    ) -> Result<Self, GeometryError> {
        let b = BBox::new(x0, y0, x1, y1)?;
        Ok(Self {
            x0: b.x0,
            y0: b.y0,
            x1: b.x1,
            y1: b.y1,
            space,
        })
    }

    #[inline]
    pub const fn from_bbox(bbox: BBox, space: CoordinateSpace) -> Self {
        Self {
            x0: bbox.x0,
            y0: bbox.y0,
            x1: bbox.x1,
            y1: bbox.y1,
            space,
        }
    }

    #[inline]
    pub const fn as_bbox(self) -> BBox {
        BBox {
            x0: self.x0,
            y0: self.y0,
            x1: self.x1,
            y1: self.y1,
        }
    }

    #[inline]
    pub fn require_same_space(self, other: Self) -> Result<(), GeometryError> {
        if self.space != other.space {
            return Err(GeometryError::SpaceMismatch {
                left: self.space,
                right: other.space,
            });
        }
        Ok(())
    }

    pub fn normalize(
        self,
        page_width: f64,
        page_height: f64,
        clamp: bool,
    ) -> Result<Self, GeometryError> {
        if self.space == CoordinateSpace::PageNormalized {
            return Err(GeometryError::AlreadyNormalized);
        }
        if page_width <= 0.0 || page_height <= 0.0 {
            return Err(GeometryError::NonPositiveDimensions {
                width: page_width,
                height: page_height,
            });
        }
        let mut nx0 = self.x0 / page_width;
        let mut ny0 = self.y0 / page_height;
        let mut nx1 = self.x1 / page_width;
        let mut ny1 = self.y1 / page_height;
        if clamp {
            nx0 = clamp01(nx0);
            ny0 = clamp01(ny0);
            nx1 = clamp01(nx1);
            ny1 = clamp01(ny1);
        }
        if nx1 < nx0 {
            std::mem::swap(&mut nx0, &mut nx1);
        }
        if ny1 < ny0 {
            std::mem::swap(&mut ny0, &mut ny1);
        }
        Ok(Self {
            x0: nx0,
            y0: ny0,
            x1: nx1,
            y1: ny1,
            space: CoordinateSpace::PageNormalized,
        })
    }

    pub fn ensure_normalized(
        self,
        page_width: f64,
        page_height: f64,
        clamp: bool,
    ) -> Result<Self, GeometryError> {
        if self.space == CoordinateSpace::PageNormalized {
            if clamp {
                Ok(Self::from_bbox(
                    self.as_bbox().clamped(0.0, 0.0, 1.0, 1.0),
                    self.space,
                ))
            } else {
                Ok(self)
            }
        } else {
            self.normalize(page_width, page_height, clamp)
        }
    }

    pub fn denormalize(
        self,
        target_space: CoordinateSpace,
        width: f64,
        height: f64,
    ) -> Result<Self, GeometryError> {
        if self.space != CoordinateSpace::PageNormalized {
            return Err(GeometryError::RequiresNormalized(self.space));
        }
        if target_space == CoordinateSpace::PageNormalized {
            return Err(GeometryError::InvalidDenormalizeTarget);
        }
        if width <= 0.0 || height <= 0.0 {
            return Err(GeometryError::NonPositiveDimensions { width, height });
        }
        Ok(Self {
            x0: self.x0 * width,
            y0: self.y0 * height,
            x1: self.x1 * width,
            y1: self.y1 * height,
            space: target_space,
        })
    }
}
