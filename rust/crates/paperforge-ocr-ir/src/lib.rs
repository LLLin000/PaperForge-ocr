//! L1-L5 frozen Intermediate Representation (IR) and coordinate geometry.

pub mod geometry;
pub mod layers;

pub use geometry::{BBox, CoordinateSpace, GeometryError, SpaceBBox};
pub use layers::{
    BlockRole, ClaimProposal, ConsistencyReport, DecisionRecord, DocumentBlueprint,
    DocumentEvidence, HealthSummary, LayoutOrderCandidate, MacroZone, MarkdownExport,
    OwnershipLedgerSnapshot, PageEvidence, PageVectorLayout, PdfCharSpan, PdfLineEvidence,
    PdfNativeHints, RawBlock, RawDocument, RawPage, ReaderFigureProjection, ResolvedBlock,
    ResolvedDocument, ResolvedFigure, ResolvedTable, RoleCandidate, RoleScore, VectorRect,
    VectorRule, IR_SCHEMA_VERSION,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn bbox_is_repr_c_4x_f64() {
        assert_eq!(size_of::<BBox>(), 32);
        assert_eq!(align_of::<BBox>(), 8);
        let b = BBox::from_xyxy(0.1, 0.2, 0.6, 0.8);
        let copy = b;
        assert_eq!(b, copy);
        assert!((b.width() - 0.5).abs() < 1e-12);
        assert!((b.height() - 0.6).abs() < 1e-12);
    }

    #[test]
    fn space_bbox_enforces_coordinate_space() {
        let a = SpaceBBox::new(0.1, 0.1, 0.5, 0.5, CoordinateSpace::PageNormalized).unwrap();
        let b = SpaceBBox::new(10.0, 10.0, 50.0, 50.0, CoordinateSpace::Raster).unwrap();
        assert!(matches!(
            a.require_same_space(b),
            Err(GeometryError::SpaceMismatch { .. })
        ));
        let bn = b.normalize(100.0, 100.0, true).unwrap();
        assert_eq!(bn.space, CoordinateSpace::PageNormalized);
        assert_eq!(a.as_bbox().iou(bn.as_bbox()), 1.0);
    }

    #[test]
    fn bbox_rotation_roundtrip() {
        let b = BBox::from_xyxy(0.1, 0.2, 0.4, 0.7);
        let r90 = b.rotate_cw(90, 1.0, 1.0).unwrap();
        let back = r90.rotate_ccw(90, 1.0, 1.0).unwrap();
        for (x, y) in b.to_array().into_iter().zip(back.to_array()) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    #[test]
    fn ir_serde_keys_are_deterministic_sorted() {
        let mut extra = std::collections::BTreeMap::new();
        extra.insert("z_key".to_string(), serde_json::json!(1));
        extra.insert("a_key".to_string(), serde_json::json!(2));
        let block = RawBlock {
            block_id: "b1".into(),
            page: 1,
            text: "Hello".into(),
            raw_label: "text".into(),
            raw_order: 0,
            bbox: SpaceBBox::new(0.1, 0.1, 0.5, 0.2, CoordinateSpace::PageNormalized).unwrap(),
            raw_bbox: None,
            confidence: Some(0.99),
            extra,
        };
        let encoded = serde_json::to_string(&block).unwrap();
        let a_idx = encoded.find("\"a_key\"").unwrap();
        let z_idx = encoded.find("\"z_key\"").unwrap();
        assert!(a_idx < z_idx);
    }
}
