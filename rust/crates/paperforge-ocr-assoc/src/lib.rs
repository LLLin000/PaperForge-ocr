//! L4 association engine: deterministic asset grouping, pure-DFA caption parsing
//! and pairing, cross-type media conflict resolution, and Seam-4 object writeback.

pub mod captions;
pub mod grouping;
pub mod writeback;

pub use captions::{
    pair_captions_to_objects, parse_caption_ref, parse_subpanel_range, CaptionNamespace,
    CaptionRef, CaptionUnit, PairedObjectsOutput,
};
pub use grouping::{
    default_geometric_affinity, group_page_assets, recognize_composite_forest_plots,
    recognize_multipanel_plates, recognize_scheme_diagrams, recognize_table_structures,
    AssetProposal, GroupOptions, ObjectCluster, ObjectProfile, PairEdgeScore,
    DEFAULT_MAX_NODES_ENHANCED, DEFAULT_MAX_NODES_PARITY, DEFAULT_MERGE_THRESHOLD,
};
pub use writeback::{
    apply_object_writebacks, resolve_media_asset_conflicts, tag_figure_contained_text,
    AppliedWriteback, ConflictResolution, FigureEntry, FigureInventory, MatchedAsset,
    OwnershipClaim, SkippedWriteback, StructuredBlock, TableEntry, TableInventory, TableSegment,
    WritebackReport,
};
