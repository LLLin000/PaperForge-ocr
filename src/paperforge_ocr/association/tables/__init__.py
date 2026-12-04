"""Table domain, scoring, 5-pass association pipeline, and inventory builder."""

from paperforge_ocr.association.tables.domain import (
    TableCandidateIndex,
    TableCorpus,
    assemble_table_inventory,
)
from paperforge_ocr.association.tables.inventory import (
    build_table_inventory,
    write_back_table_roles,
    write_table_inventory,
)
from paperforge_ocr.association.tables.passes import (
    TableAdjacentPagePass,
    TableFinalAccountingPass,
    TableNotesAttachmentPass,
    TableSamePagePass,
    TableWeakCaptionRecoveryPass,
)
from paperforge_ocr.association.tables.scoring import score_table_match

__all__ = [
    "TableAdjacentPagePass",
    "TableCandidateIndex",
    "TableCorpus",
    "TableFinalAccountingPass",
    "TableNotesAttachmentPass",
    "TableSamePagePass",
    "TableWeakCaptionRecoveryPass",
    "assemble_table_inventory",
    "build_table_inventory",
    "score_table_match",
    "write_back_table_roles",
    "write_table_inventory",
]
