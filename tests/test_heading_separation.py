from paperforge_ocr.semantics.seed_roles import merge_adjacent_headings


def test_splits_multilevel_paragraph_title_by_font_size():
    rows = [
        {
            "id": 7,
            "page": 2,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "text": "Materials and methods\nPeptide synthesis",
            "bbox": [610, 385, 847, 440],
            "span_metadata": [
                {"text": "Materials", "size": 10.0, "font": "CaeciliaLTStd-Bold"},
                {"text": " ", "size": 6.3761, "font": "dummy-space"},
                {"text": "and methods", "size": 10.0, "font": "CaeciliaLTStd-Bold"},
                {"text": "\n", "size": 6.3761, "font": "dummy-space"},
                {"text": "Peptide synthesis", "size": 8.5, "font": "CaeciliaLTStd-Bold"},
            ],
        }
    ]
    merge_adjacent_headings(rows)
    assert len(rows) == 2
    assert rows[0]["text"] == "Materials and methods"
    assert rows[1]["text"] == "Peptide synthesis"
    assert rows[0]["id"] == 7
    assert rows[1]["id"] == "7_sub1"


def test_preserves_wrapped_heading_with_inline_italic_same_size():
    rows = [
        {
            "id": 10,
            "page": 2,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "text": "Antibacterial activity against\nStaphylococcus aureus",
            "bbox": [610, 500, 920, 550],
            "span_metadata": [
                {"text": "Antibacterial activity against", "size": 8.5, "font": "CaeciliaLTStd-Bold"},
                {"text": "\n", "size": 6.0, "font": "dummy-space"},
                {"text": "Staphylococcus aureus", "size": 8.5, "font": "CaeciliaLTStd-BoldItalic"},
            ],
        }
    ]
    merge_adjacent_headings(rows)
    assert len(rows) == 1
    assert rows[0]["text"] == "Antibacterial activity against Staphylococcus aureus"


def test_does_not_merge_adjacent_headings_with_different_font_sizes():
    rows = [
        {
            "id": 14,
            "page": 4,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "text": "Results",
            "bbox": [520, 100, 620, 120],
            "span_metadata": [{"text": "Results", "size": 10.0, "font": "CaeciliaLTStd-Bold"}],
        },
        {
            "id": 15,
            "page": 4,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "text": "Antimicrobial activity",
            "bbox": [520, 125, 720, 142],
            "span_metadata": [{"text": "Antimicrobial activity", "size": 8.5, "font": "CaeciliaLTStd-Bold"}],
        },
    ]
    merge_adjacent_headings(rows)
    assert rows[0]["raw_label"] == "paragraph_title"
    assert rows[0]["text"] == "Results"
    assert rows[1]["raw_label"] == "paragraph_title"
    assert rows[1]["text"] == "Antimicrobial activity"


def test_does_not_merge_adjacent_headings_with_different_font_names():
    rows = [
        {
            "id": 18,
            "page": 3,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "text": "Antibiofilm activity",
            "bbox": [520, 400, 700, 418],
            "span_metadata": [{"text": "Antibiofilm activity", "size": 8.5, "font": "CaeciliaLTStd-Bold"}],
        },
        {
            "id": 19,
            "page": 3,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "text": "Prevention of biofilm formation",
            "bbox": [520, 424, 780, 442],
            "span_metadata": [{"text": "Prevention of biofilm formation", "size": 8.5, "font": "CaeciliaLTStd-Italic"}],
        },
    ]
    merge_adjacent_headings(rows)
    assert rows[0]["raw_label"] == "paragraph_title"
    assert rows[0]["text"] == "Antibiofilm activity"
    assert rows[1]["raw_label"] == "paragraph_title"
    assert rows[1]["text"] == "Prevention of biofilm formation"


def test_merges_wrapped_same_font_heading():
    rows = [
        {
            "id": 20,
            "page": 3,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "text": "Quartz crystal microbalance with",
            "bbox": [100, 600, 460, 618],
            "span_metadata": [{"text": "Quartz crystal microbalance with", "size": 8.5, "font": "CaeciliaLTStd-Bold"}],
        },
        {
            "id": 21,
            "page": 3,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "text": "dissipation monitoring",
            "bbox": [100, 622, 320, 640],
            "span_metadata": [{"text": "dissipation monitoring", "size": 8.5, "font": "CaeciliaLTStd-Bold"}],
        },
    ]
    merge_adjacent_headings(rows)
    assert rows[0]["text"] == "Quartz crystal microbalance with dissipation monitoring"
    assert rows[1]["raw_label"] == "footer"
