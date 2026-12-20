//! Canonical structural text cues — DFA-safe Rust port of
//! `paperforge_ocr.semantics.structural_cues` (zero lookarounds).

use std::sync::OnceLock;

use regex::Regex;

/// Canonical uppercase Roman numeral token (scoped case-sensitive inside `(?i)` patterns).
pub const ROMAN_NUMERAL_TOKEN: &str = r"(?-i:I{1,3}|IV|VI{0,3}|IX|X{1,3})";

/// Canonical excluded-frontmatter prefixes (lowercase, matched via `starts_with`).
pub const FRONTMATTER_EXCLUDED_PREFIXES: &[&str] = &[
    "doi",
    "submitted",
    "accepted",
    "published",
    "open access",
    "distributed under",
    "corresponding author",
    "correspondence",
    "academic editor",
    "subjects",
    "article history",
    "received ",
    "available online",
    "contents lists available",
];

// Lookahead-free equivalent of Python `_FIG_NUM` / `_TBL_NUM`.
// Because every consumer uses boolean prefix matching (`is_match`), consuming the
// trailing delimiter character produces identical truth values in pure DFA time.
const FIG_NUM_DFA: &str = r"(?:[sS]?\d+[A-Za-z](?:[\s,.\-–—:\)\]]|$)|[sS]?\d+|(?-i:I{1,3}|IV|VI{0,3}|IX|X{1,3})(?:\s*[:.\|—–-]|\s+[A-Z0-9]|\s*$))";

const BODY_VERB: &str = r"(?:shows?|demonstrates?|illustrates?|presents?|summari[sz]es?|depicts?|reveals?|compares?|indicates?|displays?|lists?|provides?|is\s+shown|was\s+used|can\s+be)\b";

const CAP_NUM: &str = r"(?:[sS]?\d+(?:\s*[-–—,]\s*(?:[sS]?\d+)?[A-Za-z]?|[A-Za-z](?:\s*[-–—,]\s*[A-Za-z])*)?|(?-i:I{1,3}|IV|VI{0,3}|IX|X{1,3}))";

macro_rules! lazy_re {
    ($name:ident, $pat:expr) => {
        pub fn $name() -> &'static Regex {
            static RE: OnceLock<Regex> = OnceLock::new();
            RE.get_or_init(|| Regex::new($pat).expect("valid DFA regex"))
        }
    };
}

pub fn re_fig_cap() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let pat = format!(
            r"(?i)^\s*(?:(?:supplementary|extended\s+data)\s+)?(?:fig(?:ure)?s?\.?|图)\s*{FIG_NUM_DFA}"
        );
        Regex::new(&pat).expect("valid RE_FIG_CAP")
    })
}

pub fn re_tbl_cap() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let pat = format!(
            r"(?i)^\s*(?:(?:supplementary|extended\s+data)\s+)?(?:tables?|tbls?\.?|表|附表|续表)\s*{FIG_NUM_DFA}"
        );
        Regex::new(&pat).expect("valid RE_TBL_CAP")
    })
}

pub fn re_roman_tbl_cap() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let pat = format!(
            r"(?i)^\s*(?:(?:supplementary|extended\s+data)\s+)?(?:tables?|tbls?\.?|表)\s+{ROMAN_NUMERAL_TOKEN}(?:\s*[:.\|—–-]|\s+[A-Z0-9]|\s*$)"
        );
        Regex::new(&pat).expect("valid RE_ROMAN_TBL_CAP")
    })
}

pub fn re_body_verb_after_fig() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let pat = format!(
            r"(?i)^\s*(?:(?:supplementary|extended\s+data)\s+)?(?:fig(?:ure)?s?\.?|tables?|tbls?\.?|图|表)\s*{CAP_NUM}(?:\s*\([a-zA-Z0-9,\s\-–]+\))?\s+{BODY_VERB}"
        );
        Regex::new(&pat).expect("valid RE_BODY_VERB_AFTER_FIG")
    })
}

pub fn re_body_verb_after_tbl() -> &'static Regex {
    re_body_verb_after_fig()
}

lazy_re!(
    re_caption_delim,
    r"(?i)^\s*(?:supplementary\s+|extended\s+data\s+)?(?:figure|fig\.?|figs\.?)\s*(?:[sS]?\d+[a-z]?|(?-i:I{1,3}|IV|VI{0,3}|IX|X{1,3}))\s*[.:|—–-]"
);
lazy_re!(
    re_frontiers_fig,
    r"(?i)^FIGURE\s+(?:\d+[A-Za-z]?|(?-i:I{1,3}|IV|VI{0,3}|IX|X{1,3}))\s*\|\s+.+"
);
lazy_re!(
    re_panel_label,
    r"(?i)^(?:\(?[A-Za-z]\)?[.:]?|(?:Fig(?:ure)?\.?)\s*\d+\s*[-–—.]?\s*[A-Za-z])$"
);
lazy_re!(
    re_fig_desc_open,
    r"(?i)^(?:this\s+fig(?:ure|\.)?|the\s+fig(?:ure|\.)?|fig(?:ure|\.)?\s*(?:\d+|(?-i:I{1,3}|IV|VI{0,3}|IX|X{1,3})))\b"
);
lazy_re!(
    re_in_text_fig_mention,
    r"(?i)\b(?:fig(?:ure|\.|s\.)?\s*[sS]?(\d{1,2})(?:\s*[a-zA-Z])?|图\s*(\d{1,2}))\b"
);
lazy_re!(
    re_in_text_tbl_mention,
    r"(?i)\b(?:tables?|tbl\.?)\s*[sS]?(\d{1,2})\b|表\s*(\d{1,2})"
);

lazy_re!(re_h3_num, r"^\s*\d+\.\d+\.\d+\.?\s+\S");
lazy_re!(re_h2_num, r"^\s*(?:\d+\.\d+\.?\s+\S|[A-Z]\.\s+[A-Z])");
lazy_re!(
    re_h1_num,
    r"^\s*(?:\d+\.?\s+[A-Za-z\u{4e00}-\u{9fff}]|[IVX]{1,4}\.\s+[A-Z]|第[一二三四五六七八九十\d]+[章节篇]|[一二三四五六七八九十]+[、.])"
);
lazy_re!(
    re_top_level_anchor,
    r"(?i)^\s*(?:introduction|background|materials?\s+and\s+methods?|patients?\s+and\s+methods?|methods?|experimental(?:\s+section)?|results?(?:\s+and\s+discussion)?|discussion|conclusions?|summary|acknowledg(?:e)?ments?|references|bibliography|author\s+contributions?|competing\s+interests?|conflict\s+of\s+interest|data\s+availability(?:\s+statement)?|funding|ethics(?:\s+statement)?|目录|缩略语|引言|前言|材料与方法|资料与方法|结果|讨论|结论|参考文献)\s*$"
);
lazy_re!(
    re_backmatter_anchor,
    r"(?i)^\s*(?:acknowledg(?:e)?ments?|author\s+contributions?|competing\s+interests?|conflict\s+of\s+interest|data\s+availability(?:\s+statement)?|funding|ethics(?:\s+statement)?|declarations?|appendix(?:\s+[a-z0-9]+)?|supplementary(?:\s+(?:material|data|information))?|supporting\s+information|致谢|声明|附录)\s*:?\s*$"
);
lazy_re!(
    re_post_ref_section_head,
    r"(?i)^\s*(?:appendix(?:\s+[a-z0-9]+)?|supplementary(?:\s+(?:material|data|information))?|supporting\s+information|declarations?)\s*:?\s*$"
);
lazy_re!(
    re_ref_head,
    r"(?i)^\s*(?:\d+(?:\.\d+)*\.?\s+)?(?:references?(?:\s+and\s+(?:notes?|further\s+reading))?|bibliography|cited\s+references?|works?\s+cited|literature\s+cited|reference\s+list|参考文献)\s*:?\s*$"
);
lazy_re!(
    re_leading_sec_num,
    r"^\s*(?:\d+(?:\.\d+){0,3}\.?|[IVX]{1,4}\.|[A-Z]\.|第[一二三四五六七八九十\d]+[章节篇]|[一二三四五六七八九十]+[、.])\s+"
);

lazy_re!(
    re_preproof,
    r"(?i)^(?:(?:journal\s+)?pre-?proof\b|accepted\s+manuscript\b|just\s+accepted(?:\s+manuscript)?\b)"
);
lazy_re!(
    re_cover_p1_marker,
    r"(?i)(?:pre-?proof|just\s+accepted|accepted\s+manuscript|unedited\s+manuscript|manuscript\s+has\s+been\s+accepted|this\s+is\s+a\s+pdf\s+file\s+of\s+an?\s+(?:unedited\s+)?manuscript)"
);
lazy_re!(
    re_editorial_history,
    r"(?is)^(?:article\s+history\s*:|contents\s+lists\s+available\s+at\b|journal\s+homepage\s*:|received\s+(?:\d{1,2}\s+)?[a-z]+\s+\d{4}\b.{0,120}\b(?:revised|accepted|published|available\s+online)\b)"
);
lazy_re!(
    re_frontmatter_meta,
    r"(?i)^\s*(?:doi\b|article\s+history\b|received\s+\d|revised\s*:|accepted\s*:|available\s+online\b|correspondence\b|corresponding\s+author\b|keywords?\s*:|key\s+words\s*:|journal\s+pre-?proof\b|just\s+accepted\b|accepted\s+manuscript\b|contents\s+lists\s+available\b|journal\s+homepage\s*:|open\s+access\b|关键词\s*[:：]?|关键字\s*[:：]?)"
);

// Macro-zone emission helper regexes matching `evidence/blueprint.py:decode_macro_zones`.
lazy_re!(
    re_abstract_cue,
    r"(?i)^\s*(?:abstract|summary|lay\s+summary|摘要|摘\s*要)\b"
);
lazy_re!(
    re_intro_anchor,
    r"(?i)^\s*(?:1\.?\s+)?(?:introduction|background|引言|前言)\s*$"
);

/// Convert an uppercase Roman numeral string (`I..XXX+`) to `Some(u32)`, or `None` if invalid.
pub fn roman_to_int(roman: &str) -> Option<u32> {
    let s = roman.trim().to_ascii_uppercase();
    if s.is_empty() {
        return None;
    }
    let mut total: i64 = 0;
    let mut prev: i64 = 0;
    for ch in s.chars().rev() {
        let val: i64 = match ch {
            'I' => 1,
            'V' => 5,
            'X' => 10,
            'L' => 50,
            'C' => 100,
            'D' => 500,
            'M' => 1000,
            _ => return None,
        };
        total = if val < prev { total - val } else { total + val };
        prev = val;
    }
    if total > 0 {
        Some(total as u32)
    } else {
        None
    }
}

pub fn has_figure_prefix(text: &str) -> bool {
    re_fig_cap().is_match(text.trim())
}

pub fn has_table_prefix(text: &str) -> bool {
    re_tbl_cap().is_match(text.trim())
}

pub fn is_body_verb_caption(text: &str) -> bool {
    re_body_verb_after_fig().is_match(text.trim())
}

pub fn is_formal_figure_caption(text: &str) -> bool {
    let s = text.trim();
    re_fig_cap().is_match(s) && !re_body_verb_after_fig().is_match(s)
}

pub fn has_formal_table_caption(text: &str) -> bool {
    let s = text.trim();
    re_tbl_cap().is_match(s) && !re_body_verb_after_fig().is_match(s)
}

pub fn is_reference_heading(text: &str) -> bool {
    re_ref_head().is_match(text.trim())
}

pub fn is_preproof_marker(text: &str) -> bool {
    re_preproof().is_match(text.trim())
}

pub fn is_editorial_history_text(text: &str) -> bool {
    re_editorial_history().is_match(text.trim())
}

pub fn is_frontmatter_meta_text(text: &str) -> bool {
    re_frontmatter_meta().is_match(text.trim())
}
