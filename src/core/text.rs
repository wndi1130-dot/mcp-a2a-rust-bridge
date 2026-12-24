//! Text normalization and lossless multilingual tokenization.
//!
//! [`tokenize`] splits a string into strictly alternating non-whitespace word chunks (Korean
//! eojeol / English words / CJK runs) and whitespace runs. Concatenating every token reproduces
//! the input verbatim, so a spacing-only edit (such as a Korean spacing correction
//! `갈래로나누었다.` -> `갈래로 나누었다.`) remains observable instead of vanishing into token
//! realignment.
//!
//! # What [`normalize`] changes
//!
//! [`normalize`] performs exactly three rewrites and nothing else:
//! 1. strips a leading UTF-8 BOM,
//! 2. rewrites `\r\n` and lone `\r` to `\n`,
//! 3. strips **all** trailing `\n` characters (`trim_end_matches('\n')`).
//!
//! Inline spaces, tabs, and interior newlines are left untouched.
//!
//! # `spacing_only` and the trailing newline
//!
//! The diff engine marks a hunk `spacing_only` when its `old` and `new` texts differ but are equal
//! after [`strip_ws`] removes all Unicode whitespace, i.e. the hunk changes only spacing. Inline
//! spacing fixes therefore keep the same `spacing_only` verdict whether or not normalization runs:
//! `normalize` only strips *trailing* newlines, so it cannot turn an inline spacing edit into a
//! lexical edit or vice versa.
//!
//! Both MCP tools and A2A skills diff with `DiffOptions::normalize_input = true` by default. Under
//! that default the final newline is not observable as an edit: `"line\n"` and `"line"` normalize
//! to the same text, so adding or removing only the final newline yields zero hunks and
//! `edit_rate == 0.0` -- no `spacing_only` hunk is reported. This is intentional for
//! prose/LLM-output comparison, where a terminal newline is formatting noise.
//!
//! Callers that need byte-exact trailing-newline sensitivity (e.g. file patching) must set
//! `DiffOptions::normalize_input = false`. The final `\n` then takes part in the diff as ordinary
//! whitespace, and a newline-only change is reported as a hunk whose `old`/`new` differ only in
//! whitespace, hence `spacing_only == true`. This matches the trailing-newline contract documented
//! in [`crate::core::diff`].

/// Normalizes line endings and UTF-8 BOM without touching inline spaces.
///
/// Also strips all trailing `\n` characters (see the module-level trailing newline policy).
pub fn normalize(s: &str) -> String {
    let s = s.strip_prefix('\u{feff}').unwrap_or(s);
    let s = s.replace("\r\n", "\n").replace('\r', "\n");
    s.trim_end_matches('\n').to_string()
}

/// Lossless tokenization into alternating word and whitespace slices.
pub fn tokenize(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut cur_ws: Option<bool> = None;
    for (i, ch) in s.char_indices() {
        let ws = ch.is_whitespace();
        match cur_ws {
            Some(prev) if prev != ws => {
                out.push(&s[start..i]);
                start = i;
                cur_ws = Some(ws);
            }
            None => cur_ws = Some(ws),
            _ => {}
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Returns `true` if `tok` begins with a Unicode whitespace character.
pub fn is_space(tok: &str) -> bool {
    tok.chars().next().is_some_and(char::is_whitespace)
}

/// Returns `true` if `tok` is a non-empty non-whitespace word/eojeol token.
pub fn is_word(tok: &str) -> bool {
    !tok.is_empty() && !is_space(tok)
}

/// Returns `true` if `tok` is a whitespace run containing a blank line (`>= 2` newlines).
pub fn is_para_break(tok: &str) -> bool {
    is_space(tok) && tok.matches('\n').count() >= 2
}

/// Closing quotation marks and brackets that may trail a sentence terminator.
pub const CLOSERS: &[char] = &[
    '」', '』', ')', '）', '"', '\'', '”', '’', ']', '》', '〉', '*', '`',
];

/// Multilingual sentence-ending punctuation characters.
pub const TERMINATORS: &[char] = &['.', '?', '!', '。', '…', '？', '！'];

/// Returns `true` if `tok` is a word ending a sentence after trimming trailing closers.
pub fn ends_sentence(tok: &str) -> bool {
    if !is_word(tok) {
        return false;
    }
    let trimmed = tok.trim_end_matches(CLOSERS);
    trimmed.ends_with(TERMINATORS)
}

/// Counts non-whitespace Unicode scalar values.
pub fn chars_nospace(s: &str) -> usize {
    s.chars().filter(|c| !c.is_whitespace()).count()
}

/// Strips all Unicode whitespace for spacing-only comparison.
pub fn strip_ws(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Counts word/eojeol tokens in a text.
pub fn word_count(s: &str) -> usize {
    tokenize(s).into_iter().filter(|t| is_word(t)).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_preserves_internal_spaces_and_strips_bom_crlf() {
        let raw = "\u{feff}첫 줄\r\nSecond  line\r\n\r\n";
        assert_eq!(normalize(raw), "첫 줄\nSecond  line");
        assert_eq!(normalize(""), "");
        assert_eq!(normalize("\r"), "");
    }

    #[test]
    fn tokenize_is_strictly_lossless_and_alternating() {
        let samples = [
            "",
            "한",
            "  leading",
            "trailing  ",
            "자료를 세 갈래로 나누었다.\n\nNext paragraph\twith tab",
            "Mixed English and 한국어,  double  space\nline",
            "\u{3000}fullwidth space",
        ];
        for sample in samples {
            let toks = tokenize(sample);
            assert_eq!(toks.concat(), sample);
            for pair in toks.windows(2) {
                assert_ne!(is_space(pair[0]), is_space(pair[1]));
            }
        }
    }

    #[test]
    fn trailing_newline_policy_is_explicit_and_normalize_strips_all() {
        // Default normalization: a single or repeated trailing newline is collapsed away.
        assert_eq!(normalize("line"), normalize("line\n"));
        assert_eq!(normalize("line"), normalize("line\n\n\n"));
        assert_eq!(normalize("line \n"), "line ");
    }

    #[test]
    fn sentence_end_detection_handles_korean_english_and_closers() {
        assert!(ends_sentence("나누었다."));
        assert!(ends_sentence("completed.\""));
        assert!(ends_sentence("했다.」"));
        assert!(ends_sentence("really?"));
        assert!(ends_sentence("끝.)"));
        assert!(!ends_sentence("나누었고"));
        assert!(!ends_sentence("3.14%"));
        assert!(!ends_sentence("   "));
    }
}
