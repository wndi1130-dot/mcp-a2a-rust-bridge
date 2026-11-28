//! Text normalization and lossless multilingual tokenization.
//!
//! Tokens alternate strictly between non-whitespace word chunks (Korean eojeol / English words /
//! CJK runs) and whitespace runs. Joining all tokens reproduces the input verbatim, allowing
//! spacing-only edits (such as Korean spacing corrections) to be detected without loss.

/// Normalizes line endings and UTF-8 BOM without touching inline spaces.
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
