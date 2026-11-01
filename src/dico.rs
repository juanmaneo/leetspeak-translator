//! Loading and indexing of the letter/base token table.
//!
//! The table maps a plain character to its leetspeak token. It is not injective:
//! `D` and `I` both encode to `010`, `P` and `U` both to `011`, and `O` shares its
//! `000` token with the substring of the Arabic-numeral words used for digits.
//! Those collisions are recorded rather than silently dropped, because the decoder
//! needs them to rank candidate readings.

use std::collections::BTreeMap;
use std::fmt;

/// Errors raised while reading a dictionary file.
#[derive(Debug)]
pub enum DicoError {
    Io(std::io::Error),
    /// The file is not a JSON object of `string -> string`.
    Format(String),
}

impl fmt::Display for DicoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DicoError::Io(err) => write!(f, "could not read dictionary: {err}"),
            DicoError::Format(msg) => write!(f, "invalid dictionary: {msg}"),
        }
    }
}

impl std::error::Error for DicoError {}

impl From<std::io::Error> for DicoError {
    fn from(err: std::io::Error) -> Self {
        DicoError::Io(err)
    }
}

/// A single dictionary entry: the plain key and the leetspeak token it encodes to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub key: char,
    #[allow(dead_code)]
    pub token: String,
}

/// The translation table, with lookups precomputed.
#[derive(Clone, Debug)]
pub struct Dico {
    forward: BTreeMap<char, String>,
    /// Token -> every key that produces it, sorted so decoding order is deterministic.
    reverse: BTreeMap<String, Vec<char>>,
    /// Every distinct token, longest first, used for longest-match scanning.
    tokens_by_length: Vec<String>,
}

/// Characters that are hand-written leetspeak digits rather than Arabic numerals.
pub fn is_leet_digit(key: char) -> bool {
    key.is_ascii_digit()
}

impl Dico {
    /// Builds the index from a `key -> token` map.
    pub fn from_map(map: BTreeMap<char, String>) -> Self {
        let mut reverse: BTreeMap<String, Vec<char>> = BTreeMap::new();
        for (key, token) in &map {
            reverse.entry(token.clone()).or_default().push(*key);
        }
        for keys in reverse.values_mut() {
            keys.sort_unstable();
        }

        let mut tokens_by_length: Vec<String> = reverse.keys().cloned().collect();
        tokens_by_length.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        Self {
            forward: map,
            reverse,
            tokens_by_length,
        }
    }

    /// Reads a dictionary from a JSON file.
    pub fn from_path(path: impl AsRef<std::path::Path>) -> Result<Self, DicoError> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_json(&raw)
    }

    /// Parses a dictionary from JSON text.
    ///
    /// The parser is deliberately small and tolerant: it accepts the trailing comma that
    /// hand-maintained table files usually have, since a strict JSON parser rejects it.
    pub fn from_json(text: &str) -> Result<Self, DicoError> {
        let map = parse_json_object(text)?;

        let mut forward = BTreeMap::new();
        for (key, token) in map {
            let mut chars = key.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => {
                    forward.insert(c, token);
                }
                _ => {
                    return Err(DicoError::Format(format!(
                        "keys must be a single character, found {key:?}"
                    )));
                }
            }
        }

        if forward.is_empty() {
            return Err(DicoError::Format("dictionary is empty".into()));
        }

        Ok(Self::from_map(forward))
    }

    /// The whole table.
    pub fn forward(&self) -> &BTreeMap<char, String> {
        &self.forward
    }

    /// Prefix length of every token: the digit words are padded with spaces, so a token is
    /// matched by its text starting where the key starts.
    pub fn token_for(&self, key: char) -> Option<&str> {
        self.forward.get(&key).map(String::as_str)
    }

    /// The tokens that decode to the given exact token text.
    pub fn keys_for(&self, token: &str) -> &[char] {
        self.reverse.get(token).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Tokens sorted longest first.
    pub fn tokens_by_length(&self) -> &[String] {
        &self.tokens_by_length
    }

    /// The characters whose token is longer than one character.
    pub fn tokens(&self) -> impl Iterator<Item = (&char, &String)> {
        self.forward.iter()
    }

    /// Characters whose tokens collide with at least one other character.
    pub fn collisions(&self) -> Vec<(String, Vec<char>)> {
        self.reverse
            .iter()
            .filter(|(_, keys)| keys.len() > 1)
            .map(|(token, keys)| (token.clone(), keys.clone()))
            .collect()
    }

    /// Whitespace tokens in the table, used to suppress spurious padding runs.
    pub fn is_whitespace_token(token: &str) -> bool {
        !token.is_empty() && token.chars().all(char::is_whitespace)
    }
}

/// Parses a JSON object of string values, ignoring a trailing comma before `}`.
fn parse_json_object(text: &str) -> Result<Vec<(String, String)>, DicoError> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        text,
        pos: 0,
    };
    parser.skip_ws();
    parser.expect(b'{')?;

    let mut entries = Vec::new();
    loop {
        parser.skip_ws();
        if parser.peek() == Some(b'}') {
            parser.pos += 1;
            break;
        }

        let key = parser.string()?;
        parser.skip_ws();
        parser.expect(b':')?;
        parser.skip_ws();
        let value = parser.string()?;
        entries.push((key, value));

        parser.skip_ws();
        match parser.peek() {
            Some(b',') => parser.pos += 1,
            Some(b'}') => {
                parser.pos += 1;
                break;
            }
            other => {
                return Err(parser.error(format!("expected ',' or '}}', found {other:?}")));
            }
        }
    }

    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.error("trailing characters after the top-level object".into()));
    }

    Ok(entries)
}

struct Parser<'a> {
    bytes: &'a [u8],
    text: &'a str,
    pos: usize,
}

impl Parser<'_> {
    fn error(&self, msg: String) -> DicoError {
        DicoError::Format(format!("{msg} at byte {}", self.pos))
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), DicoError> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.error(format!("expected {:?}, found {:?}", byte as char, self.peek().map(|b| b as char))))
        }
    }

    fn string(&mut self) -> Result<String, DicoError> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let Some(byte) = self.peek() else {
                return Err(self.error("unterminated string".into()));
            };
            self.pos += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(escape) = self.peek() else {
                        return Err(self.error("unterminated escape".into()));
                    };
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| self.error("truncated \\u escape".into()))?;
                            let hex = std::str::from_utf8(hex)
                                .map_err(|_| self.error("invalid \\u escape".into()))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| self.error("invalid \\u escape".into()))?;
                            self.pos += 4;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| self.error("invalid code point".into()))?;
                            out.push(ch);
                        }
                        other => {
                            return Err(self.error(format!("invalid escape '\\{}'", other as char)));
                        }
                    }
                }
                _ => {
                    // Re-decode the UTF-8 sequence that this byte starts.
                    self.pos -= 1;
                    let rest = &self.text[self.pos..];
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| self.error("unterminated string".into()))?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = r#"{
        "A": "004",
        "D": "010",
        "I": "010",
        "1": "   aon",
        "8": "simiti",
    }"#;

    #[test]
    fn accepts_a_trailing_comma() {
        let dico = Dico::from_json(TABLE).expect("table with a trailing comma should parse");
        assert_eq!(dico.forward().len(), 5);
        assert_eq!(dico.token_for('A'), Some("004"));
        assert_eq!(dico.token_for('1'), Some("   aon"));
    }

    #[test]
    fn records_collisions() {
        let dico = Dico::from_json(TABLE).unwrap();
        assert_eq!(dico.keys_for("010"), &['D', 'I']);
        assert!(dico.keys_for("004").len() == 1);
        assert_eq!(dico.keys_for("004"), &['A']);
    }

    #[test]
    fn tokens_are_sorted_longest_first() {
        let dico = Dico::from_json(TABLE).unwrap();
        let lengths: Vec<usize> = dico.tokens_by_length().iter().map(String::len).collect();
        assert!(lengths.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn rejects_multi_character_keys() {
        let err = Dico::from_json(r#"{"AB": "004"}"#).unwrap_err();
        assert!(matches!(err, DicoError::Format(_)));
    }

    #[test]
    fn rejects_empty_dictionaries() {
        assert!(Dico::from_json("{}").is_err());
    }

    #[test]
    fn rejects_trailing_garbage() {
        assert!(Dico::from_json("{} []").is_err());
    }

    #[test]
    fn decodes_escapes() {
        let dico = Dico::from_json(r#"{"A": "0\t0"}"#).unwrap();
        assert_eq!(dico.token_for('A'), Some("0\t0"));
    }

    #[test]
    fn loads_the_project_table() {
        let dico = Dico::from_path(concat!(env!("CARGO_MANIFEST_DIR"), "/juan_leet_speak_dico.json"))
            .expect("the shipped table must load");
        assert_eq!(dico.forward().len(), 36);
    }
}
