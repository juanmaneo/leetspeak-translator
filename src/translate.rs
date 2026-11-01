//! Deterministic translation between plain text and leetspeak.
//!
//! The table has two disjoint halves:
//!
//! * **Letters** encode to fixed-width digit codes (`A` -> `004`, `H` -> `101`).
//! * **Digits** encode to alphabetic words (`1` -> `aon`, `9` -> `doqquz`).
//!
//! Because a code is all digits and a word is all letters, the two kinds never overlap, so both
//! directions are plain lookups. Nothing here is learned or guessed.
//!
//! Encoding is a straight substitution. Decoding splits the input into runs of digits and runs
//! of letters, and maps each run back with the reverse table. The only wrinkle is that the
//! letter codes are not quite injective: the table gives `D` and `I` the same code (`010`), as
//! it does `L`/`Q` (`001`) and `P`/`U` (`011`). A plain decode resolves those to the first
//! letter; [`Translator::decode_with`] lets a caller re-rank them from context.

use std::collections::BTreeMap;

use crate::dico::Dico;
use crate::model::{Collision, Features};

/// Width of the numeric code a letter encodes to.
const CODE_LEN: usize = 3;

/// Result of a translation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translation {
    pub text: String,
    /// Characters that had no entry and were copied through, e.g. punctuation or lowercase.
    pub unknown: usize,
}

impl Translation {
    /// True when every character of the input was represented in the table.
    pub fn is_exact(&self) -> bool {
        self.unknown == 0
    }
}

pub struct Translator {
    dico: Dico,
    /// Code -> the letter it decodes to, after resolving collisions.
    codes: BTreeMap<String, char>,
    /// Digit word -> the digit it decodes to.
    words: BTreeMap<String, char>,
    /// Digit words longest first, for greedy longest-match segmentation of a letter run.
    ///
    /// The words are prefix-free (`aon`, `hok`, ... are prefixes of nothing else), so greedy
    /// longest match is unambiguous and deterministic.
    words_by_length: Vec<(String, char)>,
    /// Code -> the letters it may stand for, for the codes that are not injective.
    collisions: BTreeMap<String, Collision>,
}

impl Translator {
    pub fn new(dico: Dico) -> Self {
        let mut codes = BTreeMap::new();
        let mut words = BTreeMap::new();

        for (key, token) in dico.tokens() {
            if key.is_ascii_digit() {
                words.insert(token.trim().to_lowercase(), *key);
            } else {
                // `or_insert` keeps the first key, and `Dico` iterates in sorted key order, so
                // collisions resolve to the alphabetically first letter: D/I -> D, L/Q -> L,
                // P/U -> P. That choice is fixed and documented in `collisions()`.
                codes.entry(token.clone()).or_insert(*key);
            }
        }

        let mut words_by_length: Vec<(String, char)> = words
            .iter()
            .map(|(word, digit)| (word.clone(), *digit))
            .collect();
        words_by_length.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let collisions = crate::model::collisions(&dico)
            .into_iter()
            .map(|slot| (slot.code.clone(), slot))
            .collect();

        Self {
            dico,
            codes,
            words,
            words_by_length,
            collisions,
        }
    }

    pub fn dico(&self) -> &Dico {
        &self.dico
    }

    /// The codes that several letters share, and which letter decoding picks.
    pub fn collisions(&self) -> Vec<(String, Vec<char>, char)> {
        self.dico
            .collisions()
            .into_iter()
            .filter(|(_, keys)| keys.iter().any(|key| !key.is_ascii_digit()))
            .map(|(token, keys)| {
                let chosen = *self.codes.get(&token).expect("letter code");
                (token, keys, chosen)
            })
            .collect()
    }

    /// Encodes plain text into leetspeak.
    ///
    /// Letters and digits are replaced by their tokens; anything else is copied unchanged.
    pub fn encode(&self, input: &str) -> String {
        let mut out = String::with_capacity(input.len() * 2);
        for ch in input.chars() {
            match self.lookup(ch) {
                Some(token) => out.push_str(token.trim_start()),
                None => out.push(ch),
            }
        }
        out
    }

    /// Decodes leetspeak back into plain text, resolving collisions to the first letter.
    pub fn decode(&self, input: &str) -> Translation {
        self.decode_with(input, |_, _| None)
    }

    /// Decodes leetspeak, asking `choose` which letter each colliding position means.
    ///
    /// `choose` receives the collision slot and the plain text already decoded to its left,
    /// and returns `None` to keep the deterministic default. Without a chooser this is
    /// exactly [`Translator::decode`]; the table still decides everything else.
    pub fn decode_with<F>(&self, input: &str, mut choose: F) -> Translation
    where
        F: FnMut(&Collision, &str) -> Option<char>,
    {
        let mut out = String::with_capacity(input.len() / 2);
        let mut unknown = 0usize;
        let chars: Vec<char> = input.chars().collect();
        let mut index = 0;

        while index < chars.len() {
            let ch = chars[index];
            if ch.is_ascii_digit() {
                // A digit run is a sequence of letter codes, three characters each. Anything
                // left over is text, not a code.
                let end = run_end(&chars, index, char::is_ascii_digit);
                let run: String = chars[index..end].iter().collect();
                for chunk in run.as_bytes().chunks(CODE_LEN) {
                    let code = std::str::from_utf8(chunk).expect("ascii digits");
                    match self.codes.get(code) {
                        Some(letter) => {
                            let chosen = self
                                .collisions
                                .get(code)
                                .and_then(|slot| choose(slot, &out));
                            out.push(chosen.unwrap_or(*letter));
                        }
                        None => {
                            out.push_str(code);
                            unknown += code.len();
                        }
                    }
                }
                index = end;
            } else if ch.is_alphabetic() {
                // A letter run is a sequence of digit words, or prose that was never encoded.
                // The words are prefix-free, so greedy longest match segments it exactly.
                let end = run_end(&chars, index, |c| c.is_alphabetic() && c.is_ascii());
                let run: String = chars[index..end].iter().collect();
                let lower = run.to_lowercase();
                let mut rest = lower.as_str();
                while !rest.is_empty() {
                    match self
                        .words_by_length
                        .iter()
                        .find(|(word, _)| rest.starts_with(word.as_str()))
                    {
                        Some((word, digit)) => {
                            out.push(*digit);
                            rest = &rest[word.len()..];
                        }
                        None => {
                            out.push_str(rest);
                            unknown += rest.chars().count();
                            break;
                        }
                    }
                }
                index = end;
            } else {
                out.push(ch);
                if !ch.is_whitespace() {
                    unknown += 1;
                }
                index += 1;
            }
        }

        Translation { text: out, unknown }
    }

    /// Decodes leetspeak, returning only the text.
    pub fn decode_text(&self, input: &str) -> String {
        self.decode(input).text
    }

    /// The colliding positions of a line, with the plain text around each.
    ///
    /// The line is first decoded with the deterministic default; each colliding code's window
    /// is then cut from that full text, so the model sees the same left-and-right context it
    /// was trained on.
    pub fn ambiguous(&self, input: &str) -> Vec<(Collision, Features)> {
        let mut positions = Vec::new();
        let full = self.decode_with(input, |slot, left| {
            positions.push((slot.clone(), left.chars().count()));
            None
        });
        let text: Vec<char> = full.text.chars().collect();
        positions
            .into_iter()
            .map(|(slot, position)| (slot.clone(), Features::build(&slot.code, &text, position)))
            .collect()
    }

    /// Guesses whether a line is leetspeak rather than plain text.
    ///
    /// A line is leetspeak when it contains a digit word (they do not occur in English), or
    /// when it is a run of letter codes: digit-only, a multiple of the code width, and every
    /// chunk a known code. Plain digits like `123` fail that check and encode as words.
    pub fn looks_like_leetspeak(&self, input: &str) -> bool {
        let lower = input.to_lowercase();
        if self
            .words
            .keys()
            .any(|word| word.len() > 2 && lower.contains(word.as_str()))
        {
            return true;
        }
        if !lower.chars().any(|c| c.is_ascii_digit()) {
            return false;
        }

        let digits: String = lower.chars().filter(|c| c.is_ascii_digit()).collect();
        let total = lower.chars().filter(|c| !c.is_whitespace()).count();
        if digits.len() == total {
            // Pure digits: only leetspeak when they parse as a sequence of letter codes.
            return !digits.is_empty()
                && digits.len() % CODE_LEN == 0
                && digits
                    .as_bytes()
                    .chunks(CODE_LEN)
                    .all(|chunk| self.codes.contains_key(std::str::from_utf8(chunk).unwrap()));
        }

        digits.len() * 2 >= total
    }

    fn lookup(&self, ch: char) -> Option<&str> {
        self.dico.token_for(ch).or_else(|| {
            // Lowercase input maps through its uppercase key.
            if ch.is_ascii_lowercase() {
                self.dico.token_for(ch.to_ascii_uppercase())
            } else {
                None
            }
        })
    }
}

/// End of the run of characters from `start` that satisfy `pred`.
fn run_end(chars: &[char], start: usize, pred: impl Fn(&char) -> bool) -> usize {
    let mut end = start;
    while end < chars.len() && pred(&chars[end]) {
        end += 1;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    fn translator() -> Translator {
        Translator::new(
            Dico::from_path(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/juan_leet_speak_dico.json"
            ))
            .expect("table loads"),
        )
    }

    #[test]
    fn encodes_letters() {
        let t = translator();
        assert_eq!(t.encode("HELLO"), "101003001001000");
        assert_eq!(t.encode("WORLD"), "024000002001010");
    }

    #[test]
    fn encodes_digits_as_words() {
        let t = translator();
        assert_eq!(t.encode("1"), "aon");
        assert_eq!(t.encode("123"), "aonmbinissatu");
        assert_eq!(t.encode("0"), "chusaq");
    }

    #[test]
    fn decodes_letters() {
        let t = translator();
        assert_eq!(t.decode_text("101003001001000"), "HELLO");
        assert_eq!(t.decode_text("024000002"), "WOR");
    }

    #[test]
    fn decodes_digit_words() {
        let t = translator();
        assert_eq!(t.decode_text("aonmbinissatu"), "123");
        assert_eq!(t.decode_text("aon"), "1");
    }

    #[test]
    fn round_trips_except_where_the_table_collides() {
        let t = translator();
        let colliding = ['D', 'I', 'L', 'Q', 'P', 'U'];

        for letter in 'A'..='Z' {
            let encoded = t.encode(&letter.to_string());
            let decoded = t.decode_text(&encoded);
            if colliding.contains(&letter) {
                assert_eq!(decoded.len(), 1, "{letter} decodes to one letter");
            } else {
                assert_eq!(decoded, letter.to_string(), "round trip of {letter}");
            }
        }

        for digit in '0'..='9' {
            let encoded = t.encode(&digit.to_string());
            assert_eq!(
                t.decode_text(&encoded),
                digit.to_string(),
                "round trip of {digit}"
            );
        }
    }

    #[test]
    fn round_trips_exact_words() {
        let t = translator();
        for word in [
            "HELLO",
            "WORLD",
            "ABCEFGHJKMNORSTVWXYZ",
            "123",
            "0123456789",
            "ABC 123",
        ] {
            let encoded = t.encode(word);
            assert_eq!(
                t.decode_text(&encoded),
                word,
                "round trip of {word} via {encoded:?}"
            );
        }
    }

    #[test]
    fn collisions_resolve_to_the_first_letter() {
        let t = translator();
        assert_eq!(t.decode_text("010"), "D");
        assert_eq!(t.decode_text("011"), "P");
        assert_eq!(t.decode_text("001"), "L");

        let collisions = t.collisions();
        assert_eq!(collisions.len(), 3);
    }

    #[test]
    fn a_chooser_can_override_a_collision() {
        let t = translator();
        let decoded = t.decode_with("010", |_, _| Some('I'));
        assert_eq!(decoded.text, "I");
        assert_eq!(t.decode_text("010"), "D");
    }

    #[test]
    fn ambiguous_reports_each_colliding_position() {
        let t = translator();
        // `010` collides (D/I), `003` and `000` do not.
        let slots = t.ambiguous("010003000");
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].0.code, "010");
        assert_eq!(slots[0].0.letters, ['D', 'I']);
        // `010` and both `001`s collide; `101 003 000` does not.
        assert_eq!(t.ambiguous("010001001").len(), 3);
        assert!(t.ambiguous("101003000").is_empty());
    }

    #[test]
    fn keeps_unknown_characters() {
        let t = translator();
        assert_eq!(t.encode("A-B"), "004-136");
        assert_eq!(t.decode_text("004-136"), "A-B");
        assert!(!t.decode("004-136").is_exact());
    }

    #[test]
    fn lowercase_encodes_like_uppercase() {
        let t = translator();
        assert_eq!(t.encode("hello"), "101003001001000");
    }

    #[test]
    fn detects_leetspeak() {
        let t = translator();
        assert!(t.looks_like_leetspeak("101003001001000"));
        assert!(t.looks_like_leetspeak("004 aon"));
        assert!(!t.looks_like_leetspeak("hello there"));
        // Plain digits are not letter codes, so they encode rather than decode.
        assert!(!t.looks_like_leetspeak("123"));
        assert!(!t.looks_like_leetspeak("42"));
        // A digit run that is not a sequence of codes is not leetspeak either.
        assert!(!t.looks_like_leetspeak("123456"));
    }

    #[test]
    fn empty_input_is_empty() {
        let t = translator();
        assert_eq!(t.encode(""), "");
        assert_eq!(t.decode_text(""), "");
    }
}
