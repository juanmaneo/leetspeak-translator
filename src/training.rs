//! Builds training data for [`crate::model`] from the table and a word list.
//!
//! The only thing the model has to decide is which letter a colliding code means, so the
//! generator produces exactly that: every window of plain text that sits on a collision slot,
//! labelled with the letter the word really contains.
//!
//! Windows are cut out of the word itself, so a slot next to `W` in `WORLD` teaches the model
//! that `010` is `D`, while the same slot after `WOR` in `WORLI`-like contexts would teach `I`.
//! Labels come from the words, never from the resolver's default, so the model cannot simply
//! learn to copy the table's priority order.

use crate::dico::Dico;
use crate::model::{Example, Features};
use crate::translate::Translator;

/// A small English corpus. Word statistics are all the model needs.
const WORDS: &[&str] = &[
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "that",
    "for",
    "it",
    "as",
    "was",
    "with",
    "be",
    "by",
    "on",
    "not",
    "he",
    "this",
    "are",
    "or",
    "his",
    "from",
    "at",
    "which",
    "but",
    "have",
    "an",
    "had",
    "they",
    "you",
    "were",
    "their",
    "one",
    "all",
    "we",
    "can",
    "her",
    "has",
    "there",
    "been",
    "if",
    "more",
    "when",
    "will",
    "would",
    "who",
    "so",
    "no",
    "she",
    "other",
    "its",
    "may",
    "what",
    "up",
    "out",
    "them",
    "then",
    "some",
    "could",
    "time",
    "these",
    "two",
    "way",
    "even",
    "new",
    "want",
    "any",
    "made",
    "because",
    "us",
    "after",
    "also",
    "did",
    "many",
    "before",
    "must",
    "through",
    "back",
    "years",
    "where",
    "much",
    "your",
    "know",
    "should",
    "down",
    "see",
    "each",
    "between",
    "both",
    "now",
    "under",
    "never",
    "same",
    "another",
    "while",
    "last",
    "might",
    "great",
    "old",
    "long",
    "little",
    "only",
    "over",
    "such",
    "work",
    "life",
    "day",
    "man",
    "world",
    "year",
    "hand",
    "part",
    "child",
    "eye",
    "woman",
    "place",
    "week",
    "case",
    "point",
    "number",
    "group",
    "problem",
    "fact",
    "hello",
    "rust",
    "burn",
    "code",
    "test",
    "chat",
    "model",
    "train",
    "learn",
    "data",
    "text",
    "word",
    "letter",
    "band",
    "bandit",
    "banana",
    "combat",
    "combo",
    "dice",
    "dial",
    "dinosaur",
    "dip",
    "dull",
    "dummy",
    "dune",
    "icon",
    "ideal",
    "idea",
    "idle",
    "iron",
    "item",
    "upon",
    "upper",
    "unit",
    "union",
    "pose",
    "post",
    "prompt",
    "opus",
    "open",
    "opinion",
    "oboe",
    "hobo",
    "obvious",
    "boy",
    "doom",
    "boom",
    "mood",
    "dad",
    "pill",
    "pipe",
    "pulp",
    "pull",
    "biome",
    "iodine",
    "idiom",
    "biped",
    "public",
    "bubble",
    "doodle",
    "popped",
    "liquid",
    "quick",
    "quiet",
    "quiz",
    "queue",
    "quill",
    "equal",
    "square",
    "quality",
    "picture",
    "simple",
    "system",
    "logic",
    "list",
    "silver",
    "solid",
    "style",
    "level",
    "vivid",
    "wool",
    "pool",
    "loop",
    "lollipop",
    "polish",
    "public",
    "purple",
    "puzzle",
    "uncle",
    "update",
    "upset",
    "urban",
    "usage",
    "usual",
    "lucky",
    "lunch",
    "luxury",
    "pilot",
    "pixel",
    // The pronoun is a word too, and it collides with D.
    "i",
    "am",
    "today",
    "fun",
    "message",
    "celebrate",
    "year",
    "old",
    "happy",
    "love",
];

/// Natural short sentences. Real word order is what teaches the model that a lone `010`
/// between two words is `I`, not `D`.
const SENTENCES: &[&str] = &[
    "HELLO TODAY I AM 41 SO THIS IS A FUN MESSAGE TO CELEBRATE",
    "TODAY I AM 41 YEARS OLD",
    "I AM HAPPY TODAY",
    "THIS IS A FUN MESSAGE",
    "I LOVE YOU",
    "I AM HERE",
    "TODAY IS A GOOD DAY",
    "I SEE YOU",
    "WE ARE HERE TODAY",
    "HELLO WORLD",
    "I AM LEARNING RUST",
    "THIS IS THE WAY",
    "I LIKE THIS MESSAGE",
    "LET US CELEBRATE TODAY",
    "I AM 41 AND THIS IS FUN",
];

/// Builds the labelled dataset for every collision slot of `dico`.
pub fn build(dico: &Dico, translator: &Translator) -> Vec<Example> {
    let collisions = crate::model::collisions(dico);
    let _ = translator;
    let mut examples = Vec::new();

    // Contexts a word can appear in, including the string boundaries: the decoder sees
    // zero-padded windows at the start and end of a line, so the model must be trained on
    // those too.
    let mut sentences: Vec<String> = Vec::new();
    for sentence in SENTENCES {
        sentences.push(sentence.to_string());
    }
    for word in WORDS {
        sentences.push(word.to_uppercase());
    }
    for window in WORDS.windows(2) {
        sentences.push(format!(
            "{} {}",
            window[0].to_uppercase(),
            window[1].to_uppercase()
        ));
    }
    for window in WORDS.windows(3) {
        sentences.push(format!(
            "{} {} {}",
            window[0].to_uppercase(),
            window[1].to_uppercase(),
            window[2].to_uppercase()
        ));
    }

    for sentence in &sentences {
        // Byte offsets of each word within the sentence, so a colliding letter's position
        // can be found exactly.
        let mut word_spans: Vec<(usize, &str)> = Vec::new();
        let mut offset = 0;
        for part in sentence.split(' ') {
            word_spans.push((offset, part));
            offset += part.len() + 1;
        }

        for (start, word) in word_spans {
            for (position, ch) in word.chars().enumerate() {
                let Some(slot) = collisions.iter().find(|slot| slot.letters.contains(&ch)) else {
                    continue;
                };
                let chars: Vec<char> = sentence.chars().collect();
                let at = start + position;
                let class = slot.class_of(ch).expect("the letter is one of the slot's");
                examples.push((Features::build(&slot.code, &chars, at), class));
            }
        }
    }

    examples
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixtures() -> (Dico, Translator) {
        let dico = Dico::from_path(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/juan_leet_speak_dico.json"
        ))
        .expect("table loads");
        let translator = Translator::new(dico.clone());
        (dico, translator)
    }

    #[test]
    fn builds_a_dataset_for_every_colliding_letter() {
        let (dico, translator) = fixtures();
        let examples = build(&dico, &translator);
        assert!(examples.len() > 100, "got {} examples", examples.len());

        // Every slot must appear with both of its classes, otherwise the model cannot
        // learn a preference.
        for slot in crate::model::collisions(&dico) {
            for class in 0..2 {
                let count = examples
                    .iter()
                    .filter(|(features, label)| features.code == slot.code && *label == class)
                    .count();
                assert!(count > 0, "{} class {class} has no examples", slot.code);
            }
        }
    }

    #[test]
    fn only_colliding_letters_are_labelled() {
        let (dico, translator) = fixtures();
        let slots = crate::model::collisions(&dico);
        let examples = build(&dico, &translator);
        assert!(
            examples.iter().all(|(features, label)| {
                slots
                    .iter()
                    .any(|slot| slot.code == features.code && *label < slot.letters.len())
            }),
            "example outside a collision slot"
        );
    }

    #[test]
    fn windows_carry_a_colliding_code() {
        let (dico, translator) = fixtures();
        let codes: Vec<String> = crate::model::collisions(&dico)
            .into_iter()
            .map(|slot| slot.code)
            .collect();
        for (features, _) in build(&dico, &translator) {
            assert!(codes.contains(&features.code), "unexpected code");
        }
    }
}
