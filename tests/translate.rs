//! Integration tests for [`leetspeak_translator::translate`].

use leetspeak_translator::dico::Dico;
use leetspeak_translator::translate::Translator;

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
