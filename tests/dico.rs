//! Integration tests for [`leetspeak_translator::dico`].

use leetspeak_translator::dico::{Dico, DicoError};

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
    let dico = Dico::from_path(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/juan_leet_speak_dico.json"
    ))
    .expect("the shipped table must load");
    assert_eq!(dico.forward().len(), 36);
}
