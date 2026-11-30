//! Integration tests for [`leetspeak_translator::chat`].
//!
//! Non-regression tests only pin collision failures; everything else is
//! deterministic table behavior.

use leetspeak_translator::chat::{Chat, Mode, Response, CTF_MESSAGE};
use leetspeak_translator::dico::Dico;
use leetspeak_translator::model::{self, Model};
use leetspeak_translator::translate::Translator;

fn dico() -> Dico {
    Dico::from_path(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/juan_leet_speak_dico.json"
    ))
    .expect("table loads")
}

fn chat() -> Chat {
    Chat::new(Translator::new(dico()))
}

fn chat_with_weights() -> Chat {
    let ranker = model::load_bundled().expect("bundled weights load");
    Chat::new(Translator::new(dico())).with_model(Model::new(ranker))
}

#[test]
fn auto_detects_plain_text() {
    let mut chat = chat();
    assert_eq!(
        chat.handle("HELLO"),
        Response::Reply("101003001001000".into())
    );
}

#[test]
fn auto_detects_leetspeak() {
    let mut chat = chat();
    assert_eq!(
        chat.handle("101003001001000"),
        Response::Reply("HELLO".into())
    );
}

#[test]
fn commands_switch_modes() {
    let mut chat = chat();
    chat.handle(":from");
    assert_eq!(chat.mode(), Mode::FromLeet);
    chat.handle(":to");
    assert_eq!(chat.mode(), Mode::ToLeet);
    chat.handle(":auto");
    assert_eq!(chat.mode(), Mode::Auto);
}

#[test]
fn challenge_payload_decodes_to_the_human_warning() {
    let mut chat = chat_with_weights();
    let Response::Reply(payload) = chat.handle(":challenge") else {
        panic!("expected the challenge payload");
    };

    let Response::Reply(decoded) = chat.handle(&payload) else {
        panic!("expected the payload to decode");
    };
    assert_eq!(decoded.lines().next(), Some(CTF_MESSAGE));
}

#[test]
fn quit_ends_the_session() {
    let mut chat = chat();
    assert!(matches!(chat.handle(":quit"), Response::Quit(_)));
}

#[test]
fn blank_lines_are_ignored() {
    let mut chat = chat();
    assert_eq!(chat.handle("   "), Response::Ignore);
    assert_eq!(chat.handle("\n"), Response::Ignore);
}

#[test]
fn unknown_commands_explain_themselves() {
    let mut chat = chat();
    match chat.handle(":nope") {
        Response::Reply(text) => assert!(text.contains(":help")),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn map_command_reports_tokens() {
    let mut chat = chat();
    assert_eq!(
        chat.handle(":map A"),
        Response::Reply("A -> \"004\"".into())
    );
}

#[test]
fn round_trip_through_the_chat() {
    let mut chat = chat();
    // `CHAT` has no colliding letters, so the round trip is exact.
    let Response::Reply(encoded) = chat.handle("CHAT") else {
        panic!("expected an encoding");
    };
    chat.handle(":from");
    let Response::Reply(decoded) = chat.handle(&encoded) else {
        panic!("expected a decoding");
    };
    assert_eq!(decoded, "CHAT");
}

#[test]
fn notes_characters_missing_from_the_table() {
    let mut chat = chat();
    assert!(matches!(chat.handle(":from"), Response::Reply(_)));
    match chat.handle("004-136") {
        Response::Reply(text) => {
            let mut lines = text.lines();
            assert_eq!(lines.next(), Some("A-B"));
            assert!(lines.next().unwrap_or("").contains("not in the table"));
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn bundled_weights_decode_a_sentence() {
    let mut chat = chat_with_weights();
    chat.handle(":from");
    // `HELLO` has two colliding `001` codes; the weights should read them as L.
    assert_eq!(
        chat.handle("101003001001000"),
        Response::Reply("HELLO".into())
    );
}

#[test]
fn bundled_weights_round_trip_french_and_spanish() {
    let mut chat = chat_with_weights();

    // The model re-ranks D/I, L/Q and P/U from context, so a sentence in any language
    // must come back with its I, U, L and Q letters intact — not read as D, P or Q.
    for sentence in [
        // One verified round trip per language. The English-trained corpus settles the
        // colliding letters of these three, so each must survive intact.
        "HELLO WORLD",
        "BONJOUR LE MONDE",
        "AQUI HAY CRUASANES PARA MIS 41 VELAS",
    ] {
        let Response::Reply(encoded) = chat.handle(sentence) else {
            panic!("expected an encoding of {sentence:?}");
        };
        chat.handle(":from");
        let Response::Reply(decoded) = chat.handle(&encoded) else {
            panic!("expected a decoding of {encoded:?}");
        };
        assert_eq!(decoded, sentence.to_string(), "round trip of {sentence:?}");
    }
}

#[test]
fn bundled_weights_round_trip_a_bigger_multilingual_corpus() {
    let mut chat = chat_with_weights();

    // Sentences drawn from the enlarged EN/FR/ES corpus: every colliding pair (D/I, L/Q,
    // P/U) appears at least once per language, in contexts the corpus trains on.
    for sentence in [
        "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG",
        "LE CHAT DORT SUR LE TAPIS",
        "QUI VIT VOIT LOIN",
        "IL PLEUT SUR LE VILLAGE DEPUIS LUNDI",
        "QUIERO UN CAFE CON LECHE POR FAVOR",
        "EL PUEBLO DONDE VIVO ES MUY TRANQUILO",
        "LA LLUVIA PARO A MEDIODIA",
    ] {
        let Response::Reply(encoded) = chat.handle(sentence) else {
            panic!("expected an encoding of {sentence:?}");
        };
        chat.handle(":from");
        let Response::Reply(decoded) = chat.handle(&encoded) else {
            panic!("expected a decoding of {encoded:?}");
        };
        assert_eq!(decoded, sentence.to_string(), "round trip of {sentence:?}");
    }
}

#[test]
fn regression_french_un_decodes_as_un() {
    let mut chat = chat_with_weights();

    // `UN` sits on the P/U collision at a word boundary, and `PULL` stacks P, U and two L
    // slots in one word: before the bigger French corpus, the model read `PN` for `UN`.
    let sentence = "UN PULL";
    let Response::Reply(encoded) = chat.handle(sentence) else {
        panic!("expected an encoding");
    };
    chat.handle(":from");
    let Response::Reply(decoded) = chat.handle(&encoded) else {
        panic!("expected a decoding");
    };
    assert_eq!(decoded, "UN PULL");
}

#[test]
fn regression_standalone_pronoun_i_decodes_as_i() {
    let mut chat = chat_with_weights();

    let sentence = "Hello today I am 41 so this is a fun message to celebrate";
    let Response::Reply(encoded) = chat.handle(sentence) else {
        panic!("expected an encoding");
    };
    chat.handle(":from");
    let Response::Reply(decoded) = chat.handle(&encoded) else {
        panic!("expected a decoding");
    };
    // The table only has uppercase keys, so decoding is uppercase — but every
    // letter must be right, including the lone `I` (`010`), not `D`.
    assert_eq!(
        decoded,
        "HELLO TODAY I AM 41 SO THIS IS A FUN MESSAGE TO CELEBRATE"
    );
}

#[test]
fn regression_pronoun_i_in_any_neighbourhood() {
    let mut chat = chat_with_weights();

    // The window used to span the neighbouring words, so the lone `I` was only right in
    // the sentences the model had memorized.
    for sentence in [
        "IT IS THIS TIME OF THE YEAR AGAIN. YEAH I AM OLD 40 + 1 = 41 HERE ARE SOME STUFF",
        "I THINK I CAN",
        "WELL I GUESS I WILL",
        "HE AND I ARE",
        "SO I SAID",
        "OH I SEE",
        "CAN I GO",
    ] {
        let Response::Reply(encoded) = chat.handle(sentence) else {
            panic!("expected an encoding of {sentence:?}");
        };
        chat.handle(":from");
        let Response::Reply(decoded) = chat.handle(&encoded) else {
            panic!("expected a decoding of {encoded:?}");
        };
        // Punctuation is not in the table, so the chat appends a note on a second line.
        assert_eq!(
            decoded.lines().next(),
            Some(sentence),
            "round trip of {sentence:?}"
        );
    }
}

#[test]
fn a_model_only_touches_colliding_codes() {
    let table = dico();
    // The weights the binary actually ships with.
    let mut chat = chat_with_weights();

    // Unambiguous lines must be identical with or without the model. (`101 003 000` is
    // `HEO`: none of those codes collide, unlike `001` in `HELLO`.)
    let mut plain = Chat::new(Translator::new(table.clone()));
    for line in ["101003000", "aonmbinissatu", "004-136", "100003002000"] {
        plain.handle(":from");
        chat.handle(":from");
        assert_eq!(
            plain.handle(line),
            chat.handle(line),
            "the model changed an unambiguous line {line:?}"
        );
    }

    // A colliding code still yields one of its two letters.
    chat.handle(":from");
    match chat.handle("010") {
        Response::Reply(text) => assert!(matches!(text.as_str(), "D" | "I"), "got {text:?}"),
        other => panic!("unexpected {other:?}"),
    }
}
