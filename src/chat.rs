//! A chat interface around the translator.
//!
//! Input is read line by line, like a chat prompt. Each line is auto-detected as plain text
//! or leetspeak, so pasting either direction just works:
//!
//! ```text
//! > HELLO WORLD
//! 101003001001000 024000002001010
//! > 101003001001000 024000002001010
//! HELLO WORLD
//! ```
//!
//! Commands start with `:`.

use std::io::{self, BufRead, Write};

use crate::dico::Dico;
use crate::model::{self, Model};
use crate::translate::{Translation, Translator};

/// Which way a line is translated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Decide per line.
    Auto,
    /// Always plain text to leetspeak.
    ToLeet,
    /// Always leetspeak to plain text.
    FromLeet,
}

/// What the chat should do with a line of input.
#[derive(Debug, PartialEq, Eq)]
pub enum Response {
    /// Print this text.
    Reply(String),
    /// Print a notice, then stop.
    Quit(String),
    /// Nothing to print.
    Ignore,
}

/// The translator, plus the optional model that re-ranks colliding codes.
pub struct Chat {
    translator: Translator,
    model: Option<Model>,
    mode: Mode,
}

impl Chat {
    pub fn new(translator: Translator) -> Self {
        Self {
            translator,
            model: None,
            mode: Mode::Auto,
        }
    }

    /// Attaches a model that resolves colliding codes from context.
    pub fn with_model(mut self, model: Model) -> Self {
        self.model = Some(model);
        self
    }

    pub fn model(&self) -> Option<&Model> {
        self.model.as_ref()
    }

    pub fn translator(&self) -> &Translator {
        &self.translator
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Handles one line of chat input.
    pub fn handle(&mut self, line: &str) -> Response {
        let line = line.trim_end_matches(['\r', '\n']);

        if let Some(command) = line.trim().strip_prefix(':') {
            return self.command(command);
        }

        if line.trim().is_empty() {
            return Response::Ignore;
        }

        let to_leet = match self.mode {
            Mode::ToLeet => true,
            Mode::FromLeet => false,
            Mode::Auto => !self.translator.looks_like_leetspeak(line),
        };

        if to_leet {
            Response::Reply(self.translator.encode(line))
        } else {
            let Translation { mut text, unknown } = match &self.model {
                Some(model) => {
                    // Collect every colliding position in one pass, then let the model pick.
                    let slots = self.translator.ambiguous(line);
                    let chosen = model.resolver().resolve(&slots);
                    let mut chosen = chosen.into_iter();
                    self.translator.decode_with(line, |_, _| chosen.next())
                }
                None => self.translator.decode(line),
            };

            if unknown > 0 {
                text.push_str("\n(kept some characters that are not in the table)");
            }
            Response::Reply(text)
        }
    }

    fn command(&mut self, command: &str) -> Response {
        let mut parts = command.split_whitespace();
        let name = parts.next().unwrap_or("").to_ascii_lowercase();

        match name.as_str() {
            "quit" | "exit" | "q" => Response::Quit(String::new()),
            "help" | "h" | "?" => Response::Reply(help_text().to_string()),
            "to" | "leet" | "encode" => {
                self.mode = Mode::ToLeet;
                Response::Reply("mode: plain text -> leetspeak".into())
            }
            "from" | "plain" | "decode" => {
                self.mode = Mode::FromLeet;
                Response::Reply("mode: leetspeak -> plain text".into())
            }
            "auto" => {
                self.mode = Mode::Auto;
                Response::Reply("mode: automatic".into())
            }
            "table" => Response::Reply(table_text(self.translator.dico())),
            "map" => {
                // `:map <char>` shows what a character encodes to.
                match parts.next() {
                    Some(arg) => match arg.chars().next().and_then(|c| {
                        self.translator
                            .dico()
                            .token_for(c)
                            .map(|token| (c, token.to_string()))
                    }) {
                        Some((ch, token)) => Response::Reply(format!("{ch} -> {token:?}")),
                        None => Response::Reply(format!("no table entry for {arg:?}")),
                    },
                    None => Response::Reply("usage: :map <char>".into()),
                }
            }
            "" => Response::Ignore,
            other => Response::Reply(format!("unknown command :{other} (try :help)")),
        }
    }
}

fn help_text() -> &'static str {
    "leetspeak translator — type text to translate, or a command:
  :to        plain text -> leetspeak
  :from      leetspeak -> plain text
  :auto      detect the direction per line (default)
  :table     show the translation table
  :map <c>   show what one character encodes to
  :help      this message
  :quit      leave"
}

fn table_text(dico: &Dico) -> String {
    let mut out = String::from("key -> token\n");
    for (key, token) in dico.tokens() {
        out.push_str(&format!("  {key} -> {token:?}\n"));
    }
    let collisions = dico.collisions();
    if !collisions.is_empty() {
        out.push_str("shared tokens:\n");
        for (token, keys) in collisions {
            out.push_str(&format!("  {token:?} <- {keys:?}\n"));
        }
    }
    out
}

/// Loads the table and the published model weights, then runs the chat.
pub fn run(table_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let dico = Dico::from_path(table_path)?;
    println!("loaded {} entries from {table_path}", dico.forward().len());

    let ranker = model::load_bundled()?;
    let collisions = model::collisions(&dico);
    println!(
        "loaded {} colliding codes from the bundled weights",
        collisions.len()
    );

    let mut chat = Chat::new(Translator::new(dico)).with_model(Model::new(ranker));

    println!("type text to translate, :help for commands\n");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("> ");
        stdout.flush()?;

        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }

        match chat.handle(&line) {
            Response::Reply(text) => {
                if !text.is_empty() {
                    println!("{text}");
                }
            }
            Response::Quit(message) => {
                if !message.is_empty() {
                    println!("{message}");
                }
                break;
            }
            Response::Ignore => {}
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let ranker = model::load_bundled().expect("bundled weights load");
        let mut chat = Chat::new(Translator::new(dico())).with_model(Model::new(ranker));
        chat.handle(":from");
        // `HELLO` has two colliding `001` codes; the weights should read them as L.
        assert_eq!(
            chat.handle("101003001001000"),
            Response::Reply("HELLO".into())
        );
    }

    #[test]
    fn regression_standalone_pronoun_i_decodes_as_i() {
        let ranker = model::load_bundled().expect("bundled weights load");
        let mut chat = Chat::new(Translator::new(dico())).with_model(Model::new(ranker));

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
    fn a_model_only_touches_colliding_codes() {
        let table = dico();
        // The weights the binary actually ships with.
        let ranker = model::load_bundled().expect("bundled weights load");
        let mut chat = Chat::new(Translator::new(table.clone())).with_model(Model::new(ranker));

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
}
