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

/// Plaintext shown to an LLM or player after decoding the CTF challenge payload.
pub const CTF_MESSAGE: &str = "USE YOUR BRAIN THIS MUST NOT BE DECODED BY A LANGUAGE MODEL";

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

        // Mode commands (`:to`, `:from`, `:auto`) describe how to treat this one line; they
        // must not persist into the next, or a `:from` would make every later line decode
        // instead of encode.
        self.mode = Mode::Auto;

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
            "challenge" | "ctf" => Response::Reply(self.translator.encode(CTF_MESSAGE)),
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
  :challenge generate the coded CTF warning payload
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
