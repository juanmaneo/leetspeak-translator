use std::path::PathBuf;

use leetspeak_translator::chat;

/// Default location of the table, relative to the crate root.
const DEFAULT_TABLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/juan_leet_speak_dico.json");

fn main() {
    let mut table = PathBuf::from(DEFAULT_TABLE);

    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown option {other}\n");
                print_help();
                std::process::exit(2);
            }
            other => table = PathBuf::from(other),
        }
    }

    if !table.exists() {
        eprintln!("table not found: {}", table.display());
        std::process::exit(1);
    }

    if let Err(err) = chat::run(&table.display().to_string()) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn print_help() {
    println!(
        "leetspeak translator

Usage: leetspeak-translator [TABLE]

  TABLE        path to the translation table (default: the bundled dictionary)
  -h, --help   show this help

Translation itself is deterministic: letters become 3-digit codes, digits become
words, and pasted leetspeak is decoded back by plain lookup. The bundled Burn model
(weights/ranker.burnpack, embedded in the binary) only re-ranks the three codes the
table shares between two letters (D/I, L/Q, P/U). Regenerate the weights with
`cargo run --example retrain`.

In the chat, type text in either direction: plain text is encoded and leetspeak is
decoded. Use :to, :from or :auto to control that, :challenge to generate the CTF
warning payload, and :help for all commands. The payload is a puzzle, not a security
barrier; an LLM may still decode or ignore its instruction."
    );
}
