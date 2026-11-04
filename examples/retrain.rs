//! Regenerates the published model weights.
//!
//! Run with `cargo run --release --example retrain` (release is not required, but the flex
//! backend is much slower in an unoptimized build). It trains the collision ranker on the
//! bundled dictionary and overwrites `weights/ranker.burnpack`, which the library embeds
//! with `include_bytes!` — so the weights are part of the code and no training happens at
//! startup.

use leetspeak_translator::dico::Dico;
use leetspeak_translator::translate::Translator;
use leetspeak_translator::{model, training};

fn main() {
    let root = env!("CARGO_MANIFEST_DIR");
    let dico = Dico::from_path(format!("{root}/juan_leet_speak_dico.json")).expect("table loads");
    let translator = Translator::new(dico.clone());

    let examples = training::build(&dico, &translator);
    println!("training on {} examples...", examples.len());
    let ranker = model::train(&examples, model::DEFAULT_EPOCHS, 42);

    let path = format!("{root}/weights/ranker.burnpack");
    model::save(&ranker, &path).expect("weights save");
    let size = std::fs::metadata(&path).expect("weights exist").len();
    println!("wrote {path} ({size} bytes)");
}
