//! Integration tests for [`leetspeak_translator::training`].

use leetspeak_translator::dico::Dico;
use leetspeak_translator::model::collisions;
use leetspeak_translator::training::build;
use leetspeak_translator::translate::Translator;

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
    for slot in collisions(&dico) {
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
    let slots = collisions(&dico);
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
    let codes: Vec<String> = collisions(&dico)
        .into_iter()
        .map(|slot| slot.code)
        .collect();
    for (features, _) in build(&dico, &translator) {
        assert!(codes.contains(&features.code), "unexpected code");
    }
}
