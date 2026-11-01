//! A small Burn model that wraps the deterministic translator.
//!
//! Encoding is a pure substitution and decoding is a pure lookup — the table is enough for
//! both, so the model has nothing to learn there. What it does own is the one thing the table
//! cannot settle on its own: the letters that share a code (`D`/`I` -> `010`, `L`/`Q` -> `001`,
//! `P`/`U` -> `011`). The decoder resolves those to the first letter; this model re-ranks the
//! two candidates of each collision slot from the neighbouring plain text.
//!
//! It is a character-level residual MLP: a sliding window of the decoded plain text is hashed
//! into one-hot features, and a small network predicts which side of the collision each slot
//! takes. Training data is generated from the table plus a built-in word list, so the model is
//! self-contained and trains in a second on the pure-Rust `flex` backend.
//!
//! The model never changes a deterministic result: it only chooses between letters that
//! already share a code. Its weights are trained once (see `examples/retrain.rs`) and
//! published with the code as `weights/ranker.burnpack`, so startup just loads them —
//! there is no training at runtime.

use std::collections::HashMap;

use burn::config::Config;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::{Int, Tensor};
use burn::store::{ModuleRecord, RecordError};
use burn::tensor::activation::relu;
use burn::tensor::{Bytes, Device, TensorData};

use crate::dico::Dico;

/// The trained weights, embedded into the binary. Regenerate with
/// `cargo run --example retrain`.
pub const BUNDLED_WEIGHTS: &[u8] = include_bytes!("../weights/ranker.burnpack");

/// Characters kept on each side of a collision slot.
pub const CONTEXT: usize = 6;

/// Unicode offset of the first representable character.
const ALPHABET_START: u32 = 0x20;
/// Number of representable characters (ASCII printable).
const ALPHABET_LEN: u32 = 0x5f;

/// Vocabulary size: index 0 is padding, then every printable ASCII character.
pub const VOCAB: usize = ALPHABET_LEN as usize + 1;

/// Index of `ch` in the window encoding; `0` for anything outside printable ASCII.
pub fn index_of(ch: char) -> usize {
    let code = ch as u32;
    if (ALPHABET_START..ALPHABET_START + ALPHABET_LEN).contains(&code) {
        (code - ALPHABET_START) as usize + 1
    } else {
        0
    }
}

/// A code that several letters share.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Collision {
    /// The shared code, e.g. `010`.
    pub code: String,
    /// The letters that code can mean, in decoding order.
    pub letters: [char; 2],
}

impl Collision {
    /// The class index of `letter` within this slot.
    pub fn class_of(&self, letter: char) -> Option<usize> {
        self.letters
            .iter()
            .position(|candidate| *candidate == letter)
    }
}

/// The collision slots, discovered from the table rather than hard-coded.
pub fn collisions(dico: &Dico) -> Vec<Collision> {
    dico.collisions()
        .into_iter()
        .filter_map(|(code, keys)| {
            // Only letter codes collide; digit words are all distinct.
            if code.chars().any(|ch| !ch.is_ascii_digit()) || keys.len() != 2 {
                return None;
            }
            // Sort so the pair matches the decoder's alphabetical priority order.
            let mut letters = [keys[0], keys[1]];
            letters.sort_unstable();
            Some(Collision { code, letters })
        })
        .collect()
}

/// A window of plain text, one-hot encoded for the model.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Features {
    /// The colliding code this window sits on.
    pub code: String,
    /// `2 * CONTEXT` vocabulary indices: left context reversed, then right context.
    pub window: [usize; CONTEXT * 2],
}

impl Features {
    /// Features for a colliding code at `position` of `text`.
    pub fn build(code: &str, text: &[char], position: usize) -> Self {
        let mut window = [0usize; CONTEXT * 2];
        for (slot, offset) in (0..CONTEXT).enumerate() {
            if let Some(ch) = position.checked_sub(offset + 1).map(|i| text[i]) {
                window[slot] = index_of(ch);
            }
        }
        for (slot, offset) in (0..CONTEXT).enumerate() {
            if let Some(ch) = text.get(position + offset + 1) {
                window[CONTEXT + slot] = index_of(*ch);
            }
        }
        Self {
            code: code.to_string(),
            window,
        }
    }

    /// Flattens the window into `2 * CONTEXT * VOCAB` one-hot features.
    pub fn one_hot(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; CONTEXT * 2 * VOCAB];
        for (slot, index) in self.window.iter().enumerate() {
            out[slot * VOCAB + index] = 1.0;
        }
        out
    }
}

/// One training example: a window and the class index of the correct letter within its slot.
pub type Example = (Features, usize);

/// Model configuration.
#[derive(Config, Debug)]
pub struct RankerConfig {
    #[config(default = 128)]
    pub hidden: usize,
}

impl RankerConfig {
    /// Builds an untrained model on `device`.
    pub fn init_model(&self, device: &Device) -> Ranker {
        Ranker {
            hidden: LinearConfig::new(CONTEXT * 2 * VOCAB, self.hidden).init(device),
            output: LinearConfig::new(self.hidden, 2).init(device),
        }
    }
}

/// Scores the two readings of a collision slot.
#[derive(Module, Debug)]
pub struct Ranker {
    hidden: Linear,
    output: Linear,
}

impl Ranker {
    /// Logits for "first reading" vs "second reading".
    ///
    /// `one_hot` is `[batch, 2 * CONTEXT * VOCAB]`; the result is `[batch, 2]`.
    pub fn forward(&self, one_hot: Tensor<2>) -> Tensor<2> {
        self.output.forward(relu(self.hidden.forward(one_hot)))
    }
}

/// Converts model logits into a letter choice.
pub struct Model {
    ranker: Ranker,
    device: Device,
}

impl Model {
    pub fn new(ranker: Ranker) -> Self {
        Self {
            ranker,
            device: Device::default(),
        }
    }

    /// Scores every collision slot at once.
    ///
    /// `slots` pairs a slot with the features around it. Returns, per slot, which of the two
    /// letters the model prefers.
    pub fn choose(&self, slots: &[(Collision, Features)]) -> Vec<char> {
        if slots.is_empty() {
            return Vec::new();
        }

        let mut features = Vec::with_capacity(slots.len() * CONTEXT * 2 * VOCAB);
        for (_, window) in slots {
            features.extend(window.one_hot());
        }

        let batch = slots.len();
        let input: Tensor<2> = Tensor::from_data(
            TensorData::new(features, [batch, CONTEXT * 2 * VOCAB]),
            &self.device,
        );
        let logits: Vec<f32> = self
            .ranker
            .forward(input)
            .into_data()
            .try_to_vec()
            .expect("two floats per slot");

        slots
            .iter()
            .enumerate()
            .map(|(row, (slot, _))| {
                let first = logits[row * 2];
                let second = logits[row * 2 + 1];
                if second > first {
                    slot.letters[1]
                } else {
                    slot.letters[0]
                }
            })
            .collect()
    }

    /// Caches decoded windows so repeated words stay consistent and fast.
    pub fn resolver(&self) -> Resolver<'_> {
        Resolver {
            model: self,
            cache: HashMap::new(),
        }
    }
}

/// Memoized letter choice for collision slots during a decode.
pub struct Resolver<'a> {
    model: &'a Model,
    cache: HashMap<Features, char>,
}

impl Resolver<'_> {
    /// Decides the letter for every colliding position, in order.
    pub fn resolve(&mut self, slots: &[(Collision, Features)]) -> Vec<char> {
        let missing: Vec<(Collision, Features)> = slots
            .iter()
            .cloned()
            .filter(|(_, features)| !self.cache.contains_key(features))
            .collect();

        if !missing.is_empty() {
            let chosen = self.model.choose(&missing);
            for ((_, features), letter) in missing.into_iter().zip(chosen) {
                self.cache.insert(features, letter);
            }
        }

        slots
            .iter()
            .map(|(_, features)| self.cache[features])
            .collect()
    }
}

/// Default number of passes over the training set.
pub const DEFAULT_EPOCHS: usize = 30;

/// Trains a ranker on `examples`, deterministically for a given `seed`.
pub fn train(examples: &[Example], epochs: usize, seed: u64) -> Ranker {
    let device = Device::default().autodiff();
    device.seed(seed);

    let config = RankerConfig::new();
    let mut model = config.init_model(&device);
    let mut optimizer = AdamConfig::new().init();

    if examples.is_empty() {
        return model.valid();
    }

    let batch = examples.len();
    let mut features = Vec::with_capacity(batch * CONTEXT * 2 * VOCAB);
    let mut labels = Vec::with_capacity(batch);
    for (window, class) in examples {
        features.extend(window.one_hot());
        labels.push(*class as i64);
    }
    let input: Tensor<2> = Tensor::from_data(
        TensorData::new(features, [batch, CONTEXT * 2 * VOCAB]),
        &device,
    );
    // Targets are class indices; `one_hot` lifts them to the distributions the loss expects.
    let targets: Tensor<1, Int> = Tensor::from_data(TensorData::new(labels, [batch]), &device);

    for _ in 0..epochs {
        let logits = model.forward(input.clone());
        let probs = targets.clone().one_hot::<2>(2).float();
        let loss = burn::tensor::loss::cross_entropy_with_logits(logits, probs);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(0.05, model, grads);
    }

    model.valid()
}

/// Saves trained weights to a burnpack file.
pub fn save(ranker: &Ranker, path: impl AsRef<std::path::Path>) -> Result<(), RecordError> {
    ranker.clone().save_file(path)
}

/// Loads the weights published with the code into a fresh model.
///
/// The record is validated against the current architecture, so a stale weights file
/// fails loudly instead of silently mis-decoding.
pub fn load_bundled() -> Result<Ranker, RecordError> {
    let device = Device::default();
    let record = ModuleRecord::from_bytes(Bytes::from_bytes_vec(BUNDLED_WEIGHTS.to_vec()))?;
    RankerConfig::new()
        .init_model(&device)
        .try_load_record(record)
}
