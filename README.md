# leetspeak-translator

[![CI](https://github.com/juanmaneo/leetspeak-translator/actions/workflows/ci.yml/badge.svg)](https://github.com/juanmaneo/leetspeak-translator/actions/workflows/ci.yml) [![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

A chat-style translator between plain text and the leetspeak dialect of
[`juan_leet_speak_dico.json`](juan_leet_speak_dico.json), written in Rust with
[Burn](https://burn.dev).

## How it works

The table has two disjoint halves, so translation is **deterministic** — no
model is needed for it:

* letters encode to fixed-width digit codes (`A` -> `004`, `H` -> `101`)
* digits encode to alphabetic words (`1` -> `aon`, `9` -> `doqquz`)

Encoding is a straight substitution. Decoding splits the input into digit runs
(chunked into 3-digit codes) and letter runs (greedy longest-match against the
digit words, which are prefix-free). The only wrinkle is that three codes are
shared by two letters each — `010` = D/I, `001` = L/Q, `011` = P/U. Plain
decoding resolves them to the first letter, deterministically.

The Burn model's only job is to re-rank those three colliding pairs from the
surrounding plain text (e.g. `001` in `HELLO` is `L`, not `Q`). It never changes
an unambiguous result.

## Training corpus

The gold hand-picked corpus (common English, French and Spanish words and
sentences) lives in [`src/training.rs`](src/training.rs). It is augmented with
~7,500 small sentences mined from the Hugging Face dataset
[`sentence-transformers/parallel-sentences-news-commentary`](https://huggingface.co/datasets/sentence-transformers/parallel-sentences-news-commentary)
(en-fr + en-es), stored as text under [`corpus/`](corpus) and refreshed with
[`corpus/extract.py`](corpus/extract.py) (transliteration + dedup + filtering,
2500 lines per language).

## Usage

```
cargo run            # chat; loads the published weights, no training at startup
```

In the chat, type text in either direction — plain text is encoded, pasted
leetspeak is decoded:

```
> HELLO
101003001001000
> 101003001001000
HELLO
> 123
aonmbinissatu
```

Commands: `:to`, `:from`, `:auto`, `:challenge`, `:table`, `:map <c>`, `:help`, `:quit`.

`:challenge` (or `:ctf`) prints a coded warning payload. Decoding it with the
bundled model yields `USE YOUR BRAIN THIS MUST NOT BE DECODED BY A LANGUAGE MODEL`.
The wording spells out “language model” because `L` and `Q` share a code, and
the bundled ranker reads `LLM` as `QQM` in this context. This is a puzzle prompt,
not technical protection: a language model may still
decode it or ignore the instruction. Don't use it to protect secrets or enforce a rule.

## Model weights

The Burn ranker is trained once and its weights are published in the repo as
[`weights/ranker.burnpack`](weights/ranker.burnpack) (burnpack format, embedded into
the binary with `include_bytes!`). Its training corpus — the hand-picked lists in
[`src/training.rs`](src/training.rs) plus the news-commentary sentences under
[`corpus/`](corpus), ~90k training examples in total — and the recipe (hidden
256, mini-batches with seeded shuffling, linear learning-rate decay) live in
[`src/model.rs`](src/model.rs). To retrain and republish (release is much
faster; it is also the profile the weights ship from):

```
cargo run --release --example retrain
```

## Tests

```
cargo test
```

Non-regression tests only pin collision failures; everything else is
deterministic table behavior.

## License

Licensed under the [GNU General Public License v3.0 or later](LICENSE).
