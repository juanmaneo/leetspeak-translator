# leetspeak-translator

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

Commands: `:to`, `:from`, `:auto`, `:table`, `:map <c>`, `:help`, `:quit`.

## Model weights

The Burn ranker is trained once and its weights are published in the repo as
[`weights/ranker.burnpack`](weights/ranker.burnpack) (burnpack format, embedded into
the binary with `include_bytes!`). To retrain and republish:

```
cargo run --example retrain
```

## Tests

```
cargo test
```
