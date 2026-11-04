#!/usr/bin/env python3
"""Distils the news-commentary parallel corpus into training sentences.

Source: https://huggingface.co/datasets/sentence-transformers/parallel-sentences-news-commentary

Downloads the two parquet shards we need (en-fr and en-es), keeps only *small*
sentences (the register a chat line lives in), transliterates them to uppercase
printable ASCII (the feature alphabet of `src/model.rs`), and writes:

  corpus/news-commentary.en.txt   `english` column of the en-fr and en-es shards
  corpus/news-commentary.fr.txt   `non_english` column of the en-fr shard
  corpus/news-commentary.es.txt   `non_english` column of the en-es shard

Filter rules, in order:
  * transliterate (accents -> letters via NFKD, curly quotes -> straight,
    guillemets -> quotes, dashes -> hyphen, non-breaking spaces -> spaces)
  * keep only printable ASCII, else drop the line
  * 8..80 characters and 2..12 words
  * at least one collision letter (D, I, L, Q, P, U) -- lines without one teach
    the ranker nothing, the translator needs no model for them
  * deduplicated, then evenly strided down to MAX_LINES per language (dataset
    order is deterministic, so a strided sample is too)

Usage: python3 corpus/extract.py [PATH_TO_EN_FR.PARQUET PATH_TO_EN_ES.PARQUET]
Without arguments the script downloads the shards itself.

The outputs are committed to the repo and embedded with `include_str!` in
`src/training.rs`; re-running the script (with the same dataset revision) is
only needed to refresh them.
"""

import math
import sys
import unicodedata
import urllib.request

import pyarrow.parquet as parquet

DATASET = "sentence-transformers/parallel-sentences-news-commentary"
PARQUET_URL = (
    "https://huggingface.co/datasets/{dataset}/resolve/refs%2Fconvert%2Fparquet/"
    "{config}/train/0000.parquet"
)

# Other files: raw parquet inputs (defaults under /tmp) and outputs.
EN_FR = "/tmp/news-en-fr.parquet"
EN_ES = "/tmp/news-en-es.parquet"
OUTPUTS = {
    "en": "corpus/news-commentary.en.txt",
    "fr": "corpus/news-commentary.fr.txt",
    "es": "corpus/news-commentary.es.txt",
}
MAX_LINES = 2500

# Windows of `Features::build` are ±6 printable-ASCII characters, so the corpus must be too.
MIN_CHARS, MAX_CHARS = 8, 80
MIN_WORDS, MAX_WORDS = 2, 12
COLLISION = frozenset("DILQPU")

# NFKD only strips accents it can decompose; these stay, so map them by hand. The
# news text also uses typographic quotes, dashes and the Spanish inverted marks.
SPECIALS = {
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "«": '"',
    "»": '"',
    "\u2013": "-",
    "\u2014": "-",
    "…": "...",
    "œ": "oe",
    "Œ": "OE",
    "æ": "ae",
    "Æ": "AE",
    "¿": "?",
    "¡": "!",
}


def ascii_upper(text: str) -> str | None:
    """Uppercase printable-ASCII form of `text`, or None when it does not survive
    transliteration."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    mapped = "".join(SPECIALS.get(c, c) for c in stripped)
    if any(not (0x20 <= ord(c) <= 0x7E) for c in mapped):
        return None
    collapsed = " ".join(mapped.split())
    return collapsed.upper() or None


def keep(sentence: str) -> bool:
    if not (MIN_CHARS <= len(sentence) <= MAX_CHARS):
        return False
    words = sentence.split(" ")
    if not (MIN_WORDS <= len(words) <= MAX_WORDS):
        return False
    return any(c in COLLISION for c in sentence)


def strided(lines: list[str], limit: int) -> list[str]:
    if len(lines) <= limit:
        return lines
    step = len(lines) / limit
    return [lines[math.floor(k * step)] for k in range(limit)]


def main() -> None:
    if len(sys.argv) == 3:
        en_fr, en_es = sys.argv[1], sys.argv[2]
    else:
        en_fr = download("en-fr", EN_FR)
        en_es = download("en-es", EN_ES)

    pools: dict[str, list[str]] = {"en": [], "fr": [], "es": []}
    seen: dict[str, set[str]] = {lang: set() for lang in pools}
    shards = [
        (en_fr, {"english": "en", "non_english": "fr"}),
        (en_es, {"english": "en", "non_english": "es"}),
    ]
    for path, columns in shards:
        table = parquet.read_table(path)
        for column, lang in columns.items():
            for value in table.column(column).to_pylist():
                sentence = ascii_upper(value)
                if sentence is None or not keep(sentence) or sentence in seen[lang]:
                    continue
                seen[lang].add(sentence)
                pools[lang].append(sentence)

    for lang, path in OUTPUTS.items():
        sampled = strided(pools[lang], MAX_LINES)
        with open(path, "w", encoding="ascii") as file:
            file.write("\n".join(sampled) + "\n")
        print(f"{path}: kept {len(sampled)} of {len(pools[lang])} lines")


def download(config: str, path: str) -> str:
    url = PARQUET_URL.format(dataset=DATASET, config=config)
    print(f"downloading {url} -> {path}")
    urllib.request.urlretrieve(url, path)
    return path


if __name__ == "__main__":
    main()
