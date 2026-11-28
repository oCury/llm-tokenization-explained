"""Part 2, step 3: if tokens hide the letters, why not feed the model characters?

Because sequences get much longer. This script measures how long the SAME text
is when counted as characters, UTF-8 bytes, tokens from our own BPE (Part 1),
and tokens from two real tokenizers. It then turns those lengths into a rough
picture of the self-attention cost.

Run from the repo root:
    .venv/bin/python part2-spelling/step3_why_not_characters.py
    .venv/bin/python part2-spelling/step3_why_not_characters.py --chars 5000
"""

import argparse
import sys
from pathlib import Path

from step1_what_the_model_sees import load_encoding

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = REPO_ROOT / "data" / "tinyshakespeare.txt"
OUR_TOKENIZER = REPO_ROOT / "part1-text-to-tokens" / "output" / "tokenizer.json"
PART1_DIR = REPO_ROOT / "part1-text-to-tokens"
DEFAULT_CHARS = 20_000
REFERENCE_ROW = "cl100k_base"  # lengths and costs are shown relative to this row

SOURCES = [
    ("Attention Is All You Need (Table 1)", "https://arxiv.org/abs/1706.03762"),
    ("ByT5", "https://arxiv.org/abs/2105.13626"),
    ("MEGABYTE", "https://arxiv.org/abs/2305.07185"),
    ("Byte Latent Transformer", "https://arxiv.org/abs/2412.09871"),
]


def load_our_bpe(path=OUR_TOKENIZER):
    """Return our Part 1 tokenizer, or None (with a hint) if it was not trained yet."""
    if not Path(path).exists():
        print("(Our BPE row is skipped: no trained tokenizer found.)")
        print("  Create it with: .venv/bin/python part1-text-to-tokens/step2_train_bpe.py\n")
        return None
    sys.path.insert(0, str(PART1_DIR))
    try:
        from bpe import BPETokenizer

        return BPETokenizer.load(path)
    except Exception as error:
        print(f"(Our BPE row is skipped: could not load {path}: {error})\n")
        return None


def sequence_lengths(text, tokenizers):
    """Map row name -> sequence length for the same text.

    `tokenizers` is a list of (name, object with .encode(text)) pairs.
    """
    lengths = {
        "characters": len(text),
        "UTF-8 bytes": len(text.encode("utf-8")),
    }
    for name, tokenizer in tokenizers:
        lengths[name] = len(tokenizer.encode(text))
    return lengths


def attention_ratio(length, reference_length):
    """How many times more position-to-position comparisons than the reference sequence.

    Self-attention compares every position with every other position, so the
    number of comparisons ("pairs") is length squared. The ratio of two lengths,
    squared, is the ratio of pairs. This counts only that one part of the model.
    """
    return (length / reference_length) ** 2


def build_table(lengths, n_chars, reference=REFERENCE_ROW):
    """Rows of (name, length, chars per token, length vs ref, attention pairs vs ref)."""
    ref_len = lengths[reference]
    return [
        (name, length, n_chars / length, length / ref_len, attention_ratio(length, ref_len))
        for name, length in lengths.items()
    ]


def print_table(rows, n_chars):
    print(f"Sequence length for the same {n_chars:,} characters of text")
    print("  (pairs = position-to-position comparisons in self-attention = length squared)")
    header = f"  {'unit':<14}{'length':>9}{'chars/unit':>12}{'length vs cl100k':>18}{'pairs vs cl100k':>17}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, length, per_unit, rel_len, rel_pairs in rows:
        print(f"  {name:<14}{length:>9,}{per_unit:>12.2f}{rel_len:>17.2f}x{rel_pairs:>16.1f}x")
    print()


def print_cost_explanation(rows, has_wide_characters):
    chars = next(row for row in rows if row[0] == "characters")
    print("What the last column means")
    print("-" * 60)
    print("  A Transformer is the network design behind these models. It is built")
    print("  from layers, and in each layer self-attention lets every position in")
    print("  the sequence look at every other position. 'pairs' counts those")
    print("  position-to-position comparisons: n positions give n * n pairs.")
    print("  Per layer the cost grows as O(n^2 * d) for sequence length n and")
    print("  layer width d (Table 1 of Vaswani et al., 2017). The column covers")
    print("  only that one part and ignores everything else in the model, so treat")
    print("  it as a rough picture, not the cost of the whole model.")
    print(f"  Measured here: character-level input is {chars[3]:.2f}x longer than")
    print(f"  cl100k tokens, so it needs about {chars[4]:.1f}x as many attention pairs.")
    if has_wide_characters:
        print("  This text has non-ASCII characters, so bytes are more than characters.")
    else:
        print("  This text is ASCII only, so characters and bytes match. For other")
        print("  scripts or emoji, bytes grow faster than characters.")
    print()
    print("  Two cautions about the comparison. Our BPE and cl100k_base differ in")
    print("  training text and in how they pre-split text, not only in vocabulary")
    print("  size. And a big vocabulary has costs too: one more row in the embedding")
    print("  table and one more output score for every token it adds, and a rarer")
    print("  token is seen less often during training.")
    print()


def print_research():
    print("Research on models that skip tokens (abstract pages read, one line each)")
    print("-" * 60)
    print("  ByT5       : a standard Transformer with few changes reads raw bytes and")
    print("               holds up better than token models on noisy text.")
    print("  MEGABYTE   : splits long byte sequences into patches, with a local model")
    print("               inside each patch and a global one across patches.")
    print("  BLT        : groups bytes into patches whose size depends on how hard the")
    print("               next byte is to predict, aiming to match token models at")
    print("               lower inference cost.")
    print("  These are active research; which approach wins is still open.")
    for name, url in SOURCES:
        print(f"  {name}: {url}")


def read_corpus(parser, path):
    """Read the text to measure; a missing, unreadable or empty file is a clear error."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as err:
        parser.error(f"cannot read corpus {path}: {err}")
    if not text:
        parser.error(f"corpus {path} is empty, there is nothing to measure")
    return text


def lengths_differ(rows):
    """True when the text has multi-byte characters (bytes are longer than characters)."""
    by_name = {row[0]: row[1] for row in rows}
    return by_name["UTF-8 bytes"] != by_name["characters"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="text file to measure")
    parser.add_argument("--chars", type=int, default=DEFAULT_CHARS, help="use the first N characters")
    args = parser.parse_args()
    if args.chars < 1:
        parser.error("--chars must be at least 1")

    text = read_corpus(parser, args.corpus)[: args.chars]
    tokenizers = []
    ours = load_our_bpe()
    if ours is not None:
        tokenizers.append(("our BPE", ours))
    for name in ("cl100k_base", "o200k_base"):
        tokenizers.append((name, load_encoding(name)))

    rows = build_table(sequence_lengths(text, tokenizers), len(text))
    print_table(rows, len(text))
    print_cost_explanation(rows, lengths_differ(rows))
    print_research()


if __name__ == "__main__":
    main()
