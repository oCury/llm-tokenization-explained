"""Step 2: train Byte Pair Encoding on a real text and watch what it learns.

Run from the repo root:
    .venv/bin/python part1-text-to-tokens/step2_train_bpe.py
    .venv/bin/python part1-text-to-tokens/step2_train_bpe.py --vocab-size 300

The trained tokenizer is saved as JSON (default: part1-text-to-tokens/output/tokenizer.json)
so that later steps, and Part 2, can load it instead of retraining.
"""

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so `import bpe` works from any working directory

from bpe import BASE_VOCAB_SIZE, BPETokenizer, readable  # noqa: E402

REPO_ROOT = HERE.parent
DEFAULT_CORPUS = REPO_ROOT / "data" / "tinyshakespeare.txt"
DEFAULT_OUT = HERE / "output" / "tokenizer.json"
SHOWN_MERGES = 10
CURVE_STEP = 50
SPACE_BYTE, T_BYTE = 32, 116  # the pair the video uses as its example: "t" then a space


def short_path(path):
    """Show paths relative to the repo root when possible (shorter, and no home folder)."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT)
    except ValueError:
        return path


def print_first_merges(records):
    print(f"\nThe first {min(SHOWN_MERGES, len(records))} merges (a space is shown as the open box)")
    print("  'times' = how often the pair occurred when it was chosen (overlapping repeats count)")
    print(f"  {'rank':<5} {'new id':<7} {'pair of ids':<12} {'times':>7}   new symbol")
    for r in records[:SHOWN_MERGES]:
        print(f"  {r['rank']:<5} {r['new_id']:<7} {str(r['pair']):<12} {r['count']:>7}   "
              f"{readable(r['bytes'])}")


def report_video_example(records):
    """Say honestly whether the video's 't' + space pair showed up, and when."""
    for r in records:
        if r["pair"] == (T_BYTE, SPACE_BYTE):
            print(f"\nThe video's example pair (116, 32) = 't' then a space was merged at rank "
                  f"{r['rank']} (new id {r['new_id']}), {r['count']} times.")
            return
    print("\nThe video's example pair (116, 32) = 't' then a space was NOT merged in this run.")


def curve_sizes(final_size):
    """Vocabulary sizes to report: 256, 300, 350, ... and always the final one."""
    sizes = [BASE_VOCAB_SIZE] + list(range(300, final_size, CURVE_STEP)) + [final_size]
    return sorted(set(s for s in sizes if s <= final_size))


def print_curve(records, n_bytes):
    final_size = BASE_VOCAB_SIZE + len(records)
    print("\nCompression curve: a bigger vocabulary gives a shorter sequence")
    print(f"  {'vocab size':>10} {'sequence length':>16} {'bytes per token':>16}")
    for size in curve_sizes(final_size):
        length = n_bytes if size == BASE_VOCAB_SIZE else records[size - BASE_VOCAB_SIZE - 1]["seq_len_after"]
        print(f"  {size:>10} {length:>16,} {n_bytes / length:>16.2f}")


def check_round_trip(tok, text):
    start = time.perf_counter()
    ids = tok.encode(text)
    encode_s = time.perf_counter() - start
    if tok.decode(ids) != text:
        sys.exit("Round trip FAILED: decode(encode(text)) != text")
    n_bytes = len(text.encode("utf-8"))
    print("\nRound trip decode(encode(text)) == text: OK")
    print(f"  {n_bytes:,} bytes -> {len(ids):,} tokens in {encode_s:.2f} s")


def read_corpus(parser, path):
    """Read the training text, turning a missing, unreadable or empty file into a clear error."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as err:
        parser.error(f"cannot read corpus {path}: {err}")
    if not text:
        parser.error(f"corpus {path} is empty, there is nothing to learn from")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--vocab-size", type=int, default=512, help="final vocabulary size (>= 256)")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="UTF-8 text file to learn from")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to save the tokenizer JSON")
    args = parser.parse_args()
    if args.vocab_size < BASE_VOCAB_SIZE:
        parser.error(f"--vocab-size must be at least {BASE_VOCAB_SIZE} (the 256 single bytes)")

    text = read_corpus(parser, args.corpus)
    n_bytes = len(text.encode("utf-8"))
    print(f"Corpus: {args.corpus.name}, {len(text):,} characters, {n_bytes:,} bytes")

    tok = BPETokenizer()
    start = time.perf_counter()
    records = tok.train(text, args.vocab_size)
    print(f"Trained {len(records)} merges (vocab {BASE_VOCAB_SIZE + len(records)}) "
          f"in {time.perf_counter() - start:.2f} s")

    print_first_merges(records)
    report_video_example(records)
    print_curve(records, n_bytes)
    check_round_trip(tok, text)

    tok.save(args.out)
    print(f"\nSaved tokenizer to {short_path(args.out)}")


if __name__ == "__main__":
    main()
