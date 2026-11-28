"""Step 3: a real tokenizer. Reproduce the Tiktokenizer demos with `tiktoken`.

GPT-4 uses an encoding called `cl100k_base`. This script runs it on the same little
strings as the video's demo, shows which IDs come out and which pieces of text they
stand for, and compares it with the tokenizer we trained ourselves in step 2.

Run from the repo root:
    .venv/bin/python part1-text-to-tokens/step3_gpt4_tokenizer.py
    .venv/bin/python part1-text-to-tokens/step3_gpt4_tokenizer.py --text "try your own string"

The first run downloads the encoding file and tiktoken caches it, so it needs internet
once. After that it works offline.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bpe import BPETokenizer, readable  # noqa: E402

REPO_ROOT = HERE.parent
CORPUS = REPO_ROOT / "data" / "tinyshakespeare.txt"
OUR_TOKENIZER = HERE / "output" / "tokenizer.json"
OUR_VOCAB_SIZE = 512  # used only if step 2 has not saved a tokenizer yet

# The strings from the video's demo: a normal phrase, a missing space, a doubled space,
# a capital letter and all capitals. Each one teaches a different thing (see the README).
DEMOS = ["hello world", "helloworld", "hello  world", "Hello world", "HELLO WORLD"]

# One emoji is 4 UTF-8 bytes and cl100k_base spends 3 tokens on it, so single tokens
# hold only part of a character. Used by show_partial_characters.
EMOJI = "\U0001F44B"

# Two paragraphs to compare our small tokenizer with GPT-4's: text like the training
# corpus, and modern technical English that our tokenizer never saw.
OLD_ENGLISH = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
               "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die "
               "than to famish?")
MODERN_ENGLISH = ("A tokenizer turns text into a sequence of integers. Language models never "
                  "see letters or words directly; they see these integers, one per token.")


def load_encoding(name):
    import tiktoken
    return tiktoken.get_encoding(name)


def show_tokens(enc, text):
    # disallowed_special=() makes strings like "<|endoftext|>" ordinary text instead of
    # raising an error, which is what a "type anything" demo should do.
    ids = enc.encode(text, disallowed_special=())
    pieces = [readable(enc.decode_single_token_bytes(i)) for i in ids]
    print(f"  {text!r}")
    print(f"    {len(ids)} tokens: {ids}")
    print(f"    pieces:  {pieces}")


def print_vocab_sizes():
    # n_vocab is the highest token ID plus one, not a count of tokens in use: real
    # encodings leave some IDs unused, so the count of learned + special tokens is smaller.
    print("\nVocabulary sizes (n_vocab = highest token ID + 1)")
    print(f"  {'encoding':<12} {'n_vocab':>8} {'learned tokens':>15} {'special tokens':>15}")
    for name in ("gpt2", "cl100k_base", "o200k_base"):
        enc = load_encoding(name)
        learned = len(enc.token_byte_values())
        print(f"  {name:<12} {enc.n_vocab:>8,} {learned:>15,} {len(enc.special_tokens_set):>15}")


def print_cl100k_ids(enc):
    """Show why 100,277 is not the number of tokens: some IDs are unused."""
    learned = len(enc.token_byte_values())
    specials = sorted((enc.encode_single_token(name), name) for name in enc.special_tokens_set)
    print(f"\ncl100k_base: {learned:,} learned tokens use IDs 0 to {learned - 1:,}.")
    print("Its special tokens sit at these IDs, with unused IDs in between:")
    for token_id, name in specials:
        print(f"  {token_id:>7}  {name}")


def show_partial_characters(enc):
    """A token is a chunk of bytes, not always a whole character.

    Decoding each token on its own can show the replacement character; decoding
    them together restores the text. Streaming output can briefly show it too.
    """
    ids = enc.encode(EMOJI)
    print(f"\nTokens are bytes, not always characters: {EMOJI!r} is "
          f"{len(EMOJI.encode('utf-8'))} UTF-8 bytes")
    for token_id in ids:
        raw = enc.decode_single_token_bytes(token_id)
        alone = raw.decode("utf-8", errors="replace")
        print(f"  token {token_id:>5} holds bytes {list(raw)!s:<10} decoded alone: {alone!r}")
    print(f"  all {len(ids)} tokens decoded together: {enc.decode(ids)!r}")


def get_our_tokenizer():
    """Load the tokenizer from step 2, or train a small one if it is missing or unreadable."""
    try:
        return BPETokenizer.load(OUR_TOKENIZER), f"loaded from {OUR_TOKENIZER.relative_to(REPO_ROOT)}"
    except FileNotFoundError:
        reason = "step2_train_bpe.py has not saved one yet"
    except (ValueError, OSError) as err:
        reason = f"could not use {OUR_TOKENIZER.name}: {err}"
    tok = BPETokenizer()
    tok.train(CORPUS.read_text(encoding="utf-8"), OUR_VOCAB_SIZE)
    return tok, f"trained now because {reason}"


def compare_with_ours(enc):
    ours, how = get_our_tokenizer()
    print(f"\nOur {256 + len(ours.merges)}-token BPE ({how}) vs cl100k_base")
    print(f"  {'text':<16} {'characters':>10} {'bytes':>6} {'ours':>6} {'cl100k':>7}")
    for label, text in (("Shakespeare", OLD_ENGLISH), ("modern English", MODERN_ENGLISH)):
        n_ours = len(ours.encode(text))
        n_gpt4 = len(enc.encode(text, disallowed_special=()))
        print(f"  {label:<16} {len(text):>10} {len(text.encode('utf-8')):>6} {n_ours:>6} {n_gpt4:>7}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--text", help="also tokenize this string with cl100k_base")
    args = parser.parse_args()

    try:
        enc = load_encoding("cl100k_base")
    except Exception as err:  # network failure on first download, mostly
        sys.exit(f"Could not load cl100k_base ({err}). The first run needs internet access.")

    print(f"Encoding: cl100k_base (GPT-4), n_vocab = {enc.n_vocab:,}\n")
    print("The video's demos")
    for text in DEMOS + ([args.text] if args.text else []):
        show_tokens(enc, text)
    print_vocab_sizes()
    print_cl100k_ids(enc)
    show_partial_characters(enc)
    compare_with_ours(enc)


if __name__ == "__main__":
    main()
