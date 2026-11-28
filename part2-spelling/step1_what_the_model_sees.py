"""Part 2, step 1: what does the model actually receive?

You read letters. A language model never does: it receives a list of integers
(token IDs), and each integer stands for a whole chunk of text. This script
prints both views side by side for a handful of strings, so you can see how
little of the spelling survives inside the numbers.

Run from the repo root:
    .venv/bin/python part2-spelling/step1_what_the_model_sees.py
    .venv/bin/python part2-spelling/step1_what_the_model_sees.py --text " hello"
    .venv/bin/python part2-spelling/step1_what_the_model_sees.py --encoding o200k_base
"""

import argparse
import sys

ENCODING_NAME = "cl100k_base"  # the GPT-4 era encoding used in the video demo
# Per tiktoken's model table, GPT-4 uses cl100k_base and the newer GPT-4o uses o200k_base.
ENCODING_CHOICES = ("cl100k_base", "o200k_base")
TARGET_LETTER = "r"            # the letter from the famous "strawberry" question

# (text, why it is interesting). The leading spaces are intentional: in real
# prose a word almost always follows a space, and the space is part of the token.
EXAMPLES = [
    ("ubiquitous", "the video's example, no leading space"),
    (" ubiquitous", "same word after a space: a different token"),
    ("strawberry", "no leading space"),
    (" strawberry", "with a leading space: ONE token"),
    ("Strawberry", "capital S changes the split"),
    ("STRAWBERRY", "all caps splits into four pieces"),
    ("How many r's are in strawberry?", "the real question, as the model receives it"),
]


def load_encoding(name=ENCODING_NAME):
    """Load a tiktoken encoding, or exit with a clear message.

    tiktoken downloads the vocabulary file on first use and caches it, so the
    very first run needs network access.
    """
    try:
        import tiktoken

        return tiktoken.get_encoding(name)
    except Exception as error:  # network down, package missing, ...
        print(f"Could not load the '{name}' encoding: {error}")
        print("Install the dependency with: .venv/bin/pip install -r requirements.txt")
        print("The first run needs internet access to download the vocabulary file.")
        sys.exit(1)


def visible(text):
    """Make spaces visible: a leading space is part of the token, so show it."""
    return text.replace(" ", "␣")  # the open-box symbol


def token_rows(text, encoding, letter=TARGET_LETTER):
    """One row per token: its ID, its bytes, the text it stands for and hidden letters.

    `piece` is the token's bytes decoded as text. A token can hold only part of a
    multi-byte character (an emoji, say), and then `piece` is the replacement
    character; `raw` always has the exact bytes. `letter_count` ignores case.
    Returning plain dicts keeps the data easy to test and easy to print.
    """
    rows = []
    # disallowed_special=() turns text like "<|endoftext|>" into ordinary characters
    # instead of raising an error, which is what an "inspect any string" tool should do.
    for token_id in encoding.encode(text, disallowed_special=()):
        raw = encoding.decode_single_token_bytes(token_id)
        piece = raw.decode("utf-8", errors="replace")
        rows.append(
            {
                "id": token_id,
                "raw": raw,
                "piece": piece,
                "chars": len(piece),
                "n_bytes": len(raw),
                "letter_count": piece.lower().count(letter),
            }
        )
    return rows


def shown_piece(row):
    """The piece for display: the text if whole, else its bytes (never a bare question mark box)."""
    if "\ufffd" in row["piece"]:
        return repr(row["raw"])
    return repr(visible(row["piece"]))


def human_view(text):
    """What you see: every character on its own, spaces made visible."""
    return " ".join(visible(ch) for ch in text)


def model_view(rows):
    """What the model receives: only the list of IDs."""
    return "[" + ", ".join(str(row["id"]) for row in rows) + "]"


def print_example(text, note, encoding):
    rows = token_rows(text, encoding)
    print(f"{visible(text)!r}  ({note})")
    print(f"  human sees : {human_view(text)}   <- {len(text)} character(s)")
    print(f"  model gets : {model_view(rows)}   <- {len(rows)} token(s)")
    both_cases = f"{TARGET_LETTER}/{TARGET_LETTER.upper()} inside"
    print(f"  {'id':>7}  {'piece':<16} {'bytes':>5}  {both_cases:>10}")
    for row in rows:
        print(f"  {row['id']:>7}  {shown_piece(row):<16} {row['n_bytes']:>5}  {row['letter_count']:>10}")
    print()


def print_summary(encoding):
    """One compact table that makes the spelling-variant point at a glance."""
    print("Same word, different spellings, different token sequences")
    print("-" * 60)
    for text in ("strawberry", " strawberry", "Strawberry", "STRAWBERRY"):
        rows = token_rows(text, encoding)
        print(f"  {visible(text):<12} -> {len(rows)} token(s): {model_view(rows)}")
    print()
    spaced = token_rows(" strawberry", encoding)
    if len(spaced) == 1:
        print("Only ' strawberry' (with the leading space, as it appears in a real")
        print(f"sentence) is a SINGLE token here. The model receives one number, {spaced[0]['id']},")
        print("and nothing in that number spells out s-t-r-a-w-b-e-r-r-y.")
    else:
        print(f"With this encoding ' strawberry' is {len(spaced)} tokens, so the model")
        print("receives several numbers, none of which spells out the whole word.")
    print("Inside the network an ID just selects one row of a table of learned numbers")
    print("(an embedding). What the model knows about the letters behind an ID has to")
    print("be learned from its training text; it cannot read them off the digits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text", help="inspect your own string instead of the built-in examples")
    parser.add_argument("--encoding", default=ENCODING_NAME, choices=ENCODING_CHOICES,
                        help="tiktoken encoding to use (default: %(default)s)")
    args = parser.parse_args()

    encoding = load_encoding(args.encoding)
    print(f"Encoding: {args.encoding}  (n_vocab {encoding.n_vocab:,}, the highest token ID + 1)")
    print("Spaces are shown as the open-box symbol so you can see them.\n")

    examples = [(args.text, "your text")] if args.text is not None else EXAMPLES
    for text, note in examples:
        print_example(text, note, encoding)
    if args.text is None:
        print_summary(encoding)


if __name__ == "__main__":
    main()
