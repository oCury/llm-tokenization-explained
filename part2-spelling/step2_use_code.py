"""Part 2, step 2: the workaround, let code do the character-level work.

A model that receives token IDs cannot easily index letters, but it CAN copy a
string into a code snippet, and a Python interpreter does see characters.
This script plays the interpreter's role for the two tasks from the video:

  1. print every third character of "ubiquitous"  -> "uqts"
  2. count the r's in "strawberry"                -> 3

No LLM is called anywhere in this repo. We show the input a model receives
and the answer a program gets from the very same text.

Run from the repo root:
    .venv/bin/python part2-spelling/step2_use_code.py
"""

import argparse

DEFAULT_WORD = "ubiquitous"
DEFAULT_STEP = 3
DEFAULT_COUNT_WORD = "strawberry"
DEFAULT_LETTER = "r"


def every_nth(word, step):
    """Characters at positions 0, step, 2*step, ...

    Python strings are sequences of characters, so slicing with a step is a
    single expression. The interpreter never sees tokens at all.
    """
    return word[::step]


def count_letter(word, letter):
    """How many times `letter` appears in `word` (exact match, case-sensitive).

    Part 2 step 1 counts both cases in its "r/R inside" column; here 'R' is not 'r'.
    """
    return word.count(letter)


def indexed_table(word, step):
    """Rows of (index, character, picked?) to show WHY the slice gives that answer."""
    return [(i, ch, i % step == 0) for i, ch in enumerate(word)]


def print_every_nth(word, step):
    print(f"Task 1: characters of {word!r} in steps of {step} (the video's task uses 3)")
    print("  index :", " ".join(f"{i:>2}" for i, _, _ in indexed_table(word, step)))
    print("  char  :", " ".join(f"{ch:>2}" for _, ch, _ in indexed_table(word, step)))
    print("  pick  :", " ".join(" *" if picked else "  " for _, _, picked in indexed_table(word, step)))
    print(f"  code  : {word!r}[::{step}]")
    print(f"  answer: {every_nth(word, step)!r}")
    print()


def print_count(word, letter):
    marks = " ".join(ch if ch == letter else "." for ch in word)
    print(f"Task 2: how many {letter!r} are in {word!r}?")
    print(f"  letters: {' '.join(word)}")
    print(f"  matches: {marks}")
    print(f"  code   : {word!r}.count({letter!r})")
    print(f"  answer : {count_letter(word, letter)}")
    print()


def print_explanation():
    print("Why this works for code but is hard for a model")
    print("-" * 60)
    print("  * The interpreter holds the string as characters, so indexing and")
    print("    counting are exact, mechanical steps.")
    print("  * A model holds a few token IDs. Copying the string into a code")
    print("    snippet only asks it to reproduce the text it was given, which it")
    print("    does well. The indexing or counting then happens outside the model.")
    print("  * Answering directly is harder in a different way for each task. Every")
    print("    third character needs the letters inside each token AND position")
    print("    tracking. Counting r's needs the letters inside each token AND an")
    print("    accurate tally.")
    print("  * This only helps if the chat actually has a tool that runs the code.")
    print("    A model that merely writes the snippet has not run it.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--word", default=DEFAULT_WORD, help="word for the 'every Nth character' task")
    parser.add_argument("--step", type=int, default=DEFAULT_STEP, help="N for the 'every Nth character' task")
    parser.add_argument("--count-word", default=DEFAULT_COUNT_WORD, help="word for the counting task")
    parser.add_argument("--letter", default=DEFAULT_LETTER, help="letter to count")
    args = parser.parse_args()
    if args.step < 1:
        parser.error("--step must be at least 1")
    if len(args.letter) != 1:
        parser.error("--letter must be a single character")

    print_every_nth(args.word, args.step)
    print_count(args.count_word, args.letter)
    print_explanation()


if __name__ == "__main__":
    main()
