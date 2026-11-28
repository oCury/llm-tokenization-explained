"""Step 1: from text to bits to bytes, and why we stop at bytes.

A neural network wants a flat sequence of symbols from a small, fixed set. Text can
become exactly that in several ways. Each way trades *vocabulary size* (how many
different symbols exist) against *sequence length* (how many symbols the text takes).
This script measures that trade on a short sample.

Run from the repo root:
    .venv/bin/python part1-text-to-tokens/step1_bytes.py
    .venv/bin/python part1-text-to-tokens/step1_bytes.py --text "your own string"
"""

import argparse

# One ASCII-letter, one accented letter and one emoji, so the three cases show up.
SAMPLE = "hello world, olá 👋"

# Unicode has a block of 256 Braille patterns, U+2800 to U+28FF. Each pattern is a
# cell of 8 dots, and each dot is either raised or flat: exactly the 8 bits of a byte.
# So "byte value -> Braille glyph" is a natural way to treat bytes as opaque IDs
# (symbols with no numeric meaning) instead of quantities.
BRAILLE_BASE = 0x2800


def glyph(byte_value):
    return chr(BRAILLE_BASE + byte_value)


def to_bits(data):
    """Spell each byte as 8 binary digits, most significant bit first."""
    return "".join(f"{b:08b}" for b in data)


def print_trade_off(text, data, bits):
    print("The same text at three levels of detail")
    print(f"  {'level':<12} {'symbols in vocabulary':<24} {'sequence length':>15}")
    print(f"  {'characters':<12} {'very large (Unicode)':<24} {len(text):>15}")
    print(f"  {'bytes':<12} {'256':<24} {len(data):>15}")
    print(f"  {'bits':<12} {'2':<24} {len(bits):>15}")
    print(f"  Going from bits to bytes made the sequence {len(bits) // len(data)}x shorter.")


def print_per_character(text):
    # The character goes last: wide glyphs such as emoji would push later columns out.
    print("\nCharacters are not bytes")
    print(f"  {'code point':<11} {'bytes':<6} {'as numbers':<24} char")
    for ch in text:
        raw = ch.encode("utf-8")
        shown = "'\\n'" if ch == "\n" else repr(ch)
        print(f"  {'U+%04X' % ord(ch):<11} {len(raw):<6} {str(list(raw)):<24} {shown}")


def print_ids(data, limit=12):
    print(f"\nThe first {min(limit, len(data))} bytes, as numbers and as opaque IDs")
    print("  numbers:", list(data[:limit]))
    print("  glyphs: ", " ".join(glyph(b) for b in data[:limit]))
    print("  Each glyph is only a label for one of 256 symbols. What matters to a model is")
    print("  which symbol it is, not the number or picture we use to write it down.")


def print_summary(text, data):
    extra = len(data) - len(text)
    print(f"\n{len(text)} characters became {len(data)} bytes ({extra} extra), because")
    print("accented letters take 2 bytes and emoji take up to 4 in UTF-8.")
    print("Bytes are the first rung of the ladder. Byte Pair Encoding (bpe.py) climbs further:")
    print("it adds new symbols for common byte pairs, trading a bigger vocabulary for a")
    print("shorter sequence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--text", default=SAMPLE, help="string to analyse")
    args = parser.parse_args()

    text = args.text
    if not text:
        parser.error("--text must not be empty")
    data = text.encode("utf-8")
    bits = to_bits(data)

    print(f"Text: {text!r}\n")
    print_trade_off(text, data, bits)
    print_per_character(text)
    print_ids(data)
    print_summary(text, data)


if __name__ == "__main__":
    main()
