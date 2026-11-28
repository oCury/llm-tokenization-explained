"""Tests for Part 2 (spelling). They need tiktoken's cached cl100k_base file.

If the encoding cannot be loaded (no network on the first run), the tests that
depend on it skip with a message instead of failing.
"""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

PART2_DIR = Path(__file__).resolve().parent.parent / "part2-spelling"
sys.path.insert(0, str(PART2_DIR))

import step1_what_the_model_sees as step1  # noqa: E402
import step2_use_code as step2  # noqa: E402
import step3_why_not_characters as step3  # noqa: E402


def load_cl100k():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as error:
        raise unittest.SkipTest(f"cl100k_base is not available: {error}")


class TokenIdsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = load_cl100k()

    def ids(self, text):
        return [row["id"] for row in step1.token_rows(text, self.enc)]

    def test_ubiquitous_is_three_tokens(self):
        self.assertEqual(self.ids("ubiquitous"), [392, 5118, 50855])

    def test_leading_space_makes_ubiquitous_one_token(self):
        self.assertEqual(self.ids(" ubiquitous"), [64564])

    def test_strawberry_variants_split_differently(self):
        self.assertEqual(self.ids("strawberry"), [496, 675, 15717])
        self.assertEqual(self.ids(" strawberry"), [73700])
        self.assertEqual(self.ids("Strawberry"), [2645, 675, 15717])
        self.assertEqual(self.ids("STRAWBERRY"), [790, 22275, 33, 73995])

    def test_strawberry_is_one_token_inside_the_real_question(self):
        ids = self.ids("How many r's are in strawberry?")
        self.assertEqual(ids, [4438, 1690, 436, 596, 527, 304, 73700, 30])
        self.assertEqual(ids.count(73700), 1)

    def test_single_token_hides_all_three_rs(self):
        row = step1.token_rows(" strawberry", self.enc)[0]
        self.assertEqual((row["chars"], row["letter_count"]), (11, 3))

    def test_rows_decode_back_to_the_text(self):
        text = "How many r's are in strawberry?"
        pieces = "".join(row["piece"] for row in step1.token_rows(text, self.enc))
        self.assertEqual(pieces, text)

    def test_special_token_text_is_treated_as_ordinary_text(self):
        # Without disallowed_special=() tiktoken raises ValueError on this string.
        ids = self.ids("<|endoftext|>")
        self.assertEqual(ids, [27, 91, 8862, 728, 428, 91, 29])

    def test_split_emoji_rows_keep_their_raw_bytes(self):
        rows = step1.token_rows("\U0001F44B", self.enc)
        self.assertEqual([row["raw"] for row in rows], [b"\xf0\x9f", b"\x91", b"\x8b"])
        self.assertEqual([row["n_bytes"] for row in rows], [2, 1, 1])
        self.assertEqual(step1.shown_piece(rows[0]), repr(b"\xf0\x9f"))

    def test_o200k_changes_the_numbers(self):
        enc = step1.load_encoding("o200k_base")
        rows = step1.token_rows("ubiquitous", enc)
        self.assertEqual([row["id"] for row in rows], [431, 8966, 278, 784])
        self.assertEqual([row["id"] for row in step1.token_rows(" strawberry", enc)], [101830])

    def test_vocab_size_matches_the_video(self):
        self.assertEqual(self.enc.n_vocab, 100277)

    def test_step1_script_prints_the_key_point(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            step1.print_example(" strawberry", "test", self.enc)
            step1.print_summary(self.enc)
        self.assertIn("[73700]", buffer.getvalue())
        self.assertIn("SINGLE token here", buffer.getvalue())
        self.assertIn("73700", buffer.getvalue())


class UseCodeTest(unittest.TestCase):
    def test_every_third_character(self):
        self.assertEqual(step2.every_nth("ubiquitous", 3), "uqts")

    def test_count_r_in_strawberry(self):
        self.assertEqual(step2.count_letter("strawberry", "r"), 3)

    def test_count_is_case_sensitive(self):
        self.assertEqual(step2.count_letter("Strawberry", "S"), 1)
        self.assertEqual(step2.count_letter("Strawberry", "s"), 0)

    def test_indexed_table_marks_picked_positions(self):
        picked = "".join(ch for _, ch, flag in step2.indexed_table("ubiquitous", 3) if flag)
        self.assertEqual(picked, "uqts")


class SequenceLengthTest(unittest.TestCase):
    class FakeTokenizer:
        """Pretends every 4 characters make one token."""

        def encode(self, text):
            return list(range(len(text) // 4))

    def test_lengths_for_ascii_text(self):
        lengths = step3.sequence_lengths("a" * 40, [("fake", self.FakeTokenizer())])
        self.assertEqual(lengths, {"characters": 40, "UTF-8 bytes": 40, "fake": 10})

    def test_bytes_exceed_characters_for_non_ascii(self):
        lengths = step3.sequence_lengths("olá 👋", [])
        self.assertEqual(lengths["characters"], 5)
        self.assertEqual(lengths["UTF-8 bytes"], 5 + 1 + 3)  # a-acute: +1, emoji: +3

    def test_attention_ratio_is_squared(self):
        self.assertEqual(step3.attention_ratio(40, 10), 16.0)

    def test_table_is_relative_to_reference(self):
        lengths = {"characters": 40, "cl100k_base": 10}
        rows = step3.build_table(lengths, 40)
        self.assertEqual(rows[0], ("characters", 40, 1.0, 4.0, 16.0))
        self.assertEqual(rows[1], ("cl100k_base", 10, 4.0, 1.0, 1.0))

    def test_missing_tokenizer_file_is_reported_not_raised(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            result = step3.load_our_bpe("/nonexistent/tokenizer.json")
        self.assertIsNone(result)
        self.assertIn("step2_train_bpe.py", buffer.getvalue())

    def run_step3(self, *args):
        return subprocess.run([sys.executable, str(PART2_DIR / "step3_why_not_characters.py"), *args],
                              capture_output=True, text=True, encoding="utf-8", timeout=120)

    def test_missing_corpus_is_a_clear_error(self):
        result = self.run_step3("--corpus", "nope.txt")
        self.assertEqual(result.returncode, 2)
        self.assertIn("nope.txt", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_empty_corpus_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "empty.txt"
            corpus.write_text("", encoding="utf-8")
            result = self.run_step3("--corpus", str(corpus))
        self.assertEqual(result.returncode, 2)
        self.assertIn("empty", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_lengths_differ_detects_wide_characters(self):
        self.assertFalse(step3.lengths_differ([("characters", 5), ("UTF-8 bytes", 5)]))
        self.assertTrue(step3.lengths_differ([("characters", 5), ("UTF-8 bytes", 8)]))

    def test_real_encoding_gives_shorter_sequences_than_characters(self):
        enc = load_cl100k()
        text = (step3.DEFAULT_CORPUS).read_text(encoding="utf-8")[:2000]
        lengths = step3.sequence_lengths(text, [("cl100k_base", enc)])
        self.assertLess(lengths["cl100k_base"], lengths["characters"])


if __name__ == "__main__":
    unittest.main()
