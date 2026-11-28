"""Tests for Part 1: the tiktoken demo numbers and the three step scripts."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
PART1 = REPO_ROOT / "part1-text-to-tokens"

# Token IDs measured with tiktoken 0.14.0 (see docs/design-spec.md section 2).
CL100K_EXPECTED = {
    "hello world": [15339, 1917],
    "helloworld": [71, 96392],
    "hello  world": [15339, 220, 1917],
    "Hello world": [9906, 1917],
    "ubiquitous": [392, 5118, 50855],
    " ubiquitous": [64564],
}


def load_encoding(name):
    """Return a tiktoken encoding, or skip the test if it cannot be loaded."""
    try:
        import tiktoken
        return tiktoken.get_encoding(name)
    except Exception as err:  # not installed, or first download without internet
        raise unittest.SkipTest(f"tiktoken encoding {name!r} unavailable: {err}")


def run_script(name, *args):
    """Run a Part 1 script the way a reader would, from the repo root."""
    return subprocess.run([sys.executable, str(PART1 / name), *args], cwd=REPO_ROOT,
                          capture_output=True, text=True, encoding="utf-8", timeout=120)


class TiktokenDemoTests(unittest.TestCase):
    def test_cl100k_ids_match_the_video_demos(self):
        enc = load_encoding("cl100k_base")
        for text, ids in CL100K_EXPECTED.items():
            with self.subTest(text=text):
                self.assertEqual(enc.encode(text), ids)

    def test_vocabulary_sizes(self):
        self.assertEqual(load_encoding("cl100k_base").n_vocab, 100277)
        self.assertEqual(load_encoding("gpt2").n_vocab, 50257)
        self.assertEqual(load_encoding("o200k_base").n_vocab, 200019)

    def test_n_vocab_is_highest_id_plus_one_not_a_count_of_tokens(self):
        enc = load_encoding("cl100k_base")
        learned = len(enc.token_byte_values())
        specials = {name: enc.encode_single_token(name) for name in enc.special_tokens_set}
        self.assertEqual(learned, 100256)
        self.assertEqual(sorted(specials.values()), [100257, 100258, 100259, 100260, 100276])
        self.assertEqual(enc.n_vocab, max(specials.values()) + 1)
        self.assertNotEqual(enc.n_vocab, learned + len(specials))  # IDs in between are unused

    def test_emoji_is_split_across_tokens_and_needs_all_of_them(self):
        enc = load_encoding("cl100k_base")
        ids = enc.encode("\U0001F44B")
        self.assertEqual(ids, [9468, 239, 233])
        self.assertEqual(enc.decode_single_token_bytes(ids[0]), b"\xf0\x9f")  # 2 of its 4 bytes
        self.assertEqual(enc.decode([ids[0]]), "\ufffd")
        self.assertEqual(enc.decode(ids), "\U0001F44B")

    def test_all_caps_demo(self):
        enc = load_encoding("cl100k_base")
        self.assertEqual(enc.encode("HELLO WORLD"), [51812, 1623, 51991])

    def test_case_and_spacing_change_the_tokens(self):
        enc = load_encoding("cl100k_base")
        self.assertNotEqual(enc.encode("hello world"), enc.encode("Hello world"))
        self.assertIn(220, enc.encode("hello  world"))  # token 220 is a lone space

    def test_round_trip_through_tiktoken(self):
        enc = load_encoding("cl100k_base")
        text = "hello world, olá \U0001F44B"
        self.assertEqual(enc.decode(enc.encode(text)), text)


class StepScriptTests(unittest.TestCase):
    def test_step1_runs_and_shows_multibyte_characters(self):
        result = run_script("step1_bytes.py")
        self.assertEqual(result.returncode, 0, result.stderr)
        # characters in the built-in sample, then bytes: the accent adds 1, the emoji adds 3
        self.assertIn("characters   very large (Unicode)                  18", result.stdout)
        self.assertIn("bytes        256                                   22", result.stdout)
        self.assertIn("18 characters became 22 bytes (4 extra)", result.stdout)
        self.assertIn("[240, 159, 145, 139]", result.stdout)  # the emoji's 4 bytes

    def test_step1_accepts_custom_text(self):
        result = run_script("step1_bytes.py", "--text", "abc")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("3 characters became 3 bytes", result.stdout)

    def test_step1_rejects_empty_text(self):
        result = run_script("step1_bytes.py", "--text", "")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--text must not be empty", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_step2_trains_on_a_small_corpus_and_saves_json(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "corpus.txt"
            out = Path(folder) / "out" / "tok.json"
            corpus.write_text("the cat sat on the mat. the hat is on the cat. " * 30, encoding="utf-8")
            result = run_script("step2_train_bpe.py", "--vocab-size", "300",
                                "--corpus", str(corpus), "--out", str(out))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Round trip decode(encode(text)) == text: OK", result.stdout)
            self.assertIn("Compression curve", result.stdout)
            self.assertTrue(out.exists())

    def test_step2_rejects_vocab_below_256(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "corpus.txt"
            corpus.write_text("hello", encoding="utf-8")
            result = run_script("step2_train_bpe.py", "--vocab-size", "100", "--corpus", str(corpus),
                                "--out", str(Path(folder) / "t.json"))
            self.assertEqual(result.returncode, 2)
            self.assertIn("at least 256", result.stderr)

    def test_step2_reports_a_missing_corpus_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "nope.txt"
            result = run_script("step2_train_bpe.py", "--corpus", str(missing),
                                "--out", str(Path(folder) / "t.json"))
        self.assertEqual(result.returncode, 2)
        self.assertIn(str(missing), result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_step2_reports_an_empty_corpus(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "empty.txt"
            corpus.write_text("", encoding="utf-8")
            result = run_script("step2_train_bpe.py", "--corpus", str(corpus),
                                "--out", str(Path(folder) / "t.json"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("empty", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_step2_reports_a_corpus_that_is_not_utf8(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "latin1.txt"
            corpus.write_bytes(b"caf\xe9")  # a lone 0xE9 byte is invalid UTF-8
            result = run_script("step2_train_bpe.py", "--corpus", str(corpus),
                                "--out", str(Path(folder) / "t.json"))
        self.assertEqual(result.returncode, 2)
        self.assertIn(str(corpus), result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_step3_reproduces_the_demos(self):
        load_encoding("cl100k_base")  # skips this test when there is no encoding
        result = run_script("step3_gpt4_tokenizer.py", "--text", "ubiquitous")
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("[15339, 1917]", "[71, 96392]", "[15339, 220, 1917]", "[392, 5118, 50855]",
                         "100,277"):
            self.assertIn(expected, result.stdout)


if __name__ == "__main__":
    unittest.main()


class OurTokenizerFallbackTests(unittest.TestCase):
    """step 3 must cope with a missing or corrupt tokenizer.json from step 2."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(PART1))
        import step3_gpt4_tokenizer
        cls.step3 = step3_gpt4_tokenizer

    def fallback(self, content):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tokenizer.json"
            if content is not None:
                path.write_text(content, encoding="utf-8")
            with mock.patch.object(self.step3, "OUR_TOKENIZER", path), \
                    mock.patch.object(self.step3, "OUR_VOCAB_SIZE", 260):
                return self.step3.get_our_tokenizer()

    def test_missing_file_trains_in_memory(self):
        tok, how = self.fallback(None)
        self.assertEqual(len(tok.merges), 4)
        self.assertIn("not saved", how)

    def test_corrupt_file_trains_in_memory_and_says_why(self):
        tok, how = self.fallback("{bad")
        self.assertEqual(len(tok.merges), 4)
        self.assertIn("not a valid tokenizer file", how)
