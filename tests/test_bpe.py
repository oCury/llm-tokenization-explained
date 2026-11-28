"""Tests for our from-scratch BPE tokenizer (standard library only)."""

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "part1-text-to-tokens"))

import bpe  # noqa: E402
from bpe import BPETokenizer  # noqa: E402

SAMPLE_TEXTS = [
    "hello world",
    "café crème brûlée, olá!",
    "wave \U0001F44B and rocket \U0001F680 and a family \U0001F468‍\U0001F469‍\U0001F467",
    "line one\nline two\n\ttabbed",
    "",
]
TRAINING_TEXT = "the cat sat on the mat. the hat is on the cat. " * 20 + "café \U0001F44B"


def encode_naively(merges, text):
    """Reference encoder: rescan and merge the lowest-rank pair until none is left."""
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        pairs = bpe.count_pairs(ids)
        known = [p for p in pairs if p in merges]
        if not known:
            break
        pair = min(known, key=lambda p: merges[p])
        ids = bpe.merge(ids, pair, merges[pair])
    return ids


def trained(text=TRAINING_TEXT, vocab_size=300):
    tok = BPETokenizer()
    tok.train(text, vocab_size)
    return tok


class RoundTripTests(unittest.TestCase):
    def test_round_trip_before_training(self):
        tok = BPETokenizer()
        for text in SAMPLE_TEXTS:
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_round_trip_after_training(self):
        tok = trained()
        for text in SAMPLE_TEXTS:
            with self.subTest(text=text):
                self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_untrained_tokenizer_is_plain_utf8_bytes(self):
        self.assertEqual(BPETokenizer().encode("há"), [104, 195, 161])

    def test_decode_replaces_broken_utf8(self):
        # 240 is the first byte of a 4-byte character; alone it is invalid UTF-8.
        self.assertEqual(BPETokenizer().decode([240]), "�")

    def test_decode_unknown_id_raises(self):
        with self.assertRaises(ValueError):
            BPETokenizer().decode([999])


class HandWorkedExampleTests(unittest.TestCase):
    """'aaabdaaabac' worked out on paper (a=97, b=98, c=99, d=100).

    Round 1: (97,97) occurs 4 times            -> 256, length 11 -> 9
    Round 2: (256,97) and (97,98) tie at 2; the smaller pair wins -> (97,98) = 257, length 7
    Round 3: (256,257) occurs 2 times          -> 258, length 5
    """

    def setUp(self):
        self.tok = BPETokenizer()
        self.records = self.tok.train("aaabdaaabac", 259)

    def test_merges(self):
        self.assertEqual(self.tok.merges, {(97, 97): 256, (97, 98): 257, (256, 257): 258})

    def test_records(self):
        self.assertEqual([r["pair"] for r in self.records], [(97, 97), (97, 98), (256, 257)])
        self.assertEqual([r["count"] for r in self.records], [4, 2, 2])
        self.assertEqual([r["seq_len_after"] for r in self.records], [9, 7, 5])
        self.assertEqual([r["new_id"] for r in self.records], [256, 257, 258])
        self.assertEqual([r["rank"] for r in self.records], [0, 1, 2])
        self.assertEqual([r["bytes"] for r in self.records], [b"aa", b"ab", b"aaab"])

    def test_encode(self):
        self.assertEqual(self.tok.encode("aaabdaaabac"), [258, 100, 258, 97, 99])

    def test_overlapping_run_merges_left_to_right(self):
        # "aaa": the first two a's merge, the third stays alone.
        self.assertEqual(self.tok.encode("aaa"), [256, 97])


class RankOrderTests(unittest.TestCase):
    def test_encode_applies_lowest_rank_first(self):
        # Rank 0 is (b, c), rank 1 is (a, b). On "abc" both pairs are available.
        # Rank order uses (b, c) first and leaves 'a' alone. Merging by position
        # (leftmost first) would wrongly give [257, 99].
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.json"
            path.write_text(json.dumps({"version": 1, "merges": [[98, 99, 256], [97, 98, 257]]}))
            tok = BPETokenizer.load(path)
        self.assertEqual(tok.encode("abc"), [97, 256])
        self.assertEqual(tok.encode("ab"), [257])

    def test_later_merge_can_build_on_earlier_one(self):
        tok = trained("abababab", 258)  # (97,98)->256, then (256,256)->257
        self.assertEqual(tok.encode("abababab"), [257, 257])


class AgainstPlainVersionTests(unittest.TestCase):
    """The fast incremental code must agree exactly with the readable plain code."""

    def test_training_matches_plain_on_random_texts(self):
        rng = random.Random(1234)
        for _ in range(60):
            text = "".join(rng.choice("aab cé") for _ in range(rng.randint(0, 80)))
            size = rng.choice([256, 260, 270, 300])
            fast = BPETokenizer()
            fast.train(text, size)
            with self.subTest(text=text, size=size):
                self.assertEqual(fast.merges, bpe.train_plain(text, size))

    def test_encode_matches_naive_on_random_texts(self):
        rng = random.Random(99)
        tok = trained()
        for _ in range(60):
            text = "".join(rng.choice("the caté \U0001F44B") for _ in range(rng.randint(0, 60)))
            with self.subTest(text=text):
                self.assertEqual(tok.encode(text), encode_naively(tok.merges, text))

    def test_runs_of_one_symbol(self):
        # Long runs are the classic place for overlap bugs in pair counting.
        for n in range(0, 12):
            text = "a" * n
            fast = BPETokenizer()
            fast.train(text, 262)
            self.assertEqual(fast.merges, bpe.train_plain(text, 262))
            self.assertEqual(fast.encode(text), encode_naively(fast.merges, text))


class TrainingRulesTests(unittest.TestCase):
    def test_train_plain_rejects_small_vocab(self):
        with self.assertRaisesRegex(ValueError, "at least 256"):
            bpe.train_plain("hello", 255)

    def test_count_is_overlapping_occurrences_not_replacements(self):
        # In "aaa bbb" the pair (a, a) occurs twice (overlapping) but only one
        # replacement can be made, so the sequence shrinks by 1: 7 -> 6.
        records = BPETokenizer().train("aaa bbb", 257)
        self.assertEqual(records[0]["pair"], (97, 97))
        self.assertEqual(records[0]["count"], 2)
        self.assertEqual(records[0]["seq_len_after"], 6)

    def test_readable_shows_spaces_and_newlines(self):
        self.assertEqual(bpe.readable(b"e \n"), "e\u2423\u23ce")
        self.assertEqual(bpe.readable(b"\xf0\x9f"), "\ufffd")

    def test_vocab_size_below_256_raises(self):
        for size in (255, 0, -1):
            with self.assertRaises(ValueError):
                BPETokenizer().train("hello", size)

    def test_vocab_size_256_learns_nothing(self):
        tok = BPETokenizer()
        self.assertEqual(tok.train("hello hello", 256), [])
        self.assertEqual(tok.merges, {})

    def test_stops_early_when_text_runs_out_of_pairs(self):
        tok = BPETokenizer()
        records = tok.train("a", 300)  # one byte: there is no pair at all
        self.assertEqual(records, [])
        self.assertEqual(tok.encode("a"), [97])

    def test_training_is_deterministic(self):
        first, second = trained(), trained()
        self.assertEqual(list(first.merges.items()), list(second.merges.items()))

    def test_training_again_starts_from_scratch(self):
        tok = trained("aaaa", 258)
        tok.train("bbbb", 257)
        self.assertEqual(tok.merges, {(98, 98): 256})
        self.assertEqual(len(tok.vocab), 257)

    def test_vocab_bytes_are_concatenations(self):
        tok = trained()
        for (a, b), new_id in tok.merges.items():
            self.assertEqual(tok.vocab[new_id], tok.vocab[a] + tok.vocab[b])

    def test_more_merges_never_make_the_text_longer(self):
        small, big = trained(vocab_size=270), trained(vocab_size=330)
        self.assertLessEqual(len(big.encode(TRAINING_TEXT)), len(small.encode(TRAINING_TEXT)))


class SaveLoadTests(unittest.TestCase):
    def test_save_load_gives_identical_encodings(self):
        tok = trained()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "tok.json"  # parent folder is created
            tok.save(path)
            loaded = BPETokenizer.load(path)
        self.assertEqual(loaded.merges, tok.merges)
        self.assertEqual(loaded.vocab, tok.vocab)
        for text in SAMPLE_TEXTS + [TRAINING_TEXT]:
            self.assertEqual(loaded.encode(text), tok.encode(text))

    def test_file_format(self):
        tok = trained("aaabdaaabac", 259)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tok.json"
            tok.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data, {"version": 1, "merges": [[97, 97, 256], [97, 98, 257], [256, 257, 258]]})

    def test_load_rejects_wrong_version(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tok.json"
            path.write_text(json.dumps({"version": 2, "merges": []}))
            with self.assertRaises(ValueError):
                BPETokenizer.load(path)

    def write_and_load(self, content):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tok.json"
            path.write_text(content, encoding="utf-8")
            return BPETokenizer.load(path)

    def test_load_rejects_unknown_symbol(self):
        # Merge 0 uses id 300, which is only created by a later merge.
        with self.assertRaisesRegex(ValueError, "does not exist yet"):
            self.write_and_load(json.dumps({"version": 1, "merges": [[300, 97, 256]]}))

    def test_load_rejects_a_repeated_pair(self):
        merges = [[97, 97, 256], [97, 97, 257]]
        with self.assertRaisesRegex(ValueError, "repeats the pair"):
            self.write_and_load(json.dumps({"version": 1, "merges": merges}))

    def test_load_rejects_corrupt_json_with_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "not a valid tokenizer file"):
            self.write_and_load("{bad")

    def test_load_rejects_wrong_shapes(self):
        for content in ("[]", '{"version": 1}'):
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, "not a valid tokenizer file"):
                self.write_and_load(content)

    def test_load_missing_file_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            BPETokenizer.load("/nonexistent/folder/tok.json")

    def test_load_rejects_out_of_order_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tok.json"
            path.write_text(json.dumps({"version": 1, "merges": [[97, 97, 300]]}))
            with self.assertRaises(ValueError):
                BPETokenizer.load(path)


if __name__ == "__main__":
    unittest.main()
