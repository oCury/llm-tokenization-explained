"""Byte Pair Encoding (BPE) from scratch, standard library only.

The idea in three sentences
---------------------------
Start from raw UTF-8 bytes (256 possible symbols). Find the pair of neighbouring
symbols that occurs most often, give that pair a brand-new symbol (ID 256, then 257,
...), and rewrite the text with the new symbol. Repeat until the vocabulary is as big
as you want; every round makes the sequence shorter and the vocabulary one larger.

How this file is organised
--------------------------
1. `count_pairs` / `merge` / `train_plain`: the idea written the obvious way. Easy to
   read, but it rescans the whole text for every merge, so it is slow on a big corpus.
   We keep it because it is the best explanation and the oracle our tests compare
   against.
2. `_Sequence`: the same algorithm made fast. Instead of rescanning, it remembers where
   each pair lives and only updates the few counts a merge touches. It gives
   *exactly* the same answer as the plain version (tests check this).
3. `BPETokenizer`: the public class (train / encode / decode / save / load).

Deliberately left out: the regex "pre-split" that GPT-2 and GPT-4 apply before BPE
(see docs/decisions.md, D6). Here BPE runs over the whole text as one byte sequence.
"""

import json
from collections import Counter
from pathlib import Path

BASE_VOCAB_SIZE = 256  # one symbol per possible byte value
FORMAT_VERSION = 1
NONE = -1  # "no neighbour" / "deleted slot" marker inside _Sequence


# ---------------------------------------------------------------------------
# 1. The idea, written the plain way
# ---------------------------------------------------------------------------

def count_pairs(ids):
    """Count how often each pair of neighbouring symbols occurs."""
    return Counter(zip(ids, ids[1:]))


def merge(ids, pair, new_id):
    """Return a new list where every non-overlapping `pair` is replaced by `new_id`.

    Scanning left to right means that in "a a a" the first two a's merge and the
    third stays alone. Every implementation has to make this choice; this one picks
    the leftmost.
    """
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2  # skip both members of the pair
        else:
            out.append(ids[i])
            i += 1
    return out


def readable(piece):
    """Make invisible characters visible in a token's bytes.

    A space becomes an open box and a newline a return arrow, so a token such as
    b"e " is printed as "e␣". Bytes that are only part of a character show up as
    the replacement character, which is expected (see the Part 1 README).
    """
    text = piece.decode("utf-8", errors="replace")
    return text.replace(" ", "␣").replace("\n", "⏎")


def best_pair(counts):
    """Most frequent pair. Ties go to the smallest pair so training is reproducible."""
    top = max(counts.values())
    return min(pair for pair, n in counts.items() if n == top)


def train_plain(text, vocab_size):
    """Slow but readable training loop. Returns the merges as {pair: new_id}."""
    if vocab_size < BASE_VOCAB_SIZE:
        raise ValueError(f"vocab_size must be at least {BASE_VOCAB_SIZE}, got {vocab_size}")
    ids = list(text.encode("utf-8"))
    merges = {}
    for new_id in range(BASE_VOCAB_SIZE, vocab_size):
        counts = count_pairs(ids)
        if not counts:
            break  # fewer than two symbols left: nothing more to merge
        pair = best_pair(counts)
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
    return merges


# ---------------------------------------------------------------------------
# 2. The same algorithm, fast
# ---------------------------------------------------------------------------

class _Sequence:
    """A symbol sequence stored as a linked list, with a live index of its pairs.

    Why a linked list: merging two neighbours must be cheap and must not shift the
    rest of the data. We never delete from a Python list (that is O(n)); we blank the
    right-hand slot and re-link its neighbours.

    `counts[pair]` is how many times the pair occurs right now. `where[pair]` is a
    list of left-hand slots where the pair *was* seen; it may contain stale entries
    (a slot that has since changed), so every entry is re-checked before use.
    """

    def __init__(self, ids):
        n = len(ids)
        self.tok = list(ids)
        self.prev = [i - 1 if i > 0 else NONE for i in range(n)]
        self.next = [i + 1 if i + 1 < n else NONE for i in range(n)]
        self.length = n
        self.counts = Counter(zip(ids, ids[1:]))
        self.where = {}
        for i in range(n - 1):
            self.where.setdefault((ids[i], ids[i + 1]), []).append(i)

    def merge_pair(self, pair, new_id):
        """Replace every occurrence of `pair` (left to right) by `new_id`."""
        a, b = pair
        for i in sorted(set(self.where.get(pair, ()))):
            j = self.next[i]
            if self.tok[i] != a or j == NONE or self.tok[j] != b:
                continue  # stale entry: this spot already changed
            self._merge_at(i, j, new_id)
        self.counts.pop(pair, None)
        self.where.pop(pair, None)

    def _merge_at(self, i, j, new_id):
        """Merge the neighbours at slots i and j, fixing only the counts it touches."""
        a, b = self.tok[i], self.tok[j]
        self._add_count((a, b), -1)
        left, right = self.prev[i], self.next[j]
        if left != NONE:  # pair (left, a) disappears, pair (left, new) appears
            self._add_count((self.tok[left], a), -1)
            self._add_count((self.tok[left], new_id), +1, slot=left)
        if right != NONE:  # pair (b, right) disappears, pair (new, right) appears
            self._add_count((b, self.tok[right]), -1)
            self._add_count((new_id, self.tok[right]), +1, slot=i)
        self.tok[i] = new_id
        self.tok[j] = NONE  # blank the right slot, then skip over it
        self.next[i] = right
        if right != NONE:
            self.prev[right] = i
        self.length -= 1

    def _add_count(self, pair, delta, slot=None):
        n = self.counts[pair] + delta
        if n > 0:
            self.counts[pair] = n
        else:
            self.counts.pop(pair, None)  # keep only pairs that really exist
        if slot is not None:
            self.where.setdefault(pair, []).append(slot)

    def to_list(self):
        out = []
        i = 0 if self.tok else NONE
        while i != NONE:
            out.append(self.tok[i])
            i = self.next[i]
        return out


# ---------------------------------------------------------------------------
# 3. The tokenizer
# ---------------------------------------------------------------------------

class BPETokenizer:
    """A byte-level BPE tokenizer.

    merges: {(left_id, right_id): new_id}, stored in the order they were learned,
            so dict order is the merge rank (first = rank 0 = applied first).
    vocab:  {id: bytes}, the bytes each symbol stands for.
    """

    def __init__(self):
        self._reset()

    def _reset(self):
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}

    def train(self, text, vocab_size, verbose=False):
        """Learn `vocab_size - 256` merges from `text`.

        Returns one record per merge:
        {"rank", "pair", "new_id", "count", "bytes", "seq_len_after"}.

        `count` is how many times the pair occurred when it was chosen. For a pair of
        the same symbol twice, such as (a, a), occurrences overlap in a run "aaa", so
        `count` can be larger than the number of replacements actually made. Compare
        `seq_len_after` between records to see how many symbols a merge really saved.
        Stops early (fewer records) if the text runs out of pairs to merge.
        """
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {BASE_VOCAB_SIZE}, got {vocab_size}")
        self._reset()  # training always starts from a clean slate
        seq = _Sequence(list(text.encode("utf-8")))
        records = []
        for rank in range(vocab_size - BASE_VOCAB_SIZE):
            if not seq.counts:
                break
            pair = best_pair(seq.counts)
            records.append(self._learn_merge(seq, pair, rank))
            if verbose:
                self._print_record(records[-1])
        return records

    def _learn_merge(self, seq, pair, rank):
        new_id = BASE_VOCAB_SIZE + rank
        count = seq.counts[pair]  # read before the merge removes it
        seq.merge_pair(pair, new_id)
        self.merges[pair] = new_id
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return {"rank": rank, "pair": pair, "new_id": new_id, "count": count,
                "bytes": self.vocab[new_id], "seq_len_after": seq.length}

    @staticmethod
    def _print_record(r):
        print(f"merge {r['rank']:>4}: {r['pair']} -> {r['new_id']}  "
              f"({r['count']} times) {r['bytes']!r}  length now {r['seq_len_after']}")

    def encode(self, text):
        """Text -> token IDs. Merges are applied in the order they were learned.

        Order matters: an early merge can use up symbols a later merge wanted, and
        the later merge may even have been learned *because* of the early one.
        Applying them in rank order reproduces exactly what training did.
        """
        seq = _Sequence(list(text.encode("utf-8")))
        for pair, new_id in self.merges.items():
            if pair in seq.where:  # skip merges that cannot apply to this text
                seq.merge_pair(pair, new_id)
        return seq.to_list()

    def decode(self, ids):
        """Token IDs -> text. Bytes that are not valid UTF-8 become U+FFFD."""
        try:
            data = b"".join(self.vocab[i] for i in ids)
        except KeyError as err:
            raise ValueError(f"unknown token id: {err.args[0]}") from None
        return data.decode("utf-8", errors="replace")

    def save(self, path):
        """Write the merges as JSON. Everything else can be rebuilt from them."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        merges = [[a, b, new_id] for (a, b), new_id in self.merges.items()]
        path.write_text(json.dumps({"version": FORMAT_VERSION, "merges": merges}) + "\n",
                        encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Read a tokenizer saved by `save`. Raises ValueError for any bad file."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            raise ValueError(f"{path}: not a valid tokenizer file: {err}") from None
        if not isinstance(data, dict) or "merges" not in data:
            raise ValueError(f"{path}: not a valid tokenizer file: expected an object with 'merges'")
        if data.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer file version: {data.get('version')!r}")
        tok = cls()
        for rank, (a, b, new_id) in enumerate(data["merges"]):
            tok._add_loaded_merge(rank, a, b, new_id)
        return tok

    def _add_loaded_merge(self, rank, a, b, new_id):
        """Check one merge from a file, then add it."""
        if new_id != BASE_VOCAB_SIZE + rank:
            raise ValueError(f"merge {rank} has id {new_id}, expected {BASE_VOCAB_SIZE + rank}")
        if a not in self.vocab or b not in self.vocab:
            raise ValueError(f"merge {rank} uses a symbol that does not exist yet")
        if (a, b) in self.merges:
            # Two merges for one pair would silently replace the first, changing encodings.
            raise ValueError(f"merge {rank} repeats the pair ({a}, {b})")
        self.merges[(a, b)] = new_id
        self.vocab[new_id] = self.vocab[a] + self.vocab[b]
