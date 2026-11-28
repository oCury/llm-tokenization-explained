# Part 1: from text to tokens

> Video chapter: **"tokenization"**, 07:47 to 14:27 of Andrej Karpathy's
> [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=467s).
> Previous: [root README](../README.md) | Next: [Part 2, why models struggle with spelling](../part2-spelling/README.md)

## What the video says

In this chapter Karpathy explains how text gets into a neural network at all (summarised
here in my own words, with approximate video timestamps so you can jump to each point):

1. **07:48.** A network wants a **one-dimensional sequence** of symbols taken from a **finite
   set**. Text on a screen looks two-dimensional, but underneath it is one long line of symbols.
2. **08:32.** UTF-8 turns text into bits. That gives only two symbols but a very long line.
3. **09:01.** The length of the line is a limited budget, so we trade: more symbols, shorter
   line. Grouping 8 bits into a byte gives 256 symbols and a line 8 times shorter. The numbers
   are just labels (he swaps them for emojis to make the point), not quantities.
4. **11:00.** **Byte Pair Encoding (BPE)** goes further. Find the most common pair of
   neighbours (his example is byte 116 followed by 32, a `t` and then a space), create a
   brand-new symbol for it with ID 256, rewrite the text with it, and repeat. The line gets
   shorter and the vocabulary grows by one each round.
5. **11:32.** In practice a vocabulary of about 100,000 works well, and he says GPT-4 uses
   100,277. Step 3 below shows exactly what that number counts.
6. **12:04.** Going from text to tokens and back is **tokenization**.
7. **12:32.** On a tokenizer web page (the video uses Tiktokenizer; step 3 is a local
   equivalent) with `cl100k_base`, `hello world` is two tokens, a missing or doubled space
   changes the tokens, and the tokenizer is case sensitive: `Hello world` differs from
   `hello world`, and an all-caps version splits into three tokens (13:30).
8. **13:30 to 14:01.** He says he will loop back to tokenization later in the video. That is
   [Part 2](../part2-spelling/README.md). He closes by showing a longer text that becomes a
   sequence of 62 tokens. The exact text is not legible in the auto-captions, so this repo
   does not reproduce that number.

A note on terms: **UTF-8** is the standard way of writing every character as one to four
bytes. **Unicode** is the big catalogue of characters; each one has a number called its
**code point**. A **regex** is a text-matching pattern. And "symbol" is the video's general term for one unit of the sequence (a bit, a
byte, or a merged pair). Once a symbol is in the tokenizer's vocabulary it is a **token**, and
its integer label is the **token ID**. A **merge** is one BPE rule that creates a new token. The
[root README](../README.md#words-used-in-this-repo) lists these four terms.

## The idea in other words

Think of compressing a text file, except that the "compressed" form is the thing a model
reads. BPE does not know any grammar. It only counts. The most common neighbouring pair gets
a name of its own, and then the new name can itself become part of a pair, so frequent
words and word-endings end up as one symbol while rare strings stay spelled out in bytes.

Two properties follow, and Part 2 depends on both:

- In the usual setup the tokenizer is built **before the model trains** and then stays fixed.
  The model never sees raw letters, only the IDs that come out of it.
- The pieces are decided by **frequency in the training text**, not by meaning or by
  spelling. A piece can be a whole word, half a word, or one space.

## The code, step by step

| File | What it does |
|---|---|
| [`step1_bytes.py`](step1_bytes.py) | Text to bits to bytes. Measures the vocabulary-size versus sequence-length trade and shows that characters are not bytes. |
| [`bpe.py`](bpe.py) | The tokenizer itself: `train`, `encode`, `decode`, `save`, `load`. Pure standard library. |
| [`step2_train_bpe.py`](step2_train_bpe.py) | Trains `bpe.py` on `data/tinyshakespeare.txt`, prints what it learns first, the compression curve, and a round-trip check. Saves `output/tokenizer.json`. |
| [`step3_gpt4_tokenizer.py`](step3_gpt4_tokenizer.py) | Uses `tiktoken` to reproduce the video's Tiktokenizer demos and compares GPT-4's tokenizer with ours. |

### Walk-through of `bpe.py`

The file is built in three layers so you can stop reading when you have the idea.

**Layer 1, the idea (`count_pairs`, `merge`, `train_plain`).** Count neighbouring pairs, pick
the most frequent, replace it everywhere with a new ID, repeat. About 40 lines, and it is the
whole algorithm. If two pairs tie, the smaller pair of IDs wins, so training the same text
twice gives the same tokenizer.

**Layer 2, the same thing made fast (`_Sequence`).** The plain version rescans the whole text
for every merge. That is fine for a paragraph, but on the 1.1 MB corpus it takes
about 20 seconds ([log](../docs/evidence/02b-plain-vs-fast.txt)). `_Sequence` keeps the text as a linked list and remembers where each pair
lives, so a merge only touches the few counts next to it. It returns *exactly* the same merges
as layer 1: the tests compare them on random texts, and on the full corpus the two trainers
gave identical merges. Read layer 1 first; treat layer 2 as an optimisation of it.

**Layer 3, the class (`BPETokenizer`).**

- `train(text, vocab_size)` learns `vocab_size - 256` merges and returns one record per
  merge (rank, pair, new ID, count, bytes, sequence length afterwards).
- `encode(text)` starts from the bytes and applies the learned merges **in the order they
  were learned**. Training counts pairs and picks the most frequent; encoding does no
  counting at all, it only replays the learned list, in order, on any new text. The order
  matters: a merge learned later may only exist because an earlier
  one happened first, and an early merge can use up symbols a later one wanted.
- `decode(ids)` joins the bytes of each ID and decodes UTF-8. Bytes that do not form valid
  UTF-8 become the replacement character instead of crashing. See
  [A token is a chunk of bytes](#a-token-is-a-chunk-of-bytes-not-always-a-character) for when
  that really happens.
- `save` / `load` write and read a small JSON file. Only the merges are stored; the byte
  vocabulary is rebuilt from them.

Two details about the records `train` returns: `count` is how often the pair occurred when it
was chosen. For a pair of one symbol twice, such as (a, a) in a run `aaa`, occurrences
overlap, so `count` can be larger than the number of replacements actually made (the
`seq_len_after` field shows the real saving).

### A token is a chunk of bytes, not always a character

"Byte-level" BPE means the starting alphabet is the 256 possible byte values. Any text, in
any language or with any emoji, is a sequence of bytes, so no input is ever "unknown".

The price is that a token can hold only part of a character. Our tokenizer trained on
ASCII-only Shakespeare never splits a character (every ASCII character is one byte), so you
cannot see this with `bpe.py` on its own training text. Real tokenizers show it, and step 3
prints this demo:

```text
Tokens are bytes, not always characters: '👋' is 4 UTF-8 bytes
  token  9468 holds bytes [240, 159] decoded alone: '�'
  token   239 holds bytes [145]      decoded alone: '�'
  token   233 holds bytes [139]      decoded alone: '�'
  all 3 tokens decoded together: '👋'
```

Decoding the pieces one by one gives the replacement character `�`; decoding them together
restores the emoji. This is why a model can emit IDs that do not form valid UTF-8 on their
own, why streamed output can briefly show `�`, and why `decode` uses `errors="replace"`
instead of crashing.

Deliberately not here: the regex that GPT-2 and GPT-4 apply to split text into chunks before
BPE. The video does not cover it; the root README lists it under "What this does not cover".

## Run it

From the repo root, after the setup in the [root README](../README.md#quickstart):

```bash
.venv/bin/python part1-text-to-tokens/step1_bytes.py
.venv/bin/python part1-text-to-tokens/step2_train_bpe.py
.venv/bin/python part1-text-to-tokens/step3_gpt4_tokenizer.py
```

Run them in this order: step 2 saves the tokenizer that step 3 (and Part 2 step 3) compare
against. If the file is missing, step 3 trains a small one in memory instead.

Useful flags:

| Script | Flag | Meaning |
|---|---|---|
| `step1_bytes.py` | `--text "..."` | Analyse your own string instead of the built-in sample. |
| `step2_train_bpe.py` | `--vocab-size N` | Final vocabulary size, at least 256. Default 512. |
| `step2_train_bpe.py` | `--corpus PATH` | Any UTF-8 text file. Default `data/tinyshakespeare.txt`. |
| `step2_train_bpe.py` | `--out PATH` | Where to save the JSON. Default `part1-text-to-tokens/output/tokenizer.json`. |
| `step3_gpt4_tokenizer.py` | `--text "..."` | Also tokenize your string with `cl100k_base`. A tiny local Tiktokenizer. |

`step3` downloads the `cl100k_base` encoding the first time and tiktoken caches it, so it
needs internet once.

## What you should see

Everything below is pasted from real runs on the machine that built this repo
(Python 3.12, `tiktoken==0.14.0`, 2026-11-28). Timings will differ on your computer; the
counts and IDs will not. The full logs, with wall times, are in
[`docs/evidence/02-part1-run.txt`](../docs/evidence/02-part1-run.txt).

### `step1_bytes.py`

```text
Text: 'hello world, olá 👋'

The same text at three levels of detail
  level        symbols in vocabulary    sequence length
  characters   very large (Unicode)                  18
  bytes        256                                   22
  bits         2                                    176
  Going from bits to bytes made the sequence 8x shorter.

Characters are not bytes
  code point  bytes  as numbers               char
  U+0068      1      [104]                    'h'
  U+0065      1      [101]                    'e'
  U+006C      1      [108]                    'l'
  U+006C      1      [108]                    'l'
  U+006F      1      [111]                    'o'
  U+0020      1      [32]                     ' '
  U+0077      1      [119]                    'w'
  U+006F      1      [111]                    'o'
  U+0072      1      [114]                    'r'
  U+006C      1      [108]                    'l'
  U+0064      1      [100]                    'd'
  U+002C      1      [44]                     ','
  U+0020      1      [32]                     ' '
  U+006F      1      [111]                    'o'
  U+006C      1      [108]                    'l'
  U+00E1      2      [195, 161]               'á'
  U+0020      1      [32]                     ' '
  U+1F44B     4      [240, 159, 145, 139]     '👋'

The first 12 bytes, as numbers and as opaque IDs
  numbers: [104, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 44]
  glyphs:  ⡨ ⡥ ⡬ ⡬ ⡯ ⠠ ⡷ ⡯ ⡲ ⡬ ⡤ ⠬
  Each glyph is only a label for one of 256 symbols. What matters to a model is
  which symbol it is, not the number or picture we use to write it down.

18 characters became 22 bytes (4 extra), because
accented letters take 2 bytes and emoji take up to 4 in UTF-8.
Bytes are the first rung of the ladder. Byte Pair Encoding (bpe.py) climbs further:
it adds new symbols for common byte pairs, trading a bigger vocabulary for a
shorter sequence.
```

An emoji costs 4 bytes and an accented letter 2, so characters and bytes are different
things. Going from bits to bytes shortens the line 8 times and costs nothing but a bigger
alphabet.

### `step2_train_bpe.py`

```text
Corpus: tinyshakespeare.txt, 1,115,394 characters, 1,115,394 bytes
Trained 256 merges (vocab 512) in 0.91 s

The first 10 merges (a space is shown as the open box)
  'times' = how often the pair occurred when it was chosen (overlapping repeats count)
  rank  new id  pair of ids    times   new symbol
  0     256     (101, 32)      27643   e␣
  1     257     (116, 104)     22739   th
  2     258     (116, 32)      16508   t␣
  3     259     (115, 32)      15364   s␣
  4     260     (100, 32)      14165   d␣
  5     261     (44, 32)       14098   ,␣
  6     262     (111, 117)     12730   ou
  7     263     (101, 114)     11771   er
  8     264     (105, 110)     10606   in
  9     265     (121, 32)      10283   y␣

The video's example pair (116, 32) = 't' then a space was merged at rank 2 (new id 258), 16508 times.

Compression curve: a bigger vocabulary gives a shorter sequence
  vocab size  sequence length  bytes per token
         256        1,115,394             1.00
         300          788,667             1.41
         350          695,868             1.60
         400          640,353             1.74
         450          602,225             1.85
         500          574,057             1.94
         512          568,210             1.96

Round trip decode(encode(text)) == text: OK
  1,115,394 bytes -> 568,210 tokens in 0.87 s

Saved tokenizer to part1-text-to-tokens/output/tokenizer.json
```

What to notice:

- **The very first merge is `e` plus a space** (27,643 times), not the `t`-plus-space of the
  video. The video's pair is not wrong, it is just an example: here it comes third (rank 2,
  16,508 times). Which pair wins depends on the text it is trained on.
- **Spaces are everywhere.** Six of the first ten merges end in a space (`e␣`, `t␣`, `s␣`,
  `d␣`, `,␣`, `y␣`): BPE learned that words usually end right before a space, without being
  told what a word is. Note that these spaces stick to the **end** of a word. GPT-4 does the
  opposite (see the step 3 notes), for a reason that has nothing to do with BPE itself.
- **Diminishing returns.** The first 44 merges (256 to 300) cut the sequence by 29%. The next
  212 merges (300 to 512) cut it by another 28% of what was left at 300. In this run each
  merge saved fewer symbols than the one before.
- **Speed.** Training 256 merges took about 0.9 s here. The readable `train_plain` took about
  20 s on the same corpus (21.3 s in [this log](../docs/evidence/02b-plain-vs-fast.txt)) and
  learned the same merges, in the same order.

### `step3_gpt4_tokenizer.py`

```text
Encoding: cl100k_base (GPT-4), n_vocab = 100,277

The video's demos
  'hello world'
    2 tokens: [15339, 1917]
    pieces:  ['hello', '␣world']
  'helloworld'
    2 tokens: [71, 96392]
    pieces:  ['h', 'elloworld']
  'hello  world'
    3 tokens: [15339, 220, 1917]
    pieces:  ['hello', '␣', '␣world']
  'Hello world'
    2 tokens: [9906, 1917]
    pieces:  ['Hello', '␣world']
  'HELLO WORLD'
    3 tokens: [51812, 1623, 51991]
    pieces:  ['HEL', 'LO', '␣WORLD']

Vocabulary sizes (n_vocab = highest token ID + 1)
  encoding      n_vocab  learned tokens  special tokens
  gpt2           50,257          50,256               1
  cl100k_base   100,277         100,256               5
  o200k_base    200,019         199,998               2

cl100k_base: 100,256 learned tokens use IDs 0 to 100,255.
Its special tokens sit at these IDs, with unused IDs in between:
   100257  <|endoftext|>
   100258  <|fim_prefix|>
   100259  <|fim_middle|>
   100260  <|fim_suffix|>
   100276  <|endofprompt|>

Tokens are bytes, not always characters: '👋' is 4 UTF-8 bytes
  token  9468 holds bytes [240, 159] decoded alone: '�'
  token   239 holds bytes [145]      decoded alone: '�'
  token   233 holds bytes [139]      decoded alone: '�'
  all 3 tokens decoded together: '👋'

Our 512-token BPE (loaded from part1-text-to-tokens/output/tokenizer.json) vs cl100k_base
  text             characters  bytes   ours  cl100k
  Shakespeare             147    147     79      34
  modern English          144    144     84      28
```

What to notice:

- `hello world` is **2 tokens** and, in GPT-4's tokenizer, the space is **glued to the front of
  `world`** (` world` = 1917).
- Remove the space and you get `h` + `elloworld`: there is no single token for
  `helloworld`, so the same letters tokenize differently.
- Two spaces cost an extra token (220, a lone space).
- `Hello` and `hello` get different IDs: the tokenizer is **case sensitive**. All caps is
  worse: `HELLO WORLD` is 3 tokens (`HEL`, `LO`, ` WORLD`), consistent with the all-caps case
  in the video (the auto-captions of that moment are ambiguous).
- **Leading space versus trailing space.** Our own merges stick the space to the *end* of a
  word (`e␣`, `t␣`), while GPT-4 attaches it to the *start* of the next word (` world`). That
  difference does not come from BPE. GPT-4 first splits the text into chunks with a regular
  expression whose pattern lets one leading space stick to the following letters, and BPE then
  runs inside each chunk. We run BPE over the raw bytes with no pre-split, so the merges are
  free to glue the space to whichever side is more frequent, which on our corpus is mostly the
  end of a word. In one measurement of our 512-token tokenizer, 82 of the 104 learned tokens
  that contain a space end with it and 28 start with it. See "Regex pre-tokenization" in the
  [root README](../README.md#what-this-does-not-cover).
- **What `100,277` counts.** `n_vocab` is the *highest token ID plus one*, not the number of
  tokens in use. `cl100k_base` has 100,256 learned tokens (IDs 0 to 100,255) and 5 special
  tokens at IDs 100,257 to 100,260 and 100,276, with unused IDs in between. So the 100,277
  the video quotes is that same highest-ID-plus-one number. (Source: the encodings defined in
  tiktoken's `tiktoken_ext/openai_public.py`, and the numbers printed above.)
- Our tiny 512-token tokenizer needs two to three times as many tokens as GPT-4's on the
  same text (79 against 34 on the Shakespeare sample, 84 against 28 on the modern sentence).
  Ours was trained on 1 MB of old English; `cl100k_base` has about 100,000 learned pieces. A
  bigger vocabulary does give a shorter sequence, but this gap also reflects different training
  data and the regex pre-split, so it is not vocabulary size alone.

## Try this

1. **Move along the curve.** Run `step2_train_bpe.py --vocab-size 300 --out part1-text-to-tokens/output/try300.json`
   and then the same with `--vocab-size 2000` and `try2000.json`. Does the bytes-per-token number
   keep climbing at the same speed? (The `--out` keeps your default 512 tokenizer untouched, so the
   step 3 and Part 2 numbers above still match.)
2. **Train on something else.** Point `--corpus` at any text file you have (your own notes,
   a README) and look at the first ten merges. They tell you what is common in that text.
   Use `--out` so you do not overwrite the Shakespeare tokenizer that Part 2 uses.
3. **Break the tokenizer.** Run `step3_gpt4_tokenizer.py --text "..."` with a sentence in
   your own language, with an emoji, and with a long run of the same letter. Which one costs
   the most tokens per character?
4. **Order matters.** In `bpe.py`, inside `BPETokenizer.encode`, replace `self.merges.items()`
   with `reversed(self.merges.items())`, then run
   `.venv/bin/python -m unittest tests.test_bpe -k lowest_rank -v` and watch it fail. Put it back
   afterwards. Encoding replays the merges in the order they were learned; reversing the order
   changes the result.

## Tests

```bash
.venv/bin/python -m unittest tests.test_bpe tests.test_part1 -v
```

They check, among other things: a round trip on ASCII, accented text and emoji; clear errors for
a missing, empty or corrupt corpus or tokenizer file; a
hand-worked example (`aaabdaaabac`) whose merges and IDs are computed on paper; that merges
are applied in rank order; that the fast trainer matches the plain one on random texts; that
save and load give identical encodings; and the tiktoken IDs shown above (these skip with a
message if the encoding cannot be loaded).

Previous: [root README](../README.md) | Next: [Part 2, why models struggle with spelling](../part2-spelling/README.md)
