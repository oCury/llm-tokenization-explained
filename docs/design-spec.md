# Design spec: llm-tokenization-explained

> Contract for every agent that builds this repo. Written by the orchestrator on
> 2026-11-28 before any code existed. If the code and this spec disagree, fix one of
> them and record why in `docs/decisions.md`.

## 1. Goal

A small public GitHub repo, in English, that explains **tokenization** exactly as
Andrej Karpathy covers it in *Deep Dive into LLMs like ChatGPT*
(<https://www.youtube.com/watch?v=7xTGNNLPyMI>), with runnable Python code for every
idea. The video covers tokenization in **two separate parts**, and the repo mirrors that:

| Part | Video chapter | Time | Link |
|---|---|---|---|
| 1 | "tokenization" | 00:07:47 to 00:14:27 | <https://www.youtube.com/watch?v=7xTGNNLPyMI&t=467s> |
| 2 | "tokenization revisited: models struggle with spelling" | 02:01:11 to 02:04:53 | <https://www.youtube.com/watch?v=7xTGNNLPyMI&t=7271s> |

Audience: a Python developer who is new to ML. It must also serve as a portfolio
piece, so the process that built it is documented in `docs/`.

Sibling repo: <https://github.com/oCury/llm-pretraining-explained> covers the whole
pretraining pipeline; its step 2 is a compact BPE. This repo is the **deep dive on
tokenization only**. Link to the sibling once in the root README ("the bigger picture").

## 2. What the video says (paraphrase, never quote at length)

### Part 1 (07:47)
1. A neural network wants a **one-dimensional sequence** of symbols drawn from a
   **finite set**. Text on screen looks 2-D but is really one long sequence.
2. UTF-8 encoding turns text into **bits**: only 2 symbols, but a very long sequence.
3. Sequence length is a **precious resource**, so trade vocabulary size for length.
4. Group 8 bits into a **byte**: 256 possible symbols, sequence 8 times shorter.
   Think of the numbers as unique IDs (he swaps them for emojis), not as quantities.
5. **Byte Pair Encoding**: find the most common consecutive pair (his example is
   byte 116 followed by 32, i.e. `"t"` then a space), mint a new symbol with ID 256,
   replace every occurrence, repeat. Each merge shortens the sequence and grows the
   vocabulary.
6. A good vocabulary size in practice is about 100,000; **GPT-4 uses 100,277**.
7. Converting text to tokens and back is **tokenization**. Demo on the Tiktokenizer
   website with `cl100k_base`: `hello world` is 2 tokens (`hello` = 15339,
   ` world` = 1917); `helloworld` becomes `h` + `elloworld`; two spaces add token 220;
   it is **case sensitive**.

### Part 2 (02:01:11)
1. Models have "sharp edges"; spelling tasks are one of them.
2. Models **don't see characters, they see tokens**. Simple character-level tasks
   often fail.
3. Example: print every third character of `ubiquitous`. The model gets it wrong.
   On Tiktokenizer, `ubiquitous` is **3 tokens**. We can index letters; the model must
   have learned how many and which letters are packed inside each token.
4. Tokens exist mostly for **efficiency**. People would like byte- or character-level
   models, but sequences get very long and that is not solved yet.
5. Workaround: ask the model to **use code**. Copy-pasting the string into Python is
   easy; Python then indexes the characters. The right answer is `uqts`.
6. "How many r's in strawberry" went viral. Two difficulties combine: the model
   doesn't see characters, and models are not good at counting.

Verified facts (measured 2026-11-28 with `tiktoken==0.14.0`, `cl100k_base`):

| Input | Token IDs | Pieces |
|---|---|---|
| `hello world` | `[15339, 1917]` | `hello`, ` world` |
| `helloworld` | `[71, 96392]` | `h`, `elloworld` |
| `hello  world` (2 spaces) | `[15339, 220, 1917]` | `hello`, ` `, ` world` |
| `Hello world` | `[9906, 1917]` | `Hello`, ` world` |
| `ubiquitous` | `[392, 5118, 50855]` | `ub`, `iqu`, `itous` |
| ` ubiquitous` (leading space) | `[64564]` | ` ubiquitous` |
| `strawberry` | `[496, 675, 15717]` | `str`, `aw`, `berry` |
| `How many r's are in strawberry?` | `[4438, 1690, 436, 596, 527, 304, 73700, 30]` | ... ` strawberry` is ONE token |

`cl100k_base.n_vocab` = 100277 (100,256 merged tokens + special tokens; max ID 100276).
`gpt2.n_vocab` = 50257. `o200k_base.n_vocab` = 200019. `"ubiquitous"[::3]` = `uqts`.
`"strawberry".count("r")` = 3.

**Original insight to feature in Part 2:** inside a real question, ` strawberry` (with
its leading space) is a *single* token, so the model receives one ID and nothing about
its letters; the same word spelled `strawberry`, `Strawberry` or ` strawberry` maps to
different token sequences. Agents must re-measure this, not trust this table.

## 3. Repo layout (fixed)

```
llm-tokenization-explained/
  README.md                         root: overview, Mermaid diagram, quickstart, map
  LICENSE                           MIT, "Andre Cury"
  requirements.txt                  tiktoken==0.14.0 (only dependency)
  .gitignore                        .venv, __pycache__, */output/
  data/
    tinyshakespeare.txt             training corpus (copied from the sibling repo)
    README.md                       where it comes from + licence note
  part1-text-to-tokens/
    README.md
    step1_bytes.py                  text -> bits -> bytes, the length/vocab trade-off
    bpe.py                          BPETokenizer from scratch (the core of the repo)
    step2_train_bpe.py              train on the corpus, show merges + compression curve
    step3_gpt4_tokenizer.py         reproduce the Tiktokenizer demos with tiktoken
  part2-spelling/
    README.md
    step1_what_the_model_sees.py    token view of ubiquitous / strawberry / variants
    step2_use_code.py               the "use code" workaround, done in Python
    step3_why_not_characters.py     sequence length: chars vs bytes vs our BPE vs cl100k
  tests/
    __init__.py
    test_bpe.py                     our tokenizer (stdlib only)
    test_part1.py
    test_part2.py
  docs/
    design-spec.md                  this file
    decisions.md                    every orchestrator decision: what, why, alternatives
    how-this-was-built.md           the orchestration story (written last)
    costs.md                        token and dollar cost (written after the run)
    evidence/                       real logs: tests, runs, review findings, workflow
  .github/workflows/tests.yml       CI on push/PR
```

Folders use hyphens; scripts that import `bpe.py` add their folder to `sys.path`
(tests do the same). Every script runs from the repo root:
`.venv/bin/python part1-text-to-tokens/step2_train_bpe.py`.

## 4. Part 1 details

### step1_bytes.py
- Input: a short built-in sample that includes ASCII, an accented letter and one emoji
  (e.g. `"hello world, olá 👋"`), or `--text`.
- Print, as a small aligned table: characters, UTF-8 bytes, bits; symbols in the
  vocabulary (2 for bits, 256 for bytes) and sequence length for each.
- Show the first bytes both as numbers and as "IDs" (the emoji analogy, done in an
  original way, e.g. map each byte value to a fixed glyph from a list).
- Show that one emoji is 4 bytes and an accented letter is 2: characters != bytes.

### bpe.py (exact public API; tests depend on it)
```python
class BPETokenizer:
    def __init__(self) -> None                    # merges: dict[tuple[int,int], int], vocab: dict[int, bytes]
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> list[dict]
        # returns one record per merge: {"rank": i, "pair": (a, b), "new_id": 256+i,
        #   "count": n, "bytes": vocab[new_id], "seq_len_after": L}
        # vocab_size >= 256, else ValueError. Ties broken deterministically
        # (highest count, then smallest pair) so training is reproducible.
    def encode(self, text: str) -> list[int]       # applies merges in rank order (lowest rank first)
    def decode(self, ids: list[int]) -> str        # bytes -> str with errors="replace"
    def save(self, path) -> None                    # JSON: {"version": 1, "merges": [[a, b, new_id], ...]}
    @classmethod
    def load(cls, path) -> "BPETokenizer"
```
- Pure stdlib, byte-level (base vocabulary = 256 bytes), no regex pre-split in the core
  class (the video does not cover it). Keep functions short; comments explain why.
- Must train vocab 512 on the full tinyshakespeare in under 60 s on this laptop, and
  encode the full corpus in under 60 s. Measure and report. If too slow, use the
  standard incremental trick of only recounting pairs touched by the merge, but keep
  the plain version readable (a newcomer must follow it).

### step2_train_bpe.py
- Flags: `--vocab-size` (default 512), `--corpus` (default `data/tinyshakespeare.txt`),
  `--out` (default `part1-text-to-tokens/output/tokenizer.json`).
- Print the first ~10 merges as readable bytes (show the space as `␣`), so the reader
  sees what BPE learns first; check whether a `t` + space style merge shows up and
  say so honestly in the README either way.
- Print a compression curve table: vocab size 256, 300, 350, ..., final -> sequence
  length and bytes-per-token. This is the "trade-off" from the video, measured.
- Round-trip check: `decode(encode(text)) == text` on the corpus; print OK.

### step3_gpt4_tokenizer.py
- Uses `tiktoken`, `cl100k_base`. Reproduces each demo from Part 1 point 7 and prints
  IDs and pieces; prints `n_vocab` and compares with `gpt2` and `o200k_base`.
- `--text` lets the reader try their own string (a local Tiktokenizer).
- Compare our 512-token BPE with cl100k on the same paragraph: number of tokens.
- First run downloads the encoding file and caches it; say so in the README.

## 5. Part 2 details

### step1_what_the_model_sees.py
- For `ubiquitous`, ` ubiquitous`, `strawberry`, ` strawberry`, `Strawberry`,
  `STRAWBERRY` and the full question `How many r's are in strawberry?`: print the
  IDs the model receives and the pieces they stand for, side by side with the letters
  a human sees.
- Make the point visually: the model gets `[64564]`, not `u b i q u i t o u s`.
- Count, for each token, how many characters it packs, and how many `r`s it hides.

### step2_use_code.py
- Does both tasks in plain Python (`word[::3]`, `word.count("r")`) and prints them.
- Explains in comments and README why this is easy for the interpreter and hard for
  the model (copying a string is easy for a model; indexing letters inside tokens is not).
- No LLM API calls anywhere in the repo (see decisions.md D4).

### step3_why_not_characters.py
- On the same text (default: first 20,000 characters of the corpus), print sequence
  length for: characters, UTF-8 bytes, our BPE (if `part1-text-to-tokens/output/tokenizer.json`
  exists, else say how to create it), `cl100k_base`, `o200k_base`.
- Explain the cost: longer sequences mean more steps and attention work that grows
  with the square of the length (state it carefully; give the ratio we measured).
- Mention research on byte-level models only with primary links you opened
  (e.g. ByT5, MEGABYTE, Byte Latent Transformer on arXiv). If you cannot open the
  source, leave the claim out.

## 6. READMEs

Each part README: what the video says (paraphrase + timestamp link), the idea in our
own words, the code walk-through, "Run it", "What you should see" (real output pasted
from an actual run), "Try this" (2-3 small experiments), previous/next links.

Root README: one-paragraph pitch; Mermaid diagram (text -> bytes -> BPE merges ->
token IDs -> model; and the Part 2 consequence "model sees IDs, not letters");
quickstart (venv, `pip install -r requirements.txt`, the six commands, the test
command); map table of parts and steps; "What this does not cover" (regex
pre-tokenization used by GPT-2/GPT-4, SentencePiece, special tokens in chat formats,
with one-line pointers); credits (Karpathy's video with timestamps, tiktoken, Sennrich
et al. 2016 BPE paper, tinyshakespeare from char-rnn); "How this repo was built" link
to `docs/how-this-was-built.md`; license.

## 7. Rules for all agents

- English only, original wording. Never copy paragraphs from the video transcript,
  minbpe, nanoGPT, tiktoken docs or blog posts. No screenshots of the video.
- Every number about a real system must come from (a) running tiktoken here, or (b) a
  primary source you actually opened. Otherwise leave it out.
- "What you should see" sections paste real output from a run you did.
- Code for newcomers: short functions (< 50 lines), comments that explain why, no tricks.
- Tests: `unittest`, fast (< 30 s total), no network except tiktoken's cached file;
  tests that need tiktoken skip cleanly with a message if the encoding cannot load.

## 8. CI

`.github/workflows/tests.yml`: on push and pull_request; ubuntu-latest; Python 3.12;
`pip install -r requirements.txt`; `python -m unittest discover -s tests -v`; smoke run of
all six scripts with a small vocab (`step2_train_bpe.py --vocab-size 300`). Use the
current major versions of `actions/checkout` and `actions/setup-python` that run on
Node 24 (the sibling repo got a Node 20 deprecation warning); verify the versions on
their GitHub release pages.

## 9. Done means

1. All six scripts run clean from the repo root.
2. `.venv/bin/python -m unittest discover -s tests -v` passes.
3. Every README's pasted output matches a real run.
4. Two independent reviews done, findings fixed or skipped with a reason.
5. `docs/how-this-was-built.md`, `docs/decisions.md`, `docs/evidence/` complete.
