# LLM tokenization, explained with code

How does text become the numbers a language model actually reads, and why does that make
simple spelling questions hard for the model? This repo answers both with small Python
scripts you can run in a few seconds. It follows the two chapters on **tokenization** in
Andrej Karpathy's video [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI)
and turns every idea in them into something you can run and measure: a byte pair encoding
(BPE) tokenizer written from scratch in about 280 lines of standard-library Python, a
comparison with the real GPT-4 tokenizer, and a look at the exact token IDs a model receives
for `ubiquitous` and `strawberry`.

The video covers the topic **in two separate places**, so the repo has two parts:

| Part | Video chapter | Time | Link |
|---|---|---|---|
| [1: text to tokens](part1-text-to-tokens/README.md) | "tokenization" | 00:07:47 to 00:14:27 | [watch](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=467s) |
| [2: why models struggle with spelling](part2-spelling/README.md) | "tokenization revisited: models struggle with spelling" | 02:01:11 to 02:04:53 | [watch](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=7271s) |

Everything is in English, depends on one pinned library (`tiktoken`), and calls no LLM API,
so every number in the READMEs can be reproduced on your own machine.

## The big picture

```mermaid
flowchart LR
    T["text<br/>'hello world'"] --> B["UTF-8 bytes<br/>256 possible symbols"]
    B --> M["BPE merges<br/>frequent pairs become new symbols"]
    M --> I["token IDs<br/>[15339, 1917]"]
    I -- "Part 2: the model gets IDs, not letters" --> N(["neural network"])
```

- **Part 1** covers everything up to the token IDs: why we do not feed a network raw bits or characters, how
  BPE trades a bigger vocabulary for a shorter sequence, and how GPT-4's tokenizer behaves
  on the demos from the video.
- **Part 2** follows the last arrow, into the model: a model never sees the letters of a word, only
  the token IDs, which explains the `ubiquitous` and `strawberry` failures and why "just use
  characters" is not a free fix.

You do not need to know machine learning, only basic Python.

## Quickstart

Python 3.12 is what this repo was built and tested on. From a fresh clone:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then run the six scripts in this order. Step 2 of Part 1 saves the tokenizer that Part 1
step 3 and Part 2 step 3 compare against (if the file is missing, Part 1 step 3 trains a small
one in memory and Part 2 step 3 skips its "our BPE" row):

```bash
.venv/bin/python part1-text-to-tokens/step1_bytes.py
.venv/bin/python part1-text-to-tokens/step2_train_bpe.py
.venv/bin/python part1-text-to-tokens/step3_gpt4_tokenizer.py
.venv/bin/python part2-spelling/step1_what_the_model_sees.py
.venv/bin/python part2-spelling/step2_use_code.py
.venv/bin/python part2-spelling/step3_why_not_characters.py
```

And the tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Notes:

- Run everything from the repo root. The scripts find their files by path, so they also work
  from other folders, but the commands above assume the root.
- The first run of any `tiktoken` script downloads the `cl100k_base` vocabulary file once and
  caches it. After that nothing needs the network.
- On the laptop that built this repo, the six scripts together took about 2.4 seconds and the
  75 tests about 1.2 seconds. Real logs are in [`docs/evidence/`](docs/evidence/).
- Training a vocabulary-512 tokenizer on the 1.1 MB corpus takes about 1 second here.

## Map of the repo

| Step | What it does | Run it |
|---|---|---|
| Part 1, step 1: [`step1_bytes.py`](part1-text-to-tokens/step1_bytes.py) | Text to bits to bytes; the vocabulary-size versus sequence-length trade; characters are not bytes. | `.venv/bin/python part1-text-to-tokens/step1_bytes.py` |
| Part 1, core: [`bpe.py`](part1-text-to-tokens/bpe.py) | `BPETokenizer` with `train`, `encode`, `decode`, `save`, `load`. Standard library only. | imported by the steps and the tests |
| Part 1, step 2: [`step2_train_bpe.py`](part1-text-to-tokens/step2_train_bpe.py) | Trains on tinyshakespeare, prints the first merges and the compression curve, checks the round trip. | `.venv/bin/python part1-text-to-tokens/step2_train_bpe.py` |
| Part 1, step 3: [`step3_gpt4_tokenizer.py`](part1-text-to-tokens/step3_gpt4_tokenizer.py) | Reproduces the video's `cl100k_base` demos with `tiktoken`; compares vocabulary sizes and our tokenizer with GPT-4's. | `.venv/bin/python part1-text-to-tokens/step3_gpt4_tokenizer.py --text "your string"` |
| Part 2, step 1: [`step1_what_the_model_sees.py`](part2-spelling/step1_what_the_model_sees.py) | The letters a human sees next to the IDs a model gets, for `ubiquitous`, `strawberry` and the full question. | `.venv/bin/python part2-spelling/step1_what_the_model_sees.py --text " strawberry"` |
| Part 2, step 2: [`step2_use_code.py`](part2-spelling/step2_use_code.py) | The "use code" workaround: `word[::3]` and `word.count("r")`. | `.venv/bin/python part2-spelling/step2_use_code.py` |
| Part 2, step 3: [`step3_why_not_characters.py`](part2-spelling/step3_why_not_characters.py) | The same text as characters, bytes, our BPE, `cl100k_base`, `o200k_base`, with the attention-cost picture. | `.venv/bin/python part2-spelling/step3_why_not_characters.py --chars 5000` |
| Tests: [`tests/`](tests/) | `unittest`, fast, standard library plus `tiktoken`. | `.venv/bin/python -m unittest discover -s tests -v` |
| Data: [`data/`](data/README.md) | `tinyshakespeare.txt`, the training corpus, with its source and a checksum. | `shasum -a 256 data/tinyshakespeare.txt` |
| CI: [`.github/workflows/tests.yml`](.github/workflows/tests.yml) | Runs the tests and a smoke run of all six scripts on every push. | runs on GitHub |

## Words used in this repo

These four words are used the same way in every README. A few more terms: **UTF-8** is the
standard way to write each character as 1 to 4 bytes; a **code point** is a character's number
in Unicode; a **Transformer** is the network design behind current language models; a **regex**
(regular expression) is a text-matching pattern; **Tiktokenizer** is the tokenizer web page the
video uses (step 3 of Part 1 is a local equivalent).

- **Token**: one piece of text the tokenizer treats as a single unit, such as `hello`, ` world`
  (with its leading space) or a lone `h`.
- **Token ID**: the integer that names a token, such as 15339 for `hello`. IDs are labels, not
  quantities.
- **Vocabulary**: the full set of tokens a tokenizer knows. Its size is usually quoted as
  `n_vocab`, the highest token ID plus one. For `cl100k_base` that is 100,277 even though it has
  100,256 learned tokens and 5 special ones, because some IDs are unused (Part 1 step 3 shows
  the numbers).
- **Merge**: one BPE rule, "replace this pair of neighbouring tokens by a new token". Training
  learns merges one at a time; each adds one token to the vocabulary.

## What this does not cover

Deliberately left out, because the two chapters do not cover them:

- **Regex pre-tokenization.** GPT-2 and GPT-4 first split text into chunks with a regular
  expression and run BPE inside each chunk. Our tokenizer skips this to keep the merge loop
  clear. To see the real patterns, open the `pat_str` entries in
  `.venv/lib/python3.12/site-packages/tiktoken_ext/openai_public.py` after installing, or read
  Karpathy's [minbpe](https://github.com/karpathy/minbpe), whose `RegexTokenizer` uses the
  GPT-4 pattern by default.
- **SentencePiece.** A different tokenizer toolkit that learns directly from raw text. See
  Kudo and Richardson,
  [SentencePiece (arXiv 1808.06226)](https://arxiv.org/abs/1808.06226).
- **Special tokens in chat formats.** Real vocabularies reserve a few extra token IDs for
  control markers (end of text, for example). In `cl100k_base` the 100,256 learned tokens use IDs
  0 to 100,255 and the 5 special tokens sit at 100,257 to 100,260 and 100,276, with unused IDs
  in between, so the reported size 100,277 is the highest ID plus one (Part 1 step 3 prints
  the details). The same `openai_public.py` file lists each encoding's `special_tokens`.
- **Training a language model.** Nothing here trains a neural network. For the whole
  pretraining pipeline, see the sibling repo below.

## The bigger picture: the sibling repo

[`llm-pretraining-explained`](https://github.com/oCury/llm-pretraining-explained) covers the
whole pretraining pipeline from the same video, and its step 2 is a compact BPE. This repo is
the deep dive on tokenization only, so read that one for the full path from raw text to a
trained model and this one for everything about the tokenizer.

## References and credits

- Andrej Karpathy, [*Deep Dive into LLMs like ChatGPT*](https://www.youtube.com/watch?v=7xTGNNLPyMI).
  Part 1 follows the chapter ["tokenization"](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=467s)
  (00:07:47 to 00:14:27). Part 2 follows
  ["tokenization revisited: models struggle with spelling"](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=7271s)
  (02:01:11 to 02:04:53). The READMEs paraphrase the video in their own words; none of its
  text or images is copied here.
- [`tiktoken`](https://github.com/openai/tiktoken), OpenAI's BPE tokenizer library (MIT
  licence), pinned to 0.14.0. All GPT-4 token IDs and vocabulary sizes in this repo come from
  running it.
- Rico Sennrich, Barry Haddow and Alexandra Birch,
  [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909)
  (ACL 2016): subword units, including BPE, for the vocabularies of neural models.
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), Table 1, for
  the cost of self-attention used in Part 2 step 3.
- Byte-level model research mentioned in Part 2:
  [ByT5](https://arxiv.org/abs/2105.13626), [MEGABYTE](https://arxiv.org/abs/2305.07185) and
  [Byte Latent Transformer](https://arxiv.org/abs/2412.09871).
- `tinyshakespeare.txt` comes from Karpathy's
  [`char-rnn`](https://github.com/karpathy/char-rnn); see [`data/README.md`](data/README.md).

## How this repo was built

An orchestrator agent (Claude Code) took one request, "make a repo for the tokenization part
of this video, and watch out for the fact that it has two parts", and made every decision
itself, using a fixed team of specialist agents for building and reviewing. The process is
documented so you can reuse it:

- [`docs/how-this-was-built.md`](docs/how-this-was-built.md): the orchestration story, step by
  step.
- [`docs/decisions.md`](docs/decisions.md): every decision, why it was taken, and what was
  rejected.
- [`docs/design-spec.md`](docs/design-spec.md): the contract the agents built against.
- [`docs/costs.md`](docs/costs.md): what the run cost in tokens and dollars.
- [`docs/evidence/`](docs/evidence/): real logs of the tests, the script runs and the workflow.

## License

[MIT](LICENSE). Copyright André Cury.
