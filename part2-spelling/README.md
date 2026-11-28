# Part 2: tokenization revisited, why models struggle with spelling

Previous: [Part 1, text to tokens](../part1-text-to-tokens/README.md) | Up: [root README](../README.md)

## What the video says

In the chapter ["tokenization revisited: models struggle with spelling"](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=7271s)
(02:01:11 to 02:04:53) Karpathy returns to tokens, as promised in Part 1, to explain a family of odd
failures. In my own words, with approximate timestamps:

- **02:01:31.** Letters are invisible to the model: it works on token chunks, so letter-level
  chores fail more often than you would expect.
- **02:01:31 to 02:02:31.** His example is to ask for every third character of `ubiquitous`.
  His first guess at the cause is shaky "mental arithmetic" (keeping track of positions). He
  thinks the more important cause is the tokens: on the Tiktokenizer page the word is 3 tokens,
  and during training the model has to work out for itself which letters, and how many, sit
  inside each token.
- **02:02:31.** Tokens exist mostly for efficiency. Many people would like byte- or
  character-level models, but those make sequences very long and, he says, nobody knows how to
  handle that yet.
- **02:03:01.** The workaround is to have the model run a short program: copying the string
  into Python is easy, and Python can index characters. The right answer is `uqts`. This only
  works if the chat has a tool that actually runs the code.
- **02:03:32 to 02:04:30.** "How many r's in strawberry?" went viral because two weaknesses
  stack: no view of letters, and shaky counting. He notes that the question now works and
  suspects it may have been hard-coded, but says he is not sure.

## The idea in our own words

Part 1 ended with text turning into a list of integers. This part is about what that costs.
When you read `strawberry`, you see ten letters. The model is handed a short list of numbers, and each
number names a chunk of text from a fixed dictionary. Nothing in the number `73700` tells you it is
spelled s-t-r-a-w-b-e-r-r-y. Whatever the model knows about the letters inside that token it must
have learned during training, indirectly.

### What is an ID to the network? (outside these two chapters)

The video covers how a network takes tokens in and produces them out later on; this box is the
short version so the rest of this page makes sense. Inside the network each token ID selects one
row of a table of learned vectors (an *embedding*). The table starts out random and is adjusted
during training. The model never sees the digits of 73700, or its letters, only that row of
numbers. Anything it knows about how a token is spelled has to be learned indirectly: from text
that spells words out, from context, and from similar tokens.

### What this repo adds: the leading space

The famous question is almost always asked inside a sentence, and in a sentence the word follows a space.
Tokenizers treat that space as part of the token. We measured it with `cl100k_base` (the encoding the
video uses, and the one tiktoken maps GPT-4 to):

| String | Token IDs | Pieces |
|---|---|---|
| `strawberry` | `[496, 675, 15717]` | `str` `aw` `berry` |
| ` strawberry` (leading space) | `[73700]` | one token |
| `Strawberry` | `[2645, 675, 15717]` | `Str` `aw` `berry` |
| `STRAWBERRY` | `[790, 22275, 33, 73995]` | `ST` `RAW` `B` `ERRY` |
| `How many r's are in strawberry?` | `[4438, 1690, 436, 596, 527, 304, 73700, 30]` | `strawberry` is ONE token |

So with this encoding, in the real question the model receives a single ID for the word. If you only
test the bare word without the space, you test a different input (three tokens) than the one users
actually type. The same happens with `ubiquitous`: three tokens bare, one token (`64564`) after a space.

One plausible reason the viral failure happened is that the model got one opaque ID for the word. That
is a hypothesis consistent with the video, not something this repo demonstrates: we show the input, not
the model's behaviour.

### Other encodings give other numbers

The measurements above are `cl100k_base`. According to tiktoken's model table the newer GPT-4o
family uses `o200k_base` instead (`gpt-4o` and `gpt-4.1` map to it, `gpt-4` to `cl100k_base`), and
the numbers differ:

| Encoding | `ubiquitous` | ` ubiquitous` | ` strawberry` |
|---|---|---|---|
| `cl100k_base` | 3 tokens | `[64564]` | `[73700]` |
| `o200k_base` | 4 tokens (`ub` `iqu` `it` `ous`) | `[123906]` | `[101830]` |

So the "3 tokens" in the video is a property of `cl100k_base`. Step 1 takes `--encoding o200k_base`
to reproduce the second row. For these two words, the leading-space version is a single token in both
encodings, which is why the mechanism, not the exact IDs, is the lesson.

## The code

| File | What it shows |
|---|---|
| [`step1_what_the_model_sees.py`](step1_what_the_model_sees.py) | The letters you see next to the IDs the model gets, with how many bytes and how many `r` or `R` letters each token hides (case-insensitive here). `token_rows()` builds the data, the `print_*` functions only format it. |
| [`step2_use_code.py`](step2_use_code.py) | The workaround, played by the interpreter: `word[::3]` and `word.count("r")` (exact, case-sensitive). |
| [`step3_why_not_characters.py`](step3_why_not_characters.py) | Why we do not simply feed characters: the same text measured as characters, bytes, our BPE, `cl100k_base` and `o200k_base`. |

No LLM is called anywhere in this repo. We show the input a model receives, not a model's answer, because
answers change as models are updated while the mechanism (IDs, not letters) does not.

## Run it

From the repo root, after the setup in the [root README](../README.md#quickstart) (and, for the optional "our BPE" row in step 3, after Part 1 step 2):

```bash
.venv/bin/python part2-spelling/step1_what_the_model_sees.py
.venv/bin/python part2-spelling/step2_use_code.py
.venv/bin/python part2-spelling/step3_why_not_characters.py
```

Useful flags: `step1_what_the_model_sees.py --text "..."` inspects your own string (special-token
text such as `<|endoftext|>` is treated as plain characters), and `--encoding o200k_base` switches
encoding. `step3_why_not_characters.py --corpus PATH --chars N` measures another text.

The first run downloads the `cl100k_base` vocabulary file through tiktoken and caches it, so it needs
internet once. Step 3 adds a row for our own tokenizer if you trained one in Part 1
(`.venv/bin/python part1-text-to-tokens/step2_train_bpe.py`); otherwise it tells you how to create it
and skips that row.

## What you should see

Everything below is pasted from real runs on the machine that built this repo
(Python 3.12, `tiktoken==0.14.0`, 2026-11-28). The full logs are in
[`docs/evidence/03-part2-run.txt`](../docs/evidence/03-part2-run.txt).

### Step 1 (output of a real run, abridged to the interesting rows)

```text
Encoding: cl100k_base  (n_vocab 100,277, the highest token ID + 1)
Spaces are shown as the open-box symbol so you can see them.

'ubiquitous'  (the video's example, no leading space)
  human sees : u b i q u i t o u s   <- 10 character(s)
  model gets : [392, 5118, 50855]   <- 3 token(s)
       id  piece            bytes  r/R inside
      392  'ub'                 2           0
     5118  'iqu'                3           0
    50855  'itous'              5           0

'␣ubiquitous'  (same word after a space: a different token)
  human sees : ␣ u b i q u i t o u s   <- 11 character(s)
  model gets : [64564]   <- 1 token(s)
       id  piece            bytes  r/R inside
    64564  '␣ubiquitous'       11           0

'␣strawberry'  (with a leading space: ONE token)
  human sees : ␣ s t r a w b e r r y   <- 11 character(s)
  model gets : [73700]   <- 1 token(s)
       id  piece            bytes  r/R inside
    73700  '␣strawberry'       11           3

"How␣many␣r's␣are␣in␣strawberry?"  (the real question, as the model receives it)
  human sees : H o w ␣ m a n y ␣ r ' s ␣ a r e ␣ i n ␣ s t r a w b e r r y ?   <- 31 character(s)
  model gets : [4438, 1690, 436, 596, 527, 304, 73700, 30]   <- 8 token(s)
       id  piece            bytes  r/R inside
     4438  'How'                3           0
     1690  '␣many'              5           0
      436  '␣r'                 2           1
      596  "'s"                 2           0
      527  '␣are'               4           1
      304  '␣in'                3           0
    73700  '␣strawberry'       11           3
       30  '?'                  1           0

Same word, different spellings, different token sequences
------------------------------------------------------------
  strawberry   -> 3 token(s): [496, 675, 15717]
  ␣strawberry  -> 1 token(s): [73700]
  Strawberry   -> 3 token(s): [2645, 675, 15717]
  STRAWBERRY   -> 4 token(s): [790, 22275, 33, 73995]

Only ' strawberry' (with the leading space, as it appears in a real
sentence) is a SINGLE token here. The model receives one number, 73700,
and nothing in that number spells out s-t-r-a-w-b-e-r-r-y.
Inside the network an ID just selects one row of a table of learned numbers
(an embedding). What the model knows about the letters behind an ID has to
be learned from its training text; it cannot read them off the digits.
```

The `r/R inside` column counts both cases, so the `STRAWBERRY` row counts capital letters too.
Step 2 and the `use code` answers below are case-sensitive: `'STRAWBERRY'.count('r')` is 0.

A token can also hold only part of a character. For an emoji, step 1 shows the raw bytes instead of
a `�` that would look like a bug (see
[Part 1](../part1-text-to-tokens/README.md#a-token-is-a-chunk-of-bytes-not-always-a-character)):

```text
Encoding: cl100k_base  (n_vocab 100,277, the highest token ID + 1)
Spaces are shown as the open-box symbol so you can see them.

'👋'  (your text)
  human sees : 👋   <- 1 character(s)
  model gets : [9468, 239, 233]   <- 3 token(s)
       id  piece            bytes  r/R inside
     9468  b'\xf0\x9f'          2           0
      239  b'\x91'              1           0
      233  b'\x8b'              1           0
```

The same step with `--encoding o200k_base` (abridged), where the numbers differ:

```text
Encoding: o200k_base  (n_vocab 200,019, the highest token ID + 1)
Spaces are shown as the open-box symbol so you can see them.

'ubiquitous'  (the video's example, no leading space)
  human sees : u b i q u i t o u s   <- 10 character(s)
  model gets : [431, 8966, 278, 784]   <- 4 token(s)
       id  piece            bytes  r/R inside
      431  'ub'                 2           0
     8966  'iqu'                3           0
      278  'it'                 2           0
      784  'ous'                3           0

'␣strawberry'  (with a leading space: ONE token)
  human sees : ␣ s t r a w b e r r y   <- 11 character(s)
  model gets : [101830]   <- 1 token(s)
       id  piece            bytes  r/R inside
   101830  '␣strawberry'       11           3

"How␣many␣r's␣are␣in␣strawberry?"  (the real question, as the model receives it)
  human sees : H o w ␣ m a n y ␣ r ' s ␣ a r e ␣ i n ␣ s t r a w b e r r y ?   <- 31 character(s)
  model gets : [5299, 1991, 428, 885, 553, 306, 101830, 30]   <- 8 token(s)
       id  piece            bytes  r/R inside
     5299  'How'                3           0
     1991  '␣many'              5           0
      428  '␣r'                 2           1
      885  "'s"                 2           0
      553  '␣are'               4           1
      306  '␣in'                3           0
   101830  '␣strawberry'       11           3
       30  '?'                  1           0
```

### Step 2

```text
Task 1: characters of 'ubiquitous' in steps of 3 (the video's task uses 3)
  index :  0  1  2  3  4  5  6  7  8  9
  char  :  u  b  i  q  u  i  t  o  u  s
  pick  :  *        *        *        *
  code  : 'ubiquitous'[::3]
  answer: 'uqts'

Task 2: how many 'r' are in 'strawberry'?
  letters: s t r a w b e r r y
  matches: . . r . . . . r r .
  code   : 'strawberry'.count('r')
  answer : 3

Why this works for code but is hard for a model
------------------------------------------------------------
  * The interpreter holds the string as characters, so indexing and
    counting are exact, mechanical steps.
  * A model holds a few token IDs. Copying the string into a code
    snippet only asks it to reproduce the text it was given, which it
    does well. The indexing or counting then happens outside the model.
  * Answering directly is harder in a different way for each task. Every
    third character needs the letters inside each token AND position
    tracking. Counting r's needs the letters inside each token AND an
    accurate tally.
  * This only helps if the chat actually has a tool that runs the code.
    A model that merely writes the snippet has not run it.
```

Task 1 (every third character) needs two things at once, the letters inside the tokens and tracking
positions. Task 2 (counting) needs the letters inside the tokens and an accurate tally. That matches
the two hypotheses in the video: shaky index arithmetic and tokens hiding letters.

### Step 3

```text
Sequence length for the same 20,000 characters of text
  (pairs = position-to-position comparisons in self-attention = length squared)
  unit             length  chars/unit  length vs cl100k  pairs vs cl100k
  ----------------------------------------------------------------------
  characters       20,000        1.00             3.67x            13.4x
  UTF-8 bytes      20,000        1.00             3.67x            13.4x
  our BPE          10,200        1.96             1.87x             3.5x
  cl100k_base       5,455        3.67             1.00x             1.0x
  o200k_base        5,344        3.74             0.98x             1.0x

What the last column means
------------------------------------------------------------
  A Transformer is the network design behind these models. It is built
  from layers, and in each layer self-attention lets every position in
  the sequence look at every other position. 'pairs' counts those
  position-to-position comparisons: n positions give n * n pairs.
  Per layer the cost grows as O(n^2 * d) for sequence length n and
  layer width d (Table 1 of Vaswani et al., 2017). The column covers
  only that one part and ignores everything else in the model, so treat
  it as a rough picture, not the cost of the whole model.
  Measured here: character-level input is 3.67x longer than
  cl100k tokens, so it needs about 13.4x as many attention pairs.
  This text is ASCII only, so characters and bytes match. For other
  scripts or emoji, bytes grow faster than characters.

  Two cautions about the comparison. Our BPE and cl100k_base differ in
  training text and in how they pre-split text, not only in vocabulary
  size. And a big vocabulary has costs too: one more row in the embedding
  table and one more output score for every token it adds, and a rarer
  token is seen less often during training.

Research on models that skip tokens (abstract pages read, one line each)
------------------------------------------------------------
  ByT5       : a standard Transformer with few changes reads raw bytes and
               holds up better than token models on noisy text.
  MEGABYTE   : splits long byte sequences into patches, with a local model
               inside each patch and a global one across patches.
  BLT        : groups bytes into patches whose size depends on how hard the
               next byte is to predict, aiming to match token models at
               lower inference cost.
  These are active research; which approach wins is still open.
  Attention Is All You Need (Table 1): https://arxiv.org/abs/1706.03762
  ByT5: https://arxiv.org/abs/2105.13626
  MEGABYTE: https://arxiv.org/abs/2305.07185
  Byte Latent Transformer: https://arxiv.org/abs/2412.09871
```

The `our BPE` row depends on the vocabulary size you trained in Part 1 (512 in the run shown above), so
your number may differ. It is not a clean comparison with `cl100k_base`: the two differ in training
data and in pre-splitting, not only in vocabulary size.

Reading the table: `pairs vs cl100k` is the length ratio squared. A Transformer is the network design
behind these models, built from layers; in each layer self-attention lets every position look at every
other position, so for sequence length n there are n times n position-to-position comparisons (the
"pairs"). Per layer the cost grows as O(n^2 * d) for sequence length n and layer width d (Table 1 of
[Attention Is All You Need](https://arxiv.org/abs/1706.03762), which we opened to check this). The pair
count covers that one part only, so read it as a rough picture and not as the price of the whole model.

Longer sequences cost in another way too: with a fixed context window measured in positions, a
character-level model fits less text in the window than a token-level one.

The trade-off has two sides. Fewer tokens per text is cheaper per layer, but a bigger vocabulary has
its own costs: one more row in the embedding table and one more output score for every token it adds,
and a rarer token is seen less often during training. This repo measures only the sequence side.

### Models that try to skip tokens

We read the abstract page of each paper before describing it:

- [ByT5](https://arxiv.org/abs/2105.13626): a standard Transformer with minimal changes reads raw bytes,
  and holds up better than token-based models on noisy text.
- [MEGABYTE](https://arxiv.org/abs/2305.07185): cuts long byte sequences into patches, with a local model
  inside each patch and a global model across patches.
- [Byte Latent Transformer](https://arxiv.org/abs/2412.09871): groups bytes into patches of varying size
  and reports matching token-based models with better inference efficiency.

The video describes mainstream practice, where nobody has a settled way to handle very long byte
sequences. These papers show active progress on byte-level models, and which approach wins is still
open. A paper's abstract is the authors' own claim, not independent evidence.

## Try this

1. Inspect your own string: `.venv/bin/python part2-spelling/step1_what_the_model_sees.py --text " raspberry"`.
   Does the leading space change how many tokens you get? Then add `--encoding o200k_base`.
2. Find another word that is one token with a leading space but several without it.
   Hint: loop over a word list and compare `len(enc.encode(w))` with `len(enc.encode(" " + w))`.
3. Run step 3 with `--chars 2000` and `--chars 100000` (if your corpus is long enough).
   Does the characters-per-token ratio stay about the same? Does the pair ratio?
4. Run step 1 with `--text "👋"`. Why are there three tokens for one character?

Previous: [Part 1, text to tokens](../part1-text-to-tokens/README.md) | Up: [root README](../README.md)
