# Evidence 04: independent review findings

Date: 2026-11-28. This file lists every finding returned by the two reviewer agents
(Review phase of the orchestration) and what the fixer agent did about it. It is
transcribed from the agents' structured reports; nothing was added or removed. The
overall story is in [`../how-this-was-built.md`](../how-this-was-built.md).

The two reviewers worked independently, in parallel, on the code and text after the
integrator finished:

- **Reviewer A, facts and teaching.** Re-ran all six scripts and re-measured every token
  ID with `tiktoken` 0.14.0, opened the cited papers and repos, checked the video
  timestamps, and read the text as a newcomer.
- **Reviewer B, code and newcomer run.** Copied the repo without `.venv` or `output/`,
  built a fresh virtual environment and followed the README literally. Then fuzzed the
  BPE implementation with 1,500 random cases against independent reference
  implementations (0 mismatches) and mutation-tested the suite with 14 mutants (12
  caught; 2 survived: an untested error path, and a change that only affects speed).

Neither reviewer found a critical issue. Totals: **27 findings, 0 critical, 6 high,
12 medium, 9 low.** The reports do not tag each finding with the reviewer who raised it,
so this table does not either.

## How to read the outcome column

- **Fixed**: the fixer re-verified the finding by running it, applied a change, reran the
  six scripts and the suite (75 tests, up from 52), and refreshed the pasted README output
  and the evidence logs.
- **Fixed (partly)**: the fix was applied except for one optional suggestion, which is
  named.
- **Skipped**: not changed by the fixer, with the reason given.

## Findings

### High (6)

| # | Severity | File | Problem | Outcome |
|---|---|---|---|---|
| F1 | high | `part1-text-to-tokens/README.md`, root `README.md`, `step3_gpt4_tokenizer.py` | The explanation of why `cl100k_base` reports 100,277 was arithmetically wrong. The text said the vocabulary size is merged tokens plus special tokens, but 100,256 + 5 = 100,261. The reported number is the highest token ID plus one (the five special tokens sit at 100257-100260 and 100276, with unused IDs between). | Fixed. Step 3 now labels it "highest token ID + 1" and prints a learned/special table; both READMEs corrected; the video's 100,277 is explained as the same number; a test pins 100,256 learned tokens and the special-token IDs. |
| F2 | high | `part1-text-to-tokens/README.md` | A contrast left unexplained: GPT-4 attaches a space to the start of the next word (` world`), but our own tokenizer learns the opposite (`e␣`, `t␣`), and the text celebrated this as "found word boundaries". A newcomer would think BPE itself prefers leading spaces, or that ours is wrong. The leading-space behaviour comes from the regex pre-split that this repo deliberately omits. | Fixed. A note now explains both conventions, with the measured split (82 of the 104 learned tokens that contain a space end with it, 28 start with it); the wording was changed to "learned that words usually end before a space". |
| F3 | high | Part 1 README, `part2-spelling/step1_what_the_model_sees.py`, `step3_gpt4_tokenizer.py` | The README said decoding can produce replacement characters for partial byte sequences but never showed it. Our ASCII-trained BPE never splits a character, and the Part 2 step 1 output for an emoji printed three `�` pieces labelled "1 char", which looked like a bug. | Fixed. New README section "A token is a chunk of bytes, not always a character"; step 3 prints an emoji demo; Part 2 step 1 now shows raw bytes and a bytes column; tests added. |
| F4 | high | `step2_train_bpe.py:97`, `part2-spelling/step3_why_not_characters.py:132` | A missing `--corpus` file ended in a raw Python traceback (and a non-UTF-8 corpus in a `UnicodeDecodeError`). | Fixed. Both scripts exit with code 2 and a one-line message naming the path; one subprocess test per script. |
| F5 | high | `part2-spelling/step1_what_the_model_sees.py:60` | `--text "<|endoftext|>"` crashed with a `ValueError` because `encode` was called without `disallowed_special=()`. Part 1 step 3 already handled it. | Fixed. `token_rows` passes `disallowed_special=()` with a comment saying why; test added. |
| F6 | high | `tests/test_part1.py:86-92`, `:62-67` | Two tests would pass for wrong code. The vocab-below-256 test only checked for a non-zero exit, and the step 1 test asserted the bare substrings "18" and "22". | Fixed. The first now asserts exit code 2 and "at least 256" in stderr; the second asserts the exact table lines and "18 characters became 22 bytes (4 extra)". |

### Medium (12)

| # | Severity | File | Problem | Outcome |
|---|---|---|---|---|
| F7 | medium | Part 2 README, `step1_what_the_model_sees.py` | All Part 2 measurements were `cl100k_base`, but the newer GPT-4o family uses `o200k_base`, where "ubiquitous" is 4 tokens, not 3. The strawberry explanation was presented as established fact although the repo only shows the input, not model behaviour. | Fixed. Step 1 gained `--encoding {cl100k_base,o200k_base}`; the README has a side-by-side table (` strawberry` is a single token, 101830, in `o200k_base` too), says the video's "3 tokens" is specific to `cl100k_base`, and words the strawberry cause as a plausible hypothesis. |
| F8 | medium | Part 2 README, step 1 summary | "What the model sees" was incomplete: nothing said what an ID is to the network, and "memorised" overstated the video, which says the model must discover what is inside each token. | Fixed. A box in the Part 2 README and a closing paragraph in the step 1 output say an ID selects a row of a learned table and carries no meaning as a number; "memorised" became "learned". The text says only that the video covers this later, because the next chapter's name could not be confirmed. |
| F9 | medium | Part 2 README, `step3_why_not_characters.py` | The vocabulary-size trade-off was shown from one side only, the attention-cost column was explained after it was used, and "our BPE vs `cl100k_base`" was confounded by training data and the regex pre-split. | Fixed (partly). Terms defined before the table, the table is labelled as covering one cost term only, vocabulary-side costs and the confound are stated. Not added: the reviewer's claim that other parts of the model scale linearly with sequence length, because no source for it was opened. |
| F10 | medium | Part 2 README, `step2_use_code.py` | Faithfulness gaps against the transcript: the video's two hypotheses (index arithmetic, then tokens), its remark that the strawberry question now works and may have been patched, and the need for a code-running tool were all missing. The step 2 explanation also fitted counting better than every-third-character. | Fixed. "What the video says" now has timestamps and all three points; the step 2 explanation is written per task. |
| F11 | medium | Part 1 README, `step3_gpt4_tokenizer.py` | Omissions from the chapter: the all-caps demo, the closing "sequence of length 62" line, the "we will loop back later" bridge to Part 2, and per-point timestamps. | Fixed. `HELLO WORLD` (3 tokens) added to the demos; the 62-token line is mentioned and stated as not reproduced (its text is not in the captions); the bridge sentence and timestamps added, checked against the caption timestamps. |
| F12 | medium | root `README.md`, `docs/` | Links pointed to `docs/how-this-was-built.md` and `docs/costs.md`, which did not exist; `docs/evidence/` had no review log; "Build-time decisions" was a placeholder. | Skipped by the fixer: these files belong to the Document phase. This file, `how-this-was-built.md` and the Build-time decisions rows are that phase's output. `costs.md` is written by the orchestrator after the run and is still pending at the time of writing. |
| F13 | medium | `data/README.md` | The licence note said the char-rnn repo carries no recognised licence but omitted that its README declares the repository MIT. | Fixed. Rewritten to say the README declares MIT, there is no LICENSE file and GitHub detects none, and the Shakespeare text itself is public domain. SHA-256 kept. |
| F14 | medium | Part 1 README ("Try this" 4, encode bullet) | The encode-order exercise was not actionable ("change the order and watch it fail"), and nowhere did the text say that encoding only replays learned merges and never counts pairs. | Fixed. The exercise names the exact edit (`reversed(self.merges.items())`) and the test to run; the fixer ran it and confirmed it fails as described, then restored the file. One sentence added on train versus encode. |
| F15 | medium | `step1_bytes.py:40`, `step2_train_bpe.py:73`, `part2-spelling/step3_why_not_characters.py:78` | Empty input crashed three scripts with `ZeroDivisionError`. | Fixed. Each fails early with a clear message; tests added. |
| F16 | medium | `bpe.py` `load`, `step3_gpt4_tokenizer.py:69-74` | `load` had no friendly errors for a corrupt or wrong-shaped file; Part 1 step 3 crashed on a corrupt `tokenizer.json` while Part 2 step 3 skipped the row, so the two scripts disagreed. | Fixed. `load` raises `ValueError` with the path for corrupt JSON, wrong shape, missing `merges` and repeated pairs; step 3 falls back to training in memory and prints why; tests added. |
| F17 | medium | `tests/test_bpe.py` | The check in `load` that merge symbols already exist had no test (a surviving mutant), and `train_plain`'s vocab-size error was untested. | Fixed. Tests added for unknown symbol, repeated pair, corrupt JSON, wrong shapes, missing file, and `train_plain` with a small vocab. |
| F18 | medium | `bpe.py:200`, `step2_train_bpe.py:45` | The reported count for a pair (x, x) is the number of overlapping occurrences, not replacements, so the "times" column overstates merges inside runs. Consistent with standard BPE, but undocumented. | Fixed. Documented in the `train` docstring, the README and the step 2 output line; pinned with a test on `"aaa bbb"` (count 2, length 7 to 6). |

### Low (9)

| # | Severity | File | Problem | Outcome |
|---|---|---|---|---|
| F19 | low | Part 1 README (step 2, speed bullet) | The "21.8 s" plain-trainer timing was not traceable to a log, and "each merge buys less than the one before" was stated as a law. | Fixed. New log [`02b-plain-vs-fast.txt`](02b-plain-vs-fast.txt) (21.33 s plain, 0.88 s fast, identical merges); README says "about 20 seconds" and "in this run". |
| F20 | low | Part 1 and Part 2 READMEs | A few short phrases sat close to the transcript's wording. | Fixed. Rephrased (for example "brand-new symbol", "letters are invisible to the model"). |
| F21 | low | READMEs | Jargon without a gloss (UTF-8, code point, regex, Transformer), Tiktokenizer mentioned but not introduced, an ambiguous "r inside" column, and an unsourced "used by many open models" for SentencePiece. | Fixed. Terms glossed; Tiktokenizer not linked, because its URL was not opened; column renamed "r/R inside"; the unsourced phrase dropped. |
| F22 | low | Part 2 README (byte-level models) | The closing sentence implied byte-level modelling is "not a settled replacement"; the Byte Latent Transformer abstract claims parity with token-based models at scale. | Fixed. Reworded as mainstream practice versus active research, noting that abstract claims are not independent evidence. |
| F23 | low | `step2_train_bpe.py`, `step3_gpt4_tokenizer.py` | Duplicate `readable()`, an unused return value, and three different `load_encoding` implementations. | Fixed (partly). `readable()` moved into `bpe.py`; the unused return removed. Skipped: documenting why each `load_encoding` differs (marked optional), because they fail differently on purpose: script exit versus test skip. |
| F24 | low | `step1_what_the_model_sees.py:67`, `step2_use_code.py:36` | Part 2 step 1 counts letters case-insensitively and step 2 case-sensitively, without saying so. | Fixed. The difference is documented and the column header renamed. |
| F25 | low | `part2-spelling/step3_why_not_characters.py:105-106` | A hard-coded sentence said characters and bytes match, false for a non-ASCII `--corpus`. | Fixed. The sentence is computed from the measured lengths. |
| F26 | low | Part 1 README ("Try this" 1) | The experiment overwrote the default `output/tokenizer.json` that later steps read, and the README said `train_plain` is "about 30 lines" when it is 44. | Fixed. The experiment uses `--out`; text says "about 40 lines". |
| F27 | low | `.github/workflows/tests.yml:5-7` | Duplicate CI jobs from `on: push` without a branch filter, no timeout, and no retry on the tiktoken download. | Fixed (partly). Push limited to `main`, `timeout-minutes: 10`, retrying warm-up step. Skipped: caching `TIKTOKEN_CACHE_DIR` with `actions/cache` (marked optional; the retry covers the transient failure). |

## Tally

| | Findings | Fully fixed | Fixed with one optional piece left out | Skipped |
|---|---|---|---|---|
| High | 6 | 6 | 0 | 0 |
| Medium | 12 | 10 | 1 (F9) | 1 (F12, owned by the Document phase) |
| Low | 9 | 7 | 2 (F23, F27) | 0 |
| **Total** | **27** | **23** | **3** | **1** |

The reviewers also recorded what held up under checking: every pasted script output
matched a real run, every token ID and vocabulary size matched `tiktoken`, the BPE
implementation had 0 mismatches in 1,500 fuzz cases, the timestamps matched the video's
chapter list, and the one-line summaries of the cited papers matched their abstracts.

## What the reviews did not cover

- The GitHub Actions workflow had not run on GitHub at review time (nothing was pushed);
  its command sequence was reproduced locally in a clean copy
  ([`06-ci-smoke-simulation.txt`](06-ci-smoke-simulation.txt)).
- The Part 1 builder did not read the video captions; it worked from the design spec's
  paraphrase. The reviewers compared the text with the captions afterwards, which is where
  F11 and part of F10 came from.
