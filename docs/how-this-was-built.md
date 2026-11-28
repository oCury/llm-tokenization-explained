# How this repo was built

This page records how the repo was made, the decisions behind it, and the evidence that it
works. Everything here can be checked: the raw logs are in [`evidence/`](evidence/), every
decision is in [`decisions.md`](decisions.md), and the contract every agent worked from is
[`design-spec.md`](design-spec.md).

## Who did what

- **The owner (André Cury)** gave one instruction and delegated every decision. In English
  translation: *"Let's create a GitHub repo for the tokenization part of this video. It has
  two parts, so watch out for that. Put an orchestrator agent in charge of everything and
  every decision, and document everything so I can put it in my portfolio and use it
  later."* The video is Andrej Karpathy's
  [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI). The owner
  publishes the result (`git push` is his step, decision D11).
- **The orchestrator** is a [Claude Code](https://claude.com/claude-code) session. It made
  the decisions in [`decisions.md`](decisions.md) (D1 to D13), wrote the design spec,
  launched the agent team from one script and, after the team finished, ran a final
  verification by hand outside the team.
- **Seven agents**, all on Claude Sonnet, none allowed to start other agents, did the rest.
  **AI agents wrote all of the code and all of the text in this repo, and they reviewed each
  other's work.** The owner's input was the instruction above, and the final check is done by
  the orchestrator, which is also an AI. Read the evidence accordingly: it is reproducible
  by anyone, but it is not a human review.

## At a glance

| | |
|---|---|
| Date | 2026-11-28 |
| Orchestration started | 13:33 local time |
| Orchestrated build, wall time | 1,489 s (about 25 minutes) |
| Agents | 7 (2 builders, 1 integrator, 2 reviewers, 1 fixer, 1 documenter) |
| Tool calls made by the agents | 212 |
| Tokens used by the agents | about 1.36 million (input, output and cache writes) plus 24.5 million cache reads, measured from the transcripts |
| Estimated cost | ≈ $47 at API list prices: $14.91 for the 7 agents, about $32 for the orchestrating session. Breakdown and comparison with the sibling repo in [costs.md](costs.md) |
| Unit tests | 75, 1.2 s for the whole suite ([log](evidence/01-tests.txt)); 52 before the review fixes |
| Independent review | 27 findings: 0 critical, 6 high, 12 medium, 9 low ([full list](evidence/04-review-findings.md)) |
| Outcome of the review | 23 fixed, 3 fixed except for one optional suggestion each, 1 skipped with a written reason |
| Whole script chain | about 2.4 s on a laptop, after a one-time download of the tokenizer files |
| Dependencies | one: `tiktoken==0.14.0`. Our own BPE is pure standard library |

## How the two video parts were found

The owner warned that the video covers tokenization in two places. The orchestrator did not
guess where. It used the video's own chapter list and then read the auto-captions of both
ranges to confirm the content (decision D1):

| Part | Chapter | Time |
|---|---|---|
| 1 | "tokenization" | 07:47 to 14:27 ([link](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=467s)) |
| 2 | "tokenization revisited: models struggle with spelling" | 02:01:11 to 02:04:53 ([link](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=7271s)) |

Part 1 is how text becomes a sequence of token IDs: bytes, byte pair encoding, the
`cl100k_base` vocabulary. Part 2 is the consequence seen later in the video: the model
receives IDs, not letters, so spelling tasks go wrong. A third nearby chapter, "models need
tokens to think" (01:46:56), is about compute per token and was left out on purpose (D1).

The captions were used only to paraphrase; they are not in the repo. Before any agent
started, the orchestrator also ran `tiktoken` to measure every token ID and vocabulary size
the video mentions (decision D8). The video's numbers reproduced, and the run turned up one
thing the video does not say: inside the real question "How many r's are in strawberry?",
the word ` strawberry` (with its leading space) is a single token. That became the centre of
Part 2. Part 1's builder did not read the captions itself and worked from the spec's
paraphrase of them; the reviewers compared the text with the captions afterwards.

## The team and the flow

```mermaid
flowchart LR
  owner["Owner<br/>one instruction"] --> orch["Orchestrator (Claude Code)<br/>decisions D1-D13, design spec"]
  orch --> p1["Builder: Part 1<br/>bytes, BPE, GPT-4 tokenizer"]
  orch --> p2["Builder: Part 2<br/>spelling"]
  p1 --> int["Integrator<br/>root README, CI, end-to-end run, evidence"]
  p2 --> int
  int --> ra["Reviewer A<br/>facts + teaching"]
  int --> rb["Reviewer B<br/>code + newcomer run"]
  ra --> fx["Fixer<br/>verify each finding, apply, rerun"]
  rb --> fx
  fx --> doc["Documenter<br/>this page, review log, build decisions"]
  doc --> check["Orchestrator<br/>final verification by hand"]
  check --> push["Owner<br/>git push"]
```

The script that launched the team is
[`evidence/05-orchestration-workflow.js`](evidence/05-orchestration-workflow.js). Its design
goals, and what each choice cost or saved:

- **Contract first.** The [design spec](design-spec.md) fixed the file layout, the exact
  `BPETokenizer` API, the tokenizer JSON format, the CLI flags, the test list and the time
  limits before any agent ran. The two builders worked in parallel against it and never saw
  each other's code.
- **Fixed scale, no sub-agents.** Seven agents, a number set in the script, and every prompt
  forbids starting more. The sibling repo's lesson was that two reviewers on a larger model
  made up 73% of the agents' cost (D9), so every role here runs on Sonnet and the fixer
  re-verifies each finding before applying it.
- **Two independent reviews**, by agents that did not write the work (see below).
- **Facts discipline.** Token IDs and vocabulary sizes come from running `tiktoken`. Any
  other claim about a real system must link a primary source an agent actually opened, or it
  is left out. Pasted "What you should see" output must come from a run.

## What each agent produced

| Agent | Produced | Checked by running |
|---|---|---|
| Builder, Part 1 | `bpe.py` (byte-level BPE, stdlib only), three step scripts, Part 1 README, 34 tests, `data/README.md` | The three scripts; training vocab 512 on the 1,115,394-byte corpus in about 0.9 s; 25 BPE tests plus 9 script tests; two mutations of `bpe.py` (both made tests fail); the plain trainer versus the fast one (identical merges, 21.8 s versus 0.88 s); the corpus SHA-256 against the source |
| Builder, Part 2 | Three step scripts, Part 2 README, 18 tests | The three scripts; every ID in the spec re-measured (none differed); the Vaswani et al. complexity table and three paper abstracts opened |
| Integrator | Root README, CI workflow, evidence logs 01, 02, 03, 06 | All six scripts and the suite (52 tests); the CI command sequence in a clean copy (7 commands, all exit 0); every pasted output line against the logs; relative links; the action versions on their release pages and `action.yml` files |
| Reviewer A, facts and teaching | Findings on explanations, sources, faithfulness to the captions | Re-ran all scripts, re-measured IDs, opened the cited papers and repos, checked timestamps |
| Reviewer B, code and newcomer run | Findings on errors, edge inputs, tests, CI | Fresh virtual environment from the README; 1,500 fuzz cases against independent references (0 mismatches); 14 mutants against the test suite (12 caught) |
| Fixer | Changes for 26 of the 27 findings, regenerated evidence | Reproduced each finding before changing anything; reran every script and the suite (75 tests) |
| Documenter | This page, [`evidence/04-review-findings.md`](evidence/04-review-findings.md), the build-time decisions | Link check of everything written here |

## What the review found

Full list, with the outcome of each: [`evidence/04-review-findings.md`](evidence/04-review-findings.md).

| Severity | Count |
|---|---|
| Critical | 0 |
| High | 6 |
| Medium | 12 |
| Low | 9 |

The most instructive findings, one line each:

1. **A wrong explanation that looked right (high).** The text said 100,277 is "merged tokens
   plus special tokens", but 100,256 + 5 is 100,261. The number is the highest token ID plus
   one, with unused IDs in between. The video says the same loose thing.
2. **A contrast the newcomer would misread (high).** GPT-4 puts the space at the start of a
   word (` world`); our own tokenizer learned the opposite (`e␣`). The cause is the regex
   pre-split this repo skips, and the README had celebrated the result without saying so.
3. **A claim never shown (high).** The README said partial byte sequences decode to `�`, but
   the toy tokenizer, trained on ASCII, can never split a character. In the real
   tokenizer an emoji is three tokens holding parts of its four bytes, and the script printed
   three `�` marked "1 char", which looked like a bug.
4. **Tests that could not fail (high).** One test asserted only a non-zero exit code,
   another looked for the digits "18" and "22" anywhere in the output.
5. **Conclusions tied to one encoding (medium).** All measurements used `cl100k_base`, but
   GPT-4o uses `o200k_base`, where "ubiquitous" is 4 tokens, not 3. The strawberry
   explanation was stated as fact although the repo shows the model's input, not its
   behaviour.

**Fixed versus skipped.** The fixer re-checked every finding by running it, then applied the
change, reran everything, and regenerated the pasted outputs. Of 27 findings, 23 were fixed
in full and 3 were fixed except for one optional suggestion each (no `actions/cache` in CI;
no write-up of why three `load_encoding` helpers differ; and a reviewer's claim about other
model components scaling linearly with sequence length, left out because no source was
opened). One finding, the missing docs files and placeholder, was skipped by the fixer
because it belongs to the documentation step, which is this one. Two fixes change behaviour
and are worth knowing about: `BPETokenizer.load` now rejects a file that lists a pair twice,
and Part 2 step 1 gained a bytes column and an `--encoding` flag.

## What the orchestrator checked by hand

After the workflow finished, the orchestrator checked the result itself, outside the agent
team. Everything below was run, not assumed.

| Check | How | Result |
|---|---|---|
| Scripts and tests in the repo | ran the six scripts in order, then `.venv/bin/python -m unittest discover -s tests` | 6 of 6 exit 0; 75 tests OK in 1.3 s |
| Fresh-clone quickstart | copied the repo without `.venv`, `output/` or `.git`, made a new Python 3.12 venv, `pip install -r requirements.txt`, ran the README quickstart literally | 6 of 6 exit 0; 75 tests OK |
| Pasted output matches real output | parsed every code block in the part READMEs and looked up each output line in the fresh run (timing lines skipped, they drift) | Part 1: 106 of 106 lines found. Part 2: 123 of 145 found in the default runs; the other 22 come from the `--text "👋"` and `--encoding o200k_base` examples, which were then run and matched |
| Wording not copied from the video | every 8-word run of the README text compared with the auto-captions of both chapters | one phrase in the Part 2 summary matched and was reworded |
| No personal data | searched the repo for home paths, user names and e-mail addresses | none in the repo files; one home path in the workflow script evidence shortened to `~` |
| Links | resolved every relative Markdown link | all resolve once this page's siblings (`costs.md`) exist |
| CI action versions | read `action.yml` of `actions/checkout@v7` and `actions/setup-python@v7` via the GitHub API | both declare `using: node24` |
| Decision log consistency | compared D9 with the files on disk | fixed the path of the workflow script in D9 |

The orchestrator is also an AI agent (Claude Code, on Claude Opus), so this is an
independent machine check, not a human review.

## Known limitations

- CI: the first run on GitHub passed in 19 s ([run 46168569924](https://github.com/oCury/llm-tokenization-explained/actions/runs/46168569924)), on Ubuntu with a fresh
  `tiktoken` download. Before that, its commands had been reproduced in a clean local copy
  ([log](evidence/06-ci-smoke-simulation.txt)).
- Timings come from one Apple Silicon laptop (Python 3.12.16, `tiktoken` 0.14.0) and drift by
  a few hundredths of a second between runs. Counts, IDs and merges are deterministic.
- `part1-text-to-tokens/output/tokenizer.json` is git-ignored. On a fresh clone, run Part 1
  step 2 first, or the "our BPE" rows are missing (Part 2 step 3) or computed from an
  in-memory tokenizer (Part 1 step 3).
- The Part 2 README shows an abridged step 1 output, labelled as such; the full output is
  in [`evidence/03-part2-run.txt`](evidence/03-part2-run.txt).
- The explanation that attention cost grows with the square of sequence length is a rough
  picture: it covers the self-attention term of a standard Transformer (Table 1 of
  *Attention Is All You Need*), not the whole model.
- The first run of any script that uses `tiktoken` downloads the encoding files; after that
  they are cached.
- The review was done by AI agents. It found real problems, but it is not a substitute for
  a human reading the text.

## Lessons

- **Measure before writing.** Running `tiktoken` first caught a fact the video does not
  state (the single ` strawberry` token) and made every number in the READMEs checkable.
- **An explanation can be arithmetically wrong and still read well.** The vocabulary-size
  sentence passed the builders and the integrator; a reviewer who did the addition found it.
- **Ask whether a test can fail.** Mutation testing showed which checks were decoration.
- **Say why when our toy differs from the real thing.** Two high findings were about the toy
  tokenizer behaving differently from GPT-4's without the text saying so.
- **Fix only what you have reproduced.** The fixer re-ran each finding first, which is how it
  declined one reviewer suggestion it could not source.

## How to reproduce

From the repo root, with Python 3.12:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python part1-text-to-tokens/step1_bytes.py
.venv/bin/python part1-text-to-tokens/step2_train_bpe.py
.venv/bin/python part1-text-to-tokens/step3_gpt4_tokenizer.py
.venv/bin/python part2-spelling/step1_what_the_model_sees.py
.venv/bin/python part2-spelling/step2_use_code.py
.venv/bin/python part2-spelling/step3_why_not_characters.py
.venv/bin/python -m unittest discover -s tests -v
```

Compare the output with the logs: [`01-tests.txt`](evidence/01-tests.txt),
[`02-part1-run.txt`](evidence/02-part1-run.txt),
[`02b-plain-vs-fast.txt`](evidence/02b-plain-vs-fast.txt),
[`03-part2-run.txt`](evidence/03-part2-run.txt),
[`06-ci-smoke-simulation.txt`](evidence/06-ci-smoke-simulation.txt).

## Where to look next

- [`decisions.md`](decisions.md): orchestrator decisions D1 to D13, and the build-time
  decisions B1 to B26 reported by the agents.
- [`design-spec.md`](design-spec.md): the contract the agents built against.
- [`costs.md`](costs.md): tokens and dollars (written by the orchestrator after the run).
- [`evidence/`](evidence/): test and run logs, the review findings and the workflow script.
