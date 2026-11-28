# What this repo cost to build

Building with a team of AI agents is not free, and the cost is part of the engineering, so it
is recorded here like any other measurement. Raw numbers: [`evidence/07-cost-data.json`](evidence/07-cost-data.json).

## Method

- **Tokens are measured, not estimated.** Every assistant message in the session transcripts
  (the 7 agents and the orchestrating session) was read, duplicates from streaming were
  removed by message id, and the four usage counters were summed: input, output, cache
  write, cache read.
- **Dollars are an estimate at API list prices** per million tokens: Claude Sonnet $3 in /
  $15 out, Claude Opus $15 in / $75 out; a cache write costs 1.25 × the input price and a
  cache read 0.1 ×. The build actually ran on a subscription, so no invoice matches these
  numbers; they say what the same work would cost through the API.
- The tool-call count from the transcripts (212) matches the count the workflow tool
  reported on its own, which is a check that nothing was missed or double-counted.
- **Why deduplication matters.** One API response is stored as several transcript records
  (one for the thinking, one per tool call), and every record repeats the same usage
  numbers. In the orchestrating session, 65 responses became 142 records. A local cost
  tracker that summed records reported about $66 for the session, roughly double the real
  figure. Counting each message id once gives the numbers below.

## Result

| Part | Model | API calls | Output tokens | Cache reads | Est. cost |
|---|---|---:|---:|---:|---:|
| Part 1 builder | Sonnet | 19 | 43,000 | 2.33 M | $1.92 |
| Part 2 builder | Sonnet | 18 | 20,453 | 2.04 M | $1.34 |
| Integrator | Sonnet | 33 | 27,913 | 4.55 M | $2.33 |
| Reviewer: facts + teaching | Sonnet | 22 | 27,106 | 2.98 M | $1.95 |
| Reviewer: code + newcomer run | Sonnet | 19 | 25,723 | 2.71 M | $1.80 |
| Fixer | Sonnet | 48 | 55,262 | 8.78 M | $4.31 |
| Documenter | Sonnet | 9 | 20,298 | 1.15 M | $1.26 |
| **7 agents** | | **168** | **219,755** | **24.55 M** | **$14.91** |
| Orchestrating session (spec, launch, verification, docs, CI check) | Opus | 65 | 81,644 | 13.97 M | $31.76 |
| **Total** | | | | | **≈ $47** |

The orchestrating-session figure was measured after the first CI run on GitHub. Only the
final documentation commit came after it.

Wall time of the agent team: 1,489 s (about 25 minutes), 212 tool calls, no agent failed.

## What the controls bought

| Control | Effect, measured |
|---|---|
| Every agent on Sonnet instead of Opus | The same token counts priced at Opus rates would be **$74.60** for the agents instead of $14.91, so about $60 saved. |
| Prompt caching | Without caching, the same tokens would cost about **$300** in total instead of $47. Cache reads are 94% of all tokens processed by the agents. |
| A fixed team size in the script, and no agent allowed to start agents | 7 agents planned, 7 ran. No runaway fan-out. |
| Facts measured before the build (`design-spec.md` §2) | The builders started from verified token IDs instead of looking them up, and one wrong sentence in the spec (the 100,277 arithmetic) was caught by a reviewer, not shipped. |

## Compared with the sibling repo

The sibling repo [`llm-pretraining-explained`](https://github.com/oCury/llm-pretraining-explained/blob/main/docs/costs.md)
was built the same day with the same kind of team and cost about $137: $55.34 for its 7
agents, of which two Opus reviewers were $40.60 (73%), plus about $82 for the orchestrating
session. Its cost page listed three lessons, and this build applied them:

1. **Reviewers on Sonnet.** Done. Both reviewers together cost $3.75. They still found 6
   high-severity problems, including a wrong explanation of the vocabulary size and two
   tests that would pass even if the code were wrong.
2. **A cap on scale in the script.** Done (fixed list of agents, no sub-agents).
3. **A short orchestrating session.** Partly done. The session was about $32 instead of
   about $82, but it is still the largest single line (68% of the total), because every turn
   of the orchestrating session re-reads a large cached context.

The work is also smaller than the sibling's (no neural network to train), so not all of
the difference comes from the controls. The like-for-like number is the Opus-vs-Sonnet
line above.

## What would cut the cost further

- **The fixer was the most expensive agent** ($4.31, 48 calls) because it re-verified every
  one of 27 findings and reran the whole chain. Deduplicating findings and dropping the
  optional "low" ones before the fix step would trim it.
- **Fewer orchestrator turns during verification.** Several checks were run one at a time;
  batching them into one script would cut the turns, and each turn re-reads the cached
  context.
- The forecast before the build was **$35–50**; the measured result, about $47, landed
  inside it, but near the top: the verification and documentation turns after the agents
  finished cost about $17 of it.
