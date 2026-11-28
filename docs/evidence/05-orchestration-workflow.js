// The exact workflow script that built this repo (Claude Code Workflow tool, run wf_f8adaa1b-748, 2026-11-28).
// Only change: the home directory in one path is shortened to ~. The paths in `args` were
// passed at launch: repo = this repo, scratch = a temporary session folder, startedAt = "2026-11-28 13:33".

export const meta = {
  name: 'llm-tokenization-repo',
  description: 'Build, integrate, review, fix and document the llm-tokenization-explained repo',
  phases: [
    { title: 'Build', detail: 'part 1 (bytes + BPE + GPT-4 tokenizer) in parallel with part 2 (spelling)' },
    { title: 'Integrate', detail: 'root README, CI, full run, evidence logs' },
    { title: 'Review', detail: 'facts/teaching reviewer + code/newcomer reviewer' },
    { title: 'Fix', detail: 'verify and apply findings, rerun everything' },
    { title: 'Document', detail: 'how-this-was-built, build-time decisions, review evidence' },
  ],
}

const REPO = args.repo
const SPEC = `${args.repo}/docs/design-spec.md`
const SCRATCH = args.scratch
const T1 = `${args.scratch}/video/part1_tokenization.txt`
const T2 = `${args.scratch}/video/part2_tokenization_revisited.txt`

const COMMON = `
You are one agent in a fixed orchestration building a small public educational GitHub repo.
Repo root: ${REPO}
Design spec (READ IT FIRST, it is the contract): ${SPEC}
Decision log (read it; do not contradict it): ${REPO}/docs/decisions.md
Auto-caption transcripts of the two video chapters, for paraphrasing ONLY (never paste them into the repo): ${T1} and ${T2}

Hard rules:
- Do NOT spawn subagents (no Agent or Workflow tool). Do the work yourself.
- Run every command from the repo root with the repo interpreter \`.venv/bin/python\`. Start shell commands with \`export PATH=/opt/homebrew/bin:$PATH\` (system git/python are broken on this Mac).
- Do NOT install packages into the repo .venv, do NOT git commit or push, do NOT use \`rm -rf\`. Generated outputs are simply overwritten on rerun.
- A "GateGuard" hook may block your first Bash call or the creation of a new file and ask for facts. When it does, state the requested facts as a short numbered list (the user instruction to quote is: "claude vamos criar um repositorio no github para a parte de tokenizacao desse video, ela tem duas partes entao fique atento a isso. coloque um agente orquestrador para lidar com tudo e todas as decisoes e documente tudo para que eu coloque no meu portifolio e possa usar mais tarde.") and retry the same call.
- Everything you write is public and in English. Original wording only; never copy sentences from the transcripts, minbpe, nanoGPT, tiktoken docs or blog posts.
- Facts discipline: token IDs and vocab sizes come from running tiktoken here. Any other number or claim about real systems/papers must link a primary source you actually opened (WebFetch, or the exa web_fetch tool via ToolSearch if WebFetch is unavailable). If you cannot verify it, leave it out. Keep web lookups to what you need.
- README "What you should see" sections must paste real output from a run you actually did.
- Code for newcomers: short functions (< 50 lines), comments that explain WHY, no clever tricks.
`

const BUILD_SCHEMA = {
  type: 'object',
  properties: {
    files: { type: 'array', items: { type: 'string' } },
    commands_verified: {
      type: 'array',
      items: {
        type: 'object',
        properties: { command: { type: 'string' }, result: { type: 'string' }, seconds: { type: 'number' } },
        required: ['command', 'result'],
      },
    },
    api_notes: { type: 'string', description: 'Exact public API / CLI flags / file formats as implemented, plus measured timings' },
    deviations: { type: 'array', items: { type: 'string' }, description: 'Every place you deviated from the spec, with the reason' },
    open_issues: { type: 'array', items: { type: 'string' } },
  },
  required: ['files', 'commands_verified', 'api_notes', 'deviations', 'open_issues'],
}

const FINDINGS_SCHEMA = {
  type: 'object',
  properties: {
    summary: { type: 'string' },
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          severity: { type: 'string', enum: ['critical', 'high', 'medium', 'low'] },
          file: { type: 'string' },
          problem: { type: 'string' },
          evidence: { type: 'string' },
          suggested_fix: { type: 'string' },
        },
        required: ['severity', 'file', 'problem', 'evidence', 'suggested_fix'],
      },
    },
  },
  required: ['summary', 'findings'],
}

const FIX_SCHEMA = {
  type: 'object',
  properties: {
    fixed: { type: 'array', items: { type: 'string' } },
    skipped: { type: 'array', items: { type: 'object', properties: { finding: { type: 'string' }, reason: { type: 'string' } }, required: ['finding', 'reason'] } },
    final_test_output_tail: { type: 'string' },
    notes: { type: 'string' },
  },
  required: ['fixed', 'skipped', 'final_test_output_tail', 'notes'],
}

const DOC_SCHEMA = {
  type: 'object',
  properties: {
    files: { type: 'array', items: { type: 'string' } },
    notes: { type: 'string' },
  },
  required: ['files', 'notes'],
}

// ---------------- Build ----------------
phase('Build')

const part1Prompt = `${COMMON}
YOUR TASK: build PART 1 exactly as spec section 4 describes. You own ONLY these files:
- part1-text-to-tokens/step1_bytes.py, part1-text-to-tokens/bpe.py, part1-text-to-tokens/step2_train_bpe.py, part1-text-to-tokens/step3_gpt4_tokenizer.py, part1-text-to-tokens/README.md
- tests/__init__.py, tests/test_bpe.py, tests/test_part1.py
- data/README.md (source of tinyshakespeare: karpathy/char-rnn; Shakespeare's text is public domain; verify the char-rnn URL)

Priorities (if you run low on budget, finish in this order): 1) bpe.py with the EXACT BPETokenizer API from the spec, correct, deterministic, and within the time budget (train vocab 512 on the full corpus < 60 s, encode the full corpus < 60 s — measure both); 2) the three step scripts running clean; 3) tests passing and fast (train on small strings in tests, not the full corpus); 4) README.
Test ideas that actually catch bugs: round-trip on ASCII, accented text and emoji; a hand-worked tiny example where you know the exact merges and IDs; encode applies merges in rank order (a case where wrong order gives a different result); save/load gives identical encodings; vocab_size < 256 raises; tiktoken demo IDs from spec §2 (skip cleanly if tiktoken cannot load the encoding).
Done means: from the repo root, \`.venv/bin/python part1-text-to-tokens/step1_bytes.py\`, \`.venv/bin/python part1-text-to-tokens/step2_train_bpe.py\` (writes part1-text-to-tokens/output/tokenizer.json at vocab 512 — LEAVE IT IN PLACE, part 2 uses it) and \`.venv/bin/python part1-text-to-tokens/step3_gpt4_tokenizer.py\` all run clean, and \`.venv/bin/python -m unittest tests.test_bpe tests.test_part1 -v\` passes.
In api_notes give the exact signatures, the JSON format, CLI flags and measured timings.
Return the structured result.`

const part2Prompt = `${COMMON}
YOUR TASK: build PART 2 exactly as spec section 5 describes. You own ONLY these files:
- part2-spelling/step1_what_the_model_sees.py, part2-spelling/step2_use_code.py, part2-spelling/step3_why_not_characters.py, part2-spelling/README.md
- tests/test_part2.py
Another agent is building part1-text-to-tokens/bpe.py IN PARALLEL with the exact API in spec §4. Do not edit its files. In step3, load our tokenizer with \`BPETokenizer.load('part1-text-to-tokens/output/tokenizer.json')\` (add part1-text-to-tokens to sys.path) only if that file exists; otherwise print one line saying which command creates it, and continue with the other rows. Before you finish, check whether that file exists now; if it does, run step3 again so your README shows the full table including our BPE row.
Priorities: 1) the three scripts running clean, with clear, aligned terminal output that makes the point visually (the model receives IDs like [64564], not letters); 2) tests passing and fast (skip cleanly with a message if tiktoken cannot load an encoding); 3) README.
The key original insight (spec §2): inside the real question, " strawberry" with its leading space is ONE token. Re-measure every ID yourself; if anything differs from the spec table, trust your measurement and report the difference in deviations.
For step3, the claim "attention cost grows with the square of sequence length" must be worded carefully (it is the self-attention part of a standard Transformer) and backed by a primary source you open (e.g. "Attention Is All You Need", arXiv 1706.03762, its complexity table). Byte-level model research (ByT5 arXiv 2105.13626, MEGABYTE arXiv 2305.07185, Byte Latent Transformer arXiv 2412.09871): open each abstract page before citing; describe each in one sentence of your own.
Done means: \`.venv/bin/python part2-spelling/step1_what_the_model_sees.py\`, \`step2_use_code.py\` and \`step3_why_not_characters.py\` run clean from the repo root, and \`.venv/bin/python -m unittest tests.test_part2 -v\` passes.
Return the structured result.`

const [p1, p2] = await parallel([
  () => agent(part1Prompt, { label: 'part 1: bytes + BPE + GPT-4 tokenizer', phase: 'Build', schema: BUILD_SCHEMA, model: 'sonnet' }),
  () => agent(part2Prompt, { label: 'part 2: why models struggle with spelling', phase: 'Build', schema: BUILD_SCHEMA, model: 'sonnet' }),
])
log(`Build done: part1=${!!p1} part2=${!!p2}`)

// ---------------- Integrate ----------------
phase('Integrate')
const buildReport = JSON.stringify({ part1: p1, part2: p2 }, null, 1)
const integ = await agent(`${COMMON}
YOUR TASK: integrate the repo. Two build agents finished; their reports:
${buildReport}

Do, in order:
1. Write the root README.md as spec §6 describes (pitch; Mermaid diagram; quickstart with python3 -m venv .venv + .venv/bin/pip install -r requirements.txt + the six commands + the test command; map table linking every step; "What this does not cover"; references and credits with the two video timestamp links; link to the sibling repo https://github.com/oCury/llm-pretraining-explained; a "How this repo was built" section linking docs/how-this-was-built.md, docs/decisions.md, docs/design-spec.md and docs/costs.md (those files may not exist yet; the links must use exactly these paths); license).
2. Write .github/workflows/tests.yml as spec §8 describes. Open https://github.com/actions/checkout/releases and https://github.com/actions/setup-python/releases to pick the current major versions that run on Node 24; say which you picked and why in api_notes.
3. Run the whole chain from the repo root, timing each step: part1 step1 -> step2 (default vocab 512) -> step3 -> part2 step1 -> step2 -> step3. Then the full suite: \`.venv/bin/python -m unittest discover -s tests -v\`. Also simulate the CI smoke sequence locally (step2 --vocab-size 300 etc.), then re-run the default step2 so the repo ends with the vocab-512 tokenizer.
4. Save real logs as evidence (create docs/evidence/ files): docs/evidence/01-tests.txt (full unittest output), docs/evidence/02-part1-run.txt and docs/evidence/03-part2-run.txt (the exact commands with their full output and wall time). Put the date 2026-11-28 and the Python + tiktoken versions at the top of each.
5. Make every part README consistent with what the code does NOW: commands, flags, paths, timings and the pasted "What you should see" output (replace stale output with output from this run). Add previous/next navigation links between part READMEs and back to the root.
6. Fix integration bugs anywhere (you may edit any file), keeping changes small. Check terminology is consistent across READMEs (token, token ID, vocabulary, merge).
Return the structured result. In api_notes put the final quickstart commands and measured timings.`,
  { label: 'integrator', phase: 'Integrate', schema: BUILD_SCHEMA, model: 'sonnet' })

// ---------------- Review ----------------
phase('Review')
const reviewers = await parallel([
  () => agent(`${COMMON}
YOUR TASK: independent FACTS and TEACHING review. Do NOT edit any file; only report.
Read every README (root, part1, part2, data) and the explanatory comments in the code.
1. Faithfulness to the video: compare each "what the video says" passage with the transcripts (${T1}, ${T2}). Flag anything the video does not say but the text attributes to it, anything important from the two chapters that is missing, wrong timestamps, and passages too close to the transcript wording.
2. Every factual claim about real systems: token IDs (rerun tiktoken to check them), vocab sizes, paper claims, dates. Open every link and check it says what the text claims. Flag wrong numbers, unsourced numbers, broken links.
3. Technical correctness: byte-level BPE, merge order at encode time, why decode can produce replacement characters for partial byte sequences, the vocab-size vs sequence-length trade-off, the attention-cost wording, what "the model sees token IDs" means (embeddings are learned per ID), why "use code" works.
4. Newcomer reading: jargon before it is explained, missing steps, hype words.
Severity: critical = wrong fact or broken quickstart; high = misleading explanation or unsourced number; medium = clarity gap; low = polish. Give concrete evidence (quote + source) and a concrete fix for each finding.`,
    { label: 'review: facts + teaching', phase: 'Review', schema: FINDINGS_SCHEMA, model: 'sonnet' }),
  () => agent(`${COMMON}
YOUR TASK: independent CODE review plus a NEWCOMER run. Do NOT edit any file inside the repo; only report.
A) Newcomer run: copy the repo without .venv and outputs into ${SCRATCH}/newcomer-run (\`rsync -a --exclude .venv --exclude output --exclude __pycache__ --exclude .git ${REPO}/ ${SCRATCH}/newcomer-run/\`), then follow the root README quickstart LITERALLY there, using /opt/homebrew/bin/python3.12 to create the venv (installing requirements into THAT new venv is allowed and expected), running every command it lists. Time each step. Any instruction that fails, is ambiguous, or prints output that does not match the README is a finding.
B) Code review of all six scripts, bpe.py and the tests: BPE correctness (pair counting, tie-breaking, merge replacement left-to-right without overlaps, encode merge order, decode of partial UTF-8, save/load round trip), performance claims vs measured, error messages for bad input (missing corpus file, vocab_size < 256, missing tokenizer.json), determinism, tests that would still pass if the code were wrong, dead code, functions over ~50 lines, CI workflow correctness (paths, commands, versions).
Severity: critical = crash, wrong result, or broken quickstart; high = real bug or test that does not test; medium = maintainability/clarity; low = polish. Give concrete evidence (command output or file:line) and a concrete fix for each.`,
    { label: 'review: code + newcomer run', phase: 'Review', schema: FINDINGS_SCHEMA, model: 'sonnet' }),
])
const findings = reviewers.filter(Boolean).flatMap(r => r.findings)
const order = { critical: 0, high: 1, medium: 2, low: 3 }
findings.sort((a, b) => order[a.severity] - order[b.severity])
log(`Review: ${findings.length} findings (${findings.filter(f => f.severity !== 'low').length} critical/high/medium)`)

// ---------------- Fix ----------------
phase('Fix')
let fix = null
if (findings.length > 0) {
  fix = await agent(`${COMMON}
YOUR TASK: apply the reviewers' findings. You may edit any file in the repo.
Findings, most severe first (fix ALL critical/high/medium unless a finding is wrong; low ones only if each takes a minute):
${JSON.stringify(findings, null, 1)}

Rules: two reviewers produced these independently and they can be wrong. Before applying each one, verify it (run the code, rerun tiktoken, open the source). If it is wrong, skip it and write the reason. If a fix changes behavior or output, rerun the affected script and update the README output it shows AND the matching docs/evidence/ log. When done, rerun the whole chain (all six scripts, default vocab 512 at the end) and the full suite \`.venv/bin/python -m unittest discover -s tests -v\`; it must pass. Overwrite docs/evidence/01-tests.txt with the final test output.
Return the structured result with the tail of the final test output.`,
    { label: 'fixer', phase: 'Fix', schema: FIX_SCHEMA, model: 'sonnet' })
} else {
  log('No findings: skipping fixer')
}

// ---------------- Document ----------------
phase('Document')
const docReport = JSON.stringify({
  build: { part1: p1, part2: p2 },
  integrate: integ,
  review_summaries: reviewers.filter(Boolean).map(r => r.summary),
  findings,
  fix,
}, null, 1)
const doc = await agent(`${COMMON}
YOUR TASK: write the process documentation for the owner's portfolio. You may edit ONLY: docs/how-this-was-built.md (new), docs/evidence/04-review-findings.md (new), docs/decisions.md (append only, to the "Build-time decisions" section), and the root README.md (only to fix links to these docs).
Model to follow for tone and structure (read it): ~/Projetos/llm-pretraining-explained/docs/how-this-was-built.md — plain, factual, checkable, no hype. Do not copy its numbers; this is a different build.
Everything that happened in this orchestration, as returned by each agent:
${docReport}

Facts you can state: date 2026-11-28; the orchestration started at ${args.startedAt} local time; the workflow had 7 agents in 5 phases (Build: 2 in parallel; Integrate: 1; Review: 2 in parallel; Fix: 1; Document: 1 = you), all on Claude Sonnet, none allowed to spawn agents; the script is docs/evidence/05-orchestration-workflow.js (the orchestrator copies it there after the run; link it). The owner gave one instruction and delegated every decision (quote it in English translation: "Let's create a GitHub repo for the tokenization part of this video. It has two parts, so watch out for that. Put an orchestrator agent in charge of everything and every decision, and document everything so I can put it in my portfolio and use it later.").
Write:
1. docs/how-this-was-built.md: who did what (owner, orchestrator, agents; be honest that AI agents wrote the code and text and reviewed each other, and that a final verification is done by the orchestrator outside the agent team); "At a glance" table (leave the cells for wall time, tokens, tool calls and cost as "TBD (filled in after the run)" — the orchestrator measures them from the transcripts); how the two video parts were found (chapter list + captions, decisions D1 and D8); the team and the flow as a Mermaid diagram; what each agent produced; what the review found (counts by severity, the 3-5 most instructive findings in one line each) and what was fixed vs skipped with reasons; "What the orchestrator checked by hand" section left as a TBD placeholder; "How to reproduce"; links to decisions.md, design-spec.md, costs.md, evidence/.
2. docs/evidence/04-review-findings.md: every finding as a table (severity, file, problem, outcome: fixed / skipped + reason), taken from the reports above.
3. Append to docs/decisions.md under "Build-time decisions": one row per meaningful deviation the agents reported (what, why), numbered B1, B2, ...
Check every link you write resolves to a file that exists (or is one of the TBD files named above).
Return the structured result.`,
  { label: 'documenter', phase: 'Document', schema: DOC_SCHEMA, model: 'sonnet' })

return {
  build: { part1: p1, part2: p2 },
  integrate: integ,
  review_summaries: reviewers.filter(Boolean).map(r => r.summary),
  findings,
  fix,
  doc,
}
