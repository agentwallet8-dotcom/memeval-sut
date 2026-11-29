# Hybrid memory retrieval SUT for memeval

A memory retrieval system for the make.fun bounty **"Memory Systems
Challenge: Beat the Baselines on memeval"**. It is a pure-stdlib
Python program (`main.py`) that reads one case per run and writes the
ranked evidence ids — no model calls, no network access, no external
data — and it out-scores all built-in baselines on the public dev
cases, which use the same pass rule as the hidden final.

## How the bounty is actually graded (read this first)

The bounty description names memeval's adapter protocol, but the
kit's rules replace it with **one file in, one file out**: the grader
runs `main.py` once per case in a fresh sandbox (1 CPU, 1024 MB, no
network, **0.9 s per case**). It reads `/input/<id>.in`
(`{"events": [...], "request": {...}}`) and must write
`/output/<id>.out` — a JSON array of event ids, at most `top_k` (10).
There is no JSON-RPC adapter, no Docker, no host-side evaluator.

The pass rule is memeval's `hit` and `empty_result_correct`, and
nothing else:

- a case with evidence passes iff the output names **at least one**
  gold id (hit@10);
- a case with no evidence passes iff the output is `[]`
  (empty_result_correct).

Non-gold ids cost nothing. Order earns nothing. Recall, nDCG, MRR and
precision have no pass/fail form. The final is 30 hidden cases worth
100 points: 22 with evidence share 73 points, 8 without share 27, so
`score = 73 × hit@10 + 27 × empty_result_correct`. The published
calibration on the hidden suite is `null` 27, `recent` 25, `bm25` 65.
The adapter (`adapter.py` + `manifest.json`) is kept as the memeval
interface for development, but the grader runs `main.py`, not the
adapter.

## Files

| File | What it is |
|---|---|
| `main.py` | **The graded entrypoint.** Reads `/input/<id>.in`, writes `/output/<id>.out` (JSON array of ids). Accepts `[input [output]]` args for local testing. |
| `retriever.py` | The retrieval engine (`HybridRetriever`) plus an exact port of the Go `bm25` baseline used for local comparison. Pure stdlib. |
| `adapter.py` | The memeval python-bridge adapter (`describe / reset / ingest / ready / retrieve / dump`) for local development against the real bridge. Retrieval only; `answer` is unsupported. |
| `manifest.json` | Schema-v3 SUT manifest (`python-bridge`, network `none`, no LLM, no embeddings). Validates against `sut-manifest.v3.json`. |
| `requirements.in` | Empty — standard library only, nothing to install. |
| `LICENSE` | MIT. |
| `harness.py` | Local test driver: runs a retriever over the PMB retrieval suite and scores it with an exact port of memeval's Go scoring. |
| `test_adapter.py` | Drives `adapter.py` through the real `memeval_bridge` Dispatcher (the same code path the evaluator uses) and checks the scores match. |
| `eval_dev.py` | Runs a retriever over the kit's 77 public dev cases and scores them with the kit checker's rule (hit / empty_result_correct, dev points). Also sweeps the empty threshold. |
| `test_main.py` | End-to-end test of `main.py` as the grader runs it (subprocess per case, twice each): dev score, wall time vs the 0.9 s cap, byte-identical outputs. |
| `pmb-retrieval.json` | The public PMB retrieval suite (75 cases, 35 events), exported with `memeval import pmb --as retrieval`. |
| `bin/memeval` | The memeval evaluator binary (Go 1.27 build) used for the official baseline runs. Not part of the submitted repo. |
| `baseline-bm25/`, `baseline-recent/`, `baseline-null/` | Official evaluator reports for the built-in baselines on this suite. Not part of the submitted repo. |

## Method

The score for an event is a hybrid of three signals, all computed from
the ingested corpus itself (no external data, no embeddings):

- **BM25** (exact port of the baseline's: k1=1.5, b=0.75) on
  content + canonical name + aliases. The primary lexical signal.
- **TF-IDF cosine** between query and document (corpus IDF). A second
  lexical signal that rewards overall topical overlap.
- **Per-token fuzzy similarity**: for each query token, the best
  character-trigram Jaccard similarity to any document token. Two
  forms are used — the **mean** over query tokens and the **max**
  (best single token match). The max catches a typo like
  `typsecript` → `typescript` when the rest of the query has no
  lexical foothold in the document and the mean alone dilutes it
  below any usable floor.

Eligibility follows the gold rule exactly (competition rules, "Which
events are evidence"). An event can be gold only when it is the asking
user's own, not superseded / archived, not resolved, not an open
question, **not pinned**, **not universal-scope**, and **in-scope**
(shares a domain with the query scope; an event with no scope is in
every scope). Only such events are returned — anything else can never
be gold, so returning it only wastes a top-10 slot. This is the
biggest single improvement over v1, which boosted pinned events and
treated universal scope as a match.

On top of eligibility, the output follows the pass rule, not
precision:

- **Full top-10 when there is evidence.** Non-gold ids cost nothing
  and order earns nothing, so truncating to a relevance floor can only
  lose hits. When the best score clears the empty threshold, the whole
  top-10 by score is returned.
- **Empty decision is a single threshold** on the best score
  (`empty_threshold = 1.0`, on a stable plateau from 0.9 to 1.5).
  Below it, return `[]`.
- **Relation expansion** — if a retrieved entity is a participant in
  an eligible relation, that relation is also evidence about it and
  fills any leftover top-10 slot (never displacing a scored item).

## Results

### Dev cases (77 public cases, the kit's checker rule, 100 points)

Measured with `test_main.py` (the graded path, subprocess per case)
and `eval_dev.py` (in-process, identical numbers).

| system | dev score | hit@10 | empty_correct | hidden-style (73·hit + 27·empty) |
|---|---|---|---|---|
| **hybrid v2 (ours)** | **88/100** | **0.955** | **0.818** | **91.8** |
| hybrid v1 | 81/100 | 0.932 | 0.667 | 87.3 |
| bm25 (ported) | 71/100 | 0.909 | 0.455 | 78.6 |
| recent | 12/100 | 0.250 | 0.030 | 19.1 |
| null | 41/100 | 0.000 | 1.000 | 27.0 |

v2 beats v1 by 7 dev points (eligibility filters + full top-10) and
beats bm25 by 17. Worst per-case wall time is 0.085 s against the
0.9 s cap, and two runs of every case write byte-identical outputs.
Robustness: the threshold sits on a plateau (0.9–1.5 all score 88),
and split-half scores are 53/61 (first half) and 35/39 (second half)
with hidden-style 92.3 and 89.9 — no single half carries the total.
The hidden suite is 4 new episodes, so the dev number is a proxy;
expect the hidden score somewhat below 91.8, still well above bm25's
published 65.

Remaining dev failures (8): five no-evidence cases where eligible
events match lexically but the gold labellers judged them not evidence
(advice/decision/meta questions — "How should I open the next chapter
with Mara?", "any open questions?", "should we self-host… or Fly.io?",
"MongoDB collection typing patterns", "tell me about Mara's backstory"),
two evidence cases with a typo / suggestion phrasing whose best score
falls below the threshold ("typsecript compilation config", "Which city
does the user live in?" — a semantic gap: the event says "I moved to
Lisbon", the query says "city"), and one more of the same kind.

### PMB retrieval suite (75 cases, memeval's own metrics)

Official evaluator runs for the baselines; our system measured with
`harness.py`, whose ported BM25 reproduces the official BM25 numbers
exactly (recall 0.9186, ndcg 0.8604, precision 0.3764,
empty_result_correct 0.4375), so the comparison is faithful.

| metric | hybrid v2 | hybrid v1 | bm25 | recent | null |
|---|---|---|---|---|---|
| recall | **0.9767** | 0.9419 | 0.9186 | 0.1545 | 0.0000 |
| ndcg | **0.9718** | 0.9060 | 0.8604 | 0.0840 | 0.0000 |
| hit | **0.9767** | 0.9535 | 0.9302 | 0.2326 | 0.0000 |
| mrr | **0.9767** | 0.9031 | 0.8566 | 0.0721 | 0.0000 |
| all_evidence | **0.9767** | 0.9302 | 0.9070 | 0.0930 | 0.0000 |
| precision | 0.1592 | **0.4958** | 0.3764 | 0.0141 | 0.0000 |
| empty_result_correct | **0.8125** | 0.6562 | 0.4375 | 0.1250 | 1.0000 |

v2 improves six of the seven PMB metrics over v1. **Precision is the
one that falls (0.4958 → 0.1592), deliberately**: returning a full
top-10 puts many non-gold ids in the output, and gold is usually a
single id, so precision is low by construction. Precision is not
scored in the hidden grading — hit is — so do not "fix" it by
truncating the list; that would lower the hit rate, which is what the
prize is decided on. (`fullcontext` cannot run in retrieval mode — the
evaluator refuses it with "fullcontext requires fixed_reader mode" —
so it is not a retrieval baseline.) `null` scores 1.0000 on
empty_result_correct only because it returns nothing at all, which
also zeroes every other metric.

## Reproduce

```sh
# Dev score through the graded entrypoint (subprocess per case)
python3 test_main.py
# Dev score in-process + threshold sweep
python3 eval_dev.py
python3 eval_dev.py --sweep
# PMB metrics vs the ported baseline (validates the harness first)
python3 harness.py
# The adapter through the real bridge Dispatcher
python3 test_adapter.py
# Official baseline scores (needs the Go-built binary in bin/)
bin/memeval run --suite pmb-retrieval.json --sut bm25 --out baseline-bm25 --no-logs
```

## Offline / held-out notes

- The system makes **no network calls** and loads **no models**: only
  Python's `re`, `math`, `json` and `sys`/`os` from the standard
  library. `main.py` starts in ~0.08 s per case including interpreter
  start, against the 0.9 s cap.
- Nothing is tuned to PMB's or the dev cases' specific content. The
  eligibility filters are the gold rule itself; the full top-10 and
  the empty threshold follow from the pass rule; the signals (BM25,
  TF-IDF, trigram fuzzy) are corpus-derived. The threshold sits on a
  stable plateau (0.9–1.5), so it is not a knife-edge fit.
- **Not yet verified end-to-end in a container** (no Docker on this
  machine): `main.py` is verified through the exact graded path
  (subprocess per case, checker rule, determinism, wall time), and the
  adapter passes the real bridge Dispatcher in-process, but the
  make.fun server-side grading run has not been executed here.

## Entry

This repository is the entry: a public GitHub repo. The graded
program is `main.py` at the root (with `retriever.py` beside it);
`adapter.py`, `manifest.json`, `requirements.in`, `LICENSE` and
`README.md` complete it, and `harness.py`, `test_adapter.py`,
`eval_dev.py`, `test_main.py` are the local test evidence. Submit with
the make.fun kit using this repo's commit SHA and a transcript bundle
of the sessions that built it. The repo must also carry an OSI license
(`LICENSE`, MIT) and its GitHub About must link make.fun (the
`repo_about` intake check).
