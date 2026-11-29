"""Test harness: run a retriever over the PMB retrieval suite and score it
with an exact port of memeval's Go scoring (internal/scoring/metrics.go)
and aggregation (mean over scored cases, same n rules as the report).

Usage:
    python3 harness.py [--suite /tmp/pmb-retrieval.json]

It first runs the ported BM25 baseline and checks it reproduces the
official evaluator's BM25 numbers on this suite (recall 0.9186, ndcg
0.8604, precision 0.3764, empty_result_correct 0.4375). If it matches,
the harness is faithful and the hybrid's numbers are trustworthy.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retriever import HybridRetriever, bm25_baseline_retrieve


def retrieval_metrics(predicted, gold, exhaustive, k):
    """Exact port of Go scoring.Retrieval (internal/scoring/metrics.go)."""
    p = []
    seen = set()
    for x in predicted:
        if x not in seen:
            seen.add(x)
            p.append(x)
    if len(p) > k:
        p = p[:k]
    g = set(gold)
    m = {"hit": None, "recall": None, "mrr": None, "all_evidence": None,
         "ndcg": None, "precision": None, "empty_result_correct": None}
    empty_expected = len(g) == 0
    if len(g) == 0:
        if exhaustive:
            if len(p) > 0:
                m["precision"] = 0.0
            m["empty_result_correct"] = 1.0 if len(p) == 0 else 0.0
        return m, empty_expected
    hits = 0
    dcg = 0.0
    ideal = 0.0
    mrr = 0.0
    for i, x in enumerate(p):
        if x in g:
            hits += 1
            dcg += 1 / math.log2(i + 2)
            if mrr == 0:
                mrr = 1 / (i + 1)
    for i in range(min(len(g), k)):
        ideal += 1 / math.log2(i + 2)
    ndcg = (dcg / ideal) if ideal > 0 else 0.0
    m["hit"] = 1.0 if hits > 0 else 0.0
    m["recall"] = hits / len(g)
    m["mrr"] = mrr
    m["all_evidence"] = 1.0 if hits == len(g) else 0.0
    m["ndcg"] = ndcg
    if exhaustive:
        precision = 0.0
        if len(p) > 0:
            precision = hits / len(p)
        m["precision"] = precision
    return m, empty_expected


def run_suite(suite_path, retriever_fn, top_k=10, max_chars=100000):
    with open(suite_path) as f:
        suite = json.load(f)
    per_case = []
    for ep in suite["episodes"]:
        events = ep["events"]
        for case in ep["cases"]:
            cutoff = case.get("cutoff", len(events))
            # suite Event uses source_id; the protocol uses id — normalise
            visible = []
            for e in events[:cutoff]:
                ev = dict(e)
                ev["id"] = ev.pop("source_id", ev.get("id"))
                visible.append(ev)
            gold = case["gold"].get("evidence_ids", [])
            exhaustive = case["gold"].get("exhaustive", False)
            items = retriever_fn(visible, case)
            predicted = [it["id"] for it in items]
            m, _ = retrieval_metrics(predicted, gold, exhaustive, top_k)
            per_case.append({"id": case["id"], "metrics": m,
                             "gold_n": len(gold), "pred_n": len(predicted)})
    return per_case


def aggregate(per_case):
    """Mean over scored cases, mirroring the report's n rules:
    recall/hit/mrr/ndcg/all_evidence: gold non-empty cases only.
    precision: exhaustive cases with non-null precision.
    empty_result_correct: gold-empty exhaustive cases only."""
    out = {}
    for key in ["hit", "recall", "mrr", "ndcg", "all_evidence"]:
        vals = [c["metrics"][key] for c in per_case
                if c["gold_n"] > 0 and c["metrics"][key] is not None]
        out[key] = (sum(vals) / len(vals), len(vals)) if vals else (None, 0)
    vals = [c["metrics"]["precision"] for c in per_case
            if c["metrics"]["precision"] is not None]
    out["precision"] = (sum(vals) / len(vals), len(vals)) if vals else (None, 0)
    vals = [c["metrics"]["empty_result_correct"] for c in per_case
            if c["gold_n"] == 0 and c["metrics"]["empty_result_correct"] is not None]
    out["empty_result_correct"] = (sum(vals) / len(vals), len(vals)) if vals else (None, 0)
    return out


def print_table(name, agg):
    print(f"--- {name} ---")
    for k in ["recall", "ndcg", "hit", "mrr", "all_evidence",
              "precision", "empty_result_correct"]:
        mean, n = agg[k]
        print(f"  {k:22s} {mean if mean is None else round(mean, 4)}  (n={n})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default=str(Path(__file__).parent / "pmb-retrieval.json"))
    args = ap.parse_args()

    def baseline_fn(visible, case):
        return bm25_baseline_retrieve(
            visible, case["query"], case.get("user", ""),
            top_k=10, max_chars=100000)

    def hybrid_fn(visible, case):
        r = HybridRetriever()
        r.ingest(visible)
        return r.retrieve(case["query"], case.get("user", ""),
                          scope=case.get("scope") or [],
                          top_k=10, max_chars=100000)

    print("Running ported BM25 baseline ...")
    base_cases = run_suite(args.suite, baseline_fn)
    base_agg = aggregate(base_cases)
    print_table("BM25 (ported, harness)", base_agg)

    print("Official evaluator BM25 on this suite:")
    print("  recall 0.9186 (n=43)  ndcg 0.8604 (n=43)  precision 0.3764 (n=61)"
          "  empty_result_correct 0.4375 (n=32)  hit 0.9302  mrr 0.8566"
          "  all_evidence 0.9070")
    ok = (abs(base_agg["recall"][0] - 0.9186) < 0.002
          and abs(base_agg["ndcg"][0] - 0.8604) < 0.002
          and abs(base_agg["precision"][0] - 0.3764) < 0.002
          and abs(base_agg["empty_result_correct"][0] - 0.4375) < 0.002)
    print(f"Harness faithful to official BM25: {ok}")
    if not ok:
        print("WARNING: ported BM25 does not match official — do not trust hybrid numbers.")
        return 1

    print("Running hybrid retriever ...")
    hyb_cases = run_suite(args.suite, hybrid_fn)
    hyb_agg = aggregate(hyb_cases)
    print_table("HYBRID (ours)", hyb_agg)

    print("Delta (hybrid - bm25):")
    for k in ["recall", "ndcg", "hit", "mrr", "all_evidence",
              "precision", "empty_result_correct"]:
        b = base_agg[k][0]
        h = hyb_agg[k][0]
        if b is not None and h is not None:
            print(f"  {k:22s} {h - b:+.4f}")
    # per-case wins/losses on recall for diagnosis
    wins = losses = 0
    for bc, hc in zip(base_cases, hyb_cases):
        br = bc["metrics"]["recall"]
        hr = hc["metrics"]["recall"]
        if br is not None and hr is not None:
            if hr > br:
                wins += 1
            elif hr < br:
                losses += 1
    print(f"Recall per-case: hybrid wins {wins}, loses {losses} (of 43 gold-nonempty)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
