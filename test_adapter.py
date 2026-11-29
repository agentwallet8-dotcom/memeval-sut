"""Test the adapter through the real memeval python-bridge Dispatcher.

This drives adapter.py exactly the way the evaluator drives a
python-bridge SUT (handshake/describe/reset/ingest/ready/retrieve),
but in-process and without Docker, so it validates the protocol
contract (ingest accounting, source_ids provenance, budget handling)
and confirms the adapter's scores match the retriever's.

Usage: python3 test_adapter.py [--suite /tmp/pmb-retrieval.json]
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

# The bridge package lives in the upstream repo (read-only reference).
BRIDGE = Path("/home/hatch/workspace/hunting/memeval-upstream/suts/_bridge/python")
sys.path.insert(0, str(BRIDGE))
sys.path.insert(0, str(Path(__file__).parent))

from memeval_bridge import Dispatcher  # noqa: E402
from harness import retrieval_metrics, aggregate  # noqa: E402


def load_adapter():
    spec = importlib.util.spec_from_file_location(
        "sut_adapter", Path(__file__).parent / "adapter.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Adapter({})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default=str(Path(__file__).parent / "pmb-retrieval.json"))
    args = ap.parse_args()

    with open(args.suite) as f:
        suite = json.load(f)

    adapter = load_adapter()
    d = Dispatcher(adapter)

    # handshake + describe
    hs = d.call("handshake", {})
    assert hs["protocol"] == "paeval-v2", hs
    desc = d.call("describe", {})
    print("describe:", desc["name"], desc["version"], desc["capabilities"])
    assert desc["read_only_queries"] is True

    per_case = []
    for ep in suite["episodes"]:
        events = []
        for e in ep["events"]:
            ev = dict(e)
            ev["id"] = ev.pop("source_id", ev.get("id"))
            events.append(ev)
        ns = "test-ns"
        d.call("reset", {"ns": ns})
        h = d.call("ingest", {"ns": ns, "events": events})
        assert h["accepted"] == len(events) and h["filtered"] == 0 and h["failed"] == 0, h
        r = d.call("ready", {"ns": ns, "handle": h, "deadline": None})
        assert r["visible"] is True, r
        for case in ep["cases"]:
            req = {
                "query": case["query"],
                "user": case.get("user", ""),
                "scope": case.get("scope") or [],
                "budget": {"top_k": 10, "max_context_chars": 100000},
                "output_format": "",
                "query_invocation_id": case["id"],
            }
            resp = d.call("retrieve", {"ns": ns, "request": req})
            items = resp.get("items", [])
            predicted = [it["id"] for it in items]
            # source_ids must be lists of ingested ids (Dispatcher enforces)
            for it in items:
                assert isinstance(it["source_ids"], list)
                assert it["source_ids"] and it["source_ids"][0] == it["id"]
            gold = case["gold"].get("evidence_ids", [])
            exhaustive = case["gold"].get("exhaustive", False)
            m, _ = retrieval_metrics(predicted, gold, exhaustive, 10)
            per_case.append({"id": case["id"], "metrics": m,
                             "gold_n": len(gold), "pred_n": len(predicted)})
        d.call("close", {})
    agg = aggregate(per_case)
    print("--- ADAPTER via Dispatcher (PMB retrieval) ---")
    for k in ["recall", "ndcg", "hit", "mrr", "all_evidence",
              "precision", "empty_result_correct"]:
        mean, n = agg[k]
        print(f"  {k:22s} {round(mean, 4) if mean is not None else None}  (n={n})")
    # v2 numbers (gold-rule eligibility, full top-10, empty threshold 1.0,
    # max-fuzzy 1.0). Note the adapter path ingests a whole episode and
    # does not apply the per-case cutoff, so its precision / empty rate
    # differ slightly from harness.py (which respects the cutoff); the
    # graded path is main.py, which receives exactly the case's events.
    assert abs(agg["recall"][0] - 0.9767) < 0.002, agg["recall"]
    assert abs(agg["ndcg"][0] - 0.9718) < 0.002, agg["ndcg"]
    assert abs(agg["precision"][0] - 0.1592) < 0.002, agg["precision"]
    assert abs(agg["empty_result_correct"][0] - 0.8125) < 0.002, agg["empty_result_correct"]
    print("Adapter matches retriever v2 numbers. Protocol checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
