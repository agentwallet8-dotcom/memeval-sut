"""Dev-phase evaluator for the memeval bounty.

Runs a retriever over the kit's 77 public dev cases (examples/input/*.in)
and scores them with the exact checker rule from the kit
(examples/reference/checker/pack/main.ts):
  - output must be a valid JSON array of <= top_k unique ids, each an
    event id of the case;
  - gold non-empty: pass iff output contains >= 1 gold id (hit@10);
  - gold empty: pass iff output == [] (empty_result_correct).
Non-gold ids cost nothing; order earns nothing.
Score is the manifest's points (77 cases, 100 points total).

Usage:
    python3 eval_dev.py [--kit <kit-dir>] [--floor-abs F] [--floor-rel R]
                        [--mode cutoff|full10] [--verbose]

--mode cutoff: current behaviour (score floor truncates the list).
--mode full10: threshold decides empty vs non-empty only; a non-empty
   answer is always the full top-10 by score.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retriever import HybridRetriever

KIT = "/tmp/mems-kit/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7-kit"


def load_cases(kit_dir):
    man = json.load(open(os.path.join(kit_dir, "examples/reference/manifest.json")))
    points = {c["id"]: c["points"] for c in man["cases"]}
    cases = []
    for f in sorted(glob.glob(os.path.join(kit_dir, "examples/input/*.in"))):
        cid = Path(f).stem
        d = json.load(open(f))
        gold = json.load(open(os.path.join(kit_dir, "examples/reference", cid + ".out")))
        cases.append({"id": cid, "points": points.get(cid, 1),
                      "events": d["events"], "request": d["request"],
                      "gold": gold})
    return cases


def check_output(ids, gold, event_ids, top_k=10):
    """Mirror the kit checker. Returns (valid, passed, why)."""
    if len(ids) > top_k:
        return False, False, "too many ids"
    if len(set(ids)) != len(ids):
        return False, False, "repeated id"
    if any(i not in event_ids for i in ids):
        return False, False, "unknown id"
    if len(gold) == 0:
        return True, (len(ids) == 0), ("empty ok" if len(ids) == 0 else "non-empty on no-evidence")
    g = set(gold)
    if any(i in g for i in ids):
        return True, True, "hit"
    return True, False, ("empty on evidence" if len(ids) == 0 else "no gold in answer")


def run(cases, retriever_fn, verbose=False):
    total_points = 0
    earned = 0
    hit_n = hit_d = 0
    emp_n = emp_d = 0
    fails = []
    worst_time = 0.0
    for c in cases:
        t0 = time.perf_counter()
        ids = retriever_fn(c["events"], c["request"])
        dt = time.perf_counter() - t0
        worst_time = max(worst_time, dt)
        event_ids = {e["id"] for e in c["events"]}
        top_k = int((c["request"].get("budget") or {}).get("top_k", 10))
        valid, passed, why = check_output(ids, c["gold"], event_ids, top_k)
        total_points += c["points"]
        if passed:
            earned += c["points"]
        if len(c["gold"]) > 0:
            hit_d += 1
            if passed:
                hit_n += 1
        else:
            emp_d += 1
            if passed:
                emp_n += 1
        if not passed:
            fails.append((c["id"], c["points"], why,
                          c["request"].get("query", "")[:60],
                          len(c["gold"]), len(ids)))
    return {
        "score": earned, "total": total_points,
        "hit": (hit_n / hit_d if hit_d else None), "hit_n": hit_n, "hit_d": hit_d,
        "empty": (emp_n / emp_d if emp_d else None), "emp_n": emp_n, "emp_d": emp_d,
        "fails": fails, "worst_time_s": worst_time,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=KIT)
    ap.add_argument("--floor-abs", type=float, default=0.8)
    ap.add_argument("--floor-rel", type=float, default=0.20)
    ap.add_argument("--empty-threshold", type=float, default=1.0,
                    help="absolute best-score threshold for the empty decision "
                         "(default 1.0 = the shipped value; None = legacy "
                         "max(floor_abs, floor_rel*best))")
    ap.add_argument("--fuzzy-max-weight", type=float, default=1.0)
    ap.add_argument("--sweep", action="store_true",
                    help="sweep empty_threshold over a grid and print the table")
    ap.add_argument("--mode", choices=["cutoff", "full10"], default="full10")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cases = load_cases(args.kit)
    print(f"dev cases: {len(cases)} (evidence {sum(1 for c in cases if c['gold'])} / "
          f"no-evidence {sum(1 for c in cases if not c['gold'])})")

    def make_fn(threshold):
        def fn(events, request):
            r = HybridRetriever(floor_abs=args.floor_abs, floor_rel=args.floor_rel,
                                empty_threshold=threshold,
                                fuzzy_max_weight=args.fuzzy_max_weight)
            r.ingest(events)
            items = r.retrieve(request.get("query", ""), request.get("user", ""),
                               scope=request.get("scope") or [],
                               top_k=int((request.get("budget") or {}).get("top_k", 10)),
                               max_chars=int((request.get("budget") or {}).get("max_context_chars", 100000)))
            return [it["id"] for it in items]
        return fn

    if args.sweep:
        print(f"{'threshold':>10} {'score':>6} {'hit':>7} {'empty':>7}  {'hidden-style':>12} fails")
        for th in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
            res = run(cases, make_fn(th))
            hs = 73 * res['hit'] + 27 * res['empty']
            print(f"{th:>10} {res['score']:>6} {res['hit']:>7.3f} {res['empty']:>7.3f}  {hs:>12.1f} {len(res['fails'])}")
        return 0

    fn = make_fn(args.empty_threshold)

    res = run(cases, fn, verbose=args.verbose)
    print(f"DEV SCORE: {res['score']}/{res['total']}")
    print(f"  hit@10: {res['hit']:.4f} ({res['hit_n']}/{res['hit_d']})")
    print(f"  empty_correct: {res['empty']:.4f} ({res['emp_n']}/{res['emp_d']})")
    print(f"  worst per-case time: {res['worst_time_s']:.3f}s (cap 0.9s)")
    print(f"  failed cases: {len(res['fails'])}")
    for fid, pts, why, q, gn, pn in res["fails"]:
        print(f"    {fid} ({pts}pt) [{why}] gold={gn} pred={pn} q={q!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
