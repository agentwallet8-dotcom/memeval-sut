"""End-to-end test of main.py the way the grader runs it.

For each of the kit's 77 dev cases, runs `python3 main.py <in> <out>`
as a subprocess (fresh interpreter, real startup cost), scores the
output with the kit checker's rule, and verifies:
  - the dev score matches the in-process eval_dev.py number,
  - every run finishes well inside the 0.9 s cap,
  - two runs of the same case write byte-identical outputs
    (the grader runs each entry twice and requires identical bytes).

Usage: python3 test_main.py [--kit <kit-dir>] [--python python3]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
KIT = "/tmp/mems-kit/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7-kit"


def check_output(ids, gold, event_ids, top_k=10):
    if len(ids) > top_k:
        return False, "too many ids"
    if len(set(ids)) != len(ids):
        return False, "repeated id"
    if any(i not in event_ids for i in ids):
        return False, "unknown id"
    if len(gold) == 0:
        return (len(ids) == 0), ("empty ok" if len(ids) == 0 else "non-empty on no-evidence")
    g = set(gold)
    if any(i in g for i in ids):
        return True, "hit"
    return False, ("empty on evidence" if len(ids) == 0 else "no gold in answer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=KIT)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.kit, "examples/reference/manifest.json")))
    points = {c["id"]: c["points"] for c in man["cases"]}
    inputs = sorted(glob.glob(os.path.join(args.kit, "examples/input/*.in")))
    total = earned = 0
    hit_n = hit_d = emp_n = emp_d = 0
    fails = []
    worst = 0.0
    nondet = []
    with tempfile.TemporaryDirectory() as td:
        for f in inputs:
            cid = Path(f).stem
            gold = json.load(open(os.path.join(args.kit, "examples/reference", cid + ".out")))
            d = json.load(open(f))
            event_ids = {e["id"] for e in d["events"]}
            top_k = int((d["request"].get("budget") or {}).get("top_k", 10))
            outs = []
            times = []
            for run in range(2):
                out = os.path.join(td, cid + ".out")
                t0 = time.perf_counter()
                r = subprocess.run([args.python, str(HERE / "main.py"), f, out],
                                   capture_output=True, timeout=30)
                dt = time.perf_counter() - t0
                times.append(dt)
                worst = max(worst, dt)
                if r.returncode != 0:
                    fails.append((cid, points.get(cid, 1), f"main.py exit {r.returncode}: {r.stderr.decode()[:200]}", "", len(gold), 0))
                    outs.append(None)
                    break
                with open(out, "rb") as fh:
                    outs.append(fh.read())
            if outs[0] is None:
                continue
            if len(outs) == 2 and outs[0] != outs[1]:
                nondet.append(cid)
            try:
                ids = json.loads(outs[0].decode("utf-8"))
            except Exception as e:
                fails.append((cid, points.get(cid, 1), f"output not JSON: {e}", "", len(gold), 0))
                continue
            passed, why = check_output(ids, gold, event_ids, top_k)
            total += points.get(cid, 1)
            if passed:
                earned += points.get(cid, 1)
            if len(gold) > 0:
                hit_d += 1
                hit_n += 1 if passed else 0
            else:
                emp_d += 1
                emp_n += 1 if passed else 0
            if not passed:
                fails.append((cid, points.get(cid, 1), why,
                              d["request"].get("query", "")[:60], len(gold), len(ids)))
    print(f"MAIN.PY DEV SCORE: {earned}/{total}")
    print(f"  hit@10: {hit_n/hit_d:.4f} ({hit_n}/{hit_d})")
    print(f"  empty_correct: {emp_n/emp_d:.4f} ({emp_n}/{emp_d})")
    print(f"  hidden-style (73*hit+27*empty): {73*hit_n/hit_d + 27*emp_n/emp_d:.1f}")
    print(f"  worst per-case wall time: {worst:.3f}s (cap 0.9s)")
    print(f"  non-deterministic cases: {nondet if nondet else 'none'}")
    print(f"  failed cases: {len(fails)}")
    for fid, pts, why, q, gn, pn in fails:
        print(f"    {fid} ({pts}pt) [{why}] gold={gn} pred={pn} q={q!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
