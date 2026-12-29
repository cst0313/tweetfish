"""Collect verify/logs into results.csv. Prints the totals. Only measured numbers appear."""
import csv, json, sys
from pathlib import Path
R = Path(__file__).parent.parent; sys.path.insert(0, str(R / "weights")); import build as B
L = R / "verify" / "logs"; lines = lambda f: [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
rows = []
for name, cfg in B.RUNGS.items():
    c = B.count(B.build(**cfg)); base = dict(rung=name, params_total=c["total"], params_nonzero=c["nonzero"], params_ternary=c["ternary"], d_model=c["d_model"], heads=c["heads"], neurons=c["neurons"])
    for e in {(x["net"], x["depth"]): x for x in lines(L / "endgames.jsonl")}.values():
        if e["net"] == name: rows.append({**base, "depth": e["depth"], "check": "exact oracle, every white-to-move state", "positions": e["states"], "legal_pct": e["legal"], "optimal_pct": e["optimal"], "games_won_pct": e["won"], "iterations_median": e["iter_median"], "iterations_max": e["iter_max"]})
    for f in sorted(L.glob(f"{name}_d*.jsonl")):
        s = list({x["shard"]: x for x in lines(f)}.values()); n = sum(x["positions"] for x in s)
        rows.append({**base, "depth": s[0]["depth"], "check": "move and score vs ref/search.py", "positions": n, "disagreements": sum(x["disagreements"] for x in s), "iterations_mean": round(sum(x["iter_sum"] for x in s) / n), "iterations_median": sorted(x["iter_median"] for x in s)[len(s) // 2], "iterations_max": max(x["iter_max"] for x in s)})
F = ["rung", "params_total", "params_nonzero", "params_ternary", "d_model", "heads", "neurons", "depth", "check", "positions", "disagreements", "legal_pct", "optimal_pct", "games_won_pct", "iterations_mean", "iterations_median", "iterations_max"]
with (R / "results.csv").open("w", newline="") as h: w = csv.DictWriter(h, F, lineterminator="\n"); w.writeheader(); w.writerows(rows)
print((R / "results.csv").read_text())
