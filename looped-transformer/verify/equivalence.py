"""Network vs ref/search.py, move for move AND score for score (if the game is already over, only "no move" is required).
  python verify/equivalence.py R4_full 2 [--jobs 6] [--shards 0-104]     resumable; one JSON line per shard in verify/logs
Every disagreement is appended to verify/logs/disagreements.txt with its FEN."""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from common import *
LOG = ROOT / "verify" / "logs"

def shard(name, depth, k):
    raw = (ROOT / "verify" / "data" / f"{k:03}.bin").read_bytes(); sts = []
    for x in struct.iter_unpack("70b", raw):
        st = (list(x[:64]), bool(x[64]), list(x[65:69]), x[69])
        if name == "R3_pawnless": st = ([0 if abs(p) == 1 else p for p in st[0]], st[1], [0] * 4, 64)
        if name == "R3_pawnless" and search.attacked(st[0], st[0].index(-6 if st[1] else 6), 1 if st[1] else -1): continue
        sts.append(st)
    t = time.time(); N = net(name, sts, depth); tn = time.time() - t; bad = []
    for st, (mv, sc, n) in zip(sts, N):
        v, m = search.loopfish(st, depth) if name.startswith("R5") else search.negamax(st, depth)
        if mv != m or (m and sc != v): bad.append(f"{name} d{depth} {fen(st)} net {mv} {sc} ref {m} {v}")
    it = sorted(n for *_, n in N)
    return dict(net=name, depth=depth, shard=k, positions=len(sts), disagreements=len(bad), iter_sum=sum(it), iter_max=it[-1], iter_median=it[len(it) // 2], net_s=round(tn), s=round(time.time() - t)), bad

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("name"); a.add_argument("depth", type=int); a.add_argument("--jobs", type=int, default=6); a.add_argument("--shards", default="0-104")
    z = a.parse_args(); lo, hi = map(int, z.shards.split("-")); f = LOG / f"{z.name}_d{z.depth}.jsonl"
    done = {json.loads(l)["shard"] for l in f.read_text().splitlines()} if f.exists() else set()
    with ProcessPoolExecutor(z.jobs) as ex:
        for q in as_completed([ex.submit(shard, z.name, z.depth, k) for k in range(lo, hi + 1) if k not in done and (ROOT / "verify" / "data" / f"{k:03}.bin").exists()]):
            r, bad = q.result()
            with f.open("a") as h: h.write(json.dumps(r) + "\n")
            if bad:
                with (LOG / "disagreements.txt").open("a") as h: h.write("\n".join(bad) + "\n")
            print(r, flush=True)
