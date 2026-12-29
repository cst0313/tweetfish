"""Check a shorter engine:  python tools/check_golf.py entry.c [--codes P,N,B,R,Q,K,PAWN2]
It must be shorter than engine/engine.c, build with host.c, and score at least 45% over 100 games."""
import argparse, json, re, subprocess, sys, tempfile
from pathlib import Path
R = Path(__file__).resolve().parent.parent; a = argparse.ArgumentParser(); a.add_argument("entry"); a.add_argument("--codes"); a.add_argument("--games", default="100"); z = a.parse_args()
src, cur = Path(z.entry).read_text(encoding="utf-8").strip("\r\n"), (R / "engine/engine.c").read_text()
if not src.isascii(): sys.exit("not plain ASCII")
print(len(src), "characters; current", len(cur))
if len(src) >= len(cur): sys.exit("not shorter")
if re.search(r"#|\b(system|exec\w*|popen|fork|open|socket)\b", src): sys.exit("uses the preprocessor or the operating system: needs a human look")
with tempfile.TemporaryDirectory() as t:
    t = Path(t); (t / "engine.c").write_text(src); h = (R / "engine/host.c").read_text()
    if z.codes: it = iter(z.codes.split(",")); h = re.sub(r"(case '\w': return )\d+", lambda m: m[1] + str(int(next(it))), h); h = re.sub(r"(#define PAWN2 )\d+", lambda m: m[1] + str(int(next(it))), h)
    (t / "host.c").write_text(h); ext = ".exe" if sys.platform == "win32" else ""
    for d, o in ((t, t / f"new{ext}"), (R / "engine", t / f"old{ext}")): subprocess.run(["gcc", "-std=gnu89", "-w", "-O3", "-march=native", "-fwrapv", str(d / "host.c"), "-o", str(o)] + ([] if ext else ["-pthread"]), check=True)
    out = subprocess.run([sys.executable, str(R / "bench/match.py"), "--a", str(t / f"new{ext}"), "--b", str(t / f"old{ext}"), "--ms", "50", "--games", z.games], capture_output=True, text=True).stdout.strip().split("\n")[-1]
    r = json.loads(out); print(out); print("ACCEPTED" if r["score"] >= .45 else "REJECTED: too weak")
