"""Runs the 280-character source, verbatim. There is no other engine in this package."""
import hashlib, os, subprocess, sys
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "engine"
SOURCE = DIR / "engine.c"

class Engine:
    def __init__(self, ms=2000):
        text = SOURCE.read_text(encoding="utf-8")
        if len(text) > 280: raise RuntimeError(f"engine.c is {len(text)} characters")
        self.chars, self.sha, self.ms = len(text), hashlib.sha256(text.encode()).hexdigest(), ms
        # the binary is named after the source it was built from, so a stale build can never be used
        host = (DIR / "host.c").read_bytes()
        tag = hashlib.sha256(text.encode() + host).hexdigest()[:12]
        self.exe = DIR / f"engine-{tag}{'.exe' if os.name == 'nt' else ''}"
        if not self.exe.exists():
            cmd = ["gcc", "-std=gnu89", "-w", "-O3", "-march=native", "-fwrapv", str(DIR / "host.c"), "-o", str(self.exe)]
            subprocess.run(cmd + ([] if os.name == "nt" else ["-pthread"]), check=True)

    def play(self, fen):
        """-> dict(move, depth, score). The move is returned exactly as the engine chose it, legal or not."""
        out = subprocess.run([str(self.exe), fen, str(self.ms)], capture_output=True, text=True, timeout=self.ms / 1000 * 10 + 30, check=True).stdout.split()
        return dict(move=out[out.index("bestmove") + 1], depth=int(out[out.index("depth") + 1]), score=int(out[out.index("cp") + 1]))

if __name__ == "__main__":
    print(Engine().play(sys.argv[1]))
