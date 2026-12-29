"""Compile a weight file to C. Purely mechanical: it reads weights, never chess rules.

Two exact optimisations: (1) dims that provably hold the same value on all 64 tokens are stored once;
(2) a neuron whose largest possible pre-activation is <= 0 is skipped. BOUNDS are the ranges used for (2);
check_dense.py compares the full state with the dense forward pass after every iteration.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).parent.parent

def bounds(name, kind):
    if name in ("f", "r"): return 0, 7
    if name == "t": return 0, 6
    if kind == "frame": return (0, 60000) if name in ("fr_a", "fr_b") else (0, 20479) if name == "fr_best" else (0, 64)
    if name in ("fp", "fn", "rp", "rn", "cen"): return 0, 14
    if name in ("dp", "dn", "ap", "an"): return 0, 14
    if name[:2] in ("s_", "b_"): return 0, 8
    if name == "v": return -1000, 1000
    if name == "c": return 0, 64
    if name == "past": return 0, 64
    return 0, 1

def compile_net(path):
    j = json.loads(Path(path).read_text()); names, kind = j["dims"], j["kind"]; n = len(names)
    local = {i for i, k in enumerate(kind) if k == "board" or k == "frame" or names[i] in ("f", "r")}
    while True:
        new = {o for b in j["blocks"] for _, i, out in b["mlp"] if any(x in local for x, _ in i) for o, _ in out} - local
        if not new: break
        local |= new
    ref = lambda i, x="i": f"L[{li[i]}][{x}]" if i in local else f"g[{i}]"
    li = {d: k for k, d in enumerate(sorted(local))}
    num = lambda w: f"{float(w)!r}f"
    o = ["#include <string.h>", f"enum {{ND={n}, NL={len(local)}}};", "typedef struct { float g[ND]; _Alignas(32) float L[NL][64]; } State;",
         "#define RELU(x) ((x) > 0 ? (x) : 0)", "#define FOR for (int i = 0; i < 64; i++)", "void step(State *restrict S) {", " float *restrict g = S->g; float (*restrict L)[64] = S->L;"]
    for bi, b in enumerate(j["blocks"]):
        o.append(f" /* {b['name']} */")
        if b["heads"]:
            o.append(" {"); post = []
            for hi, h in enumerate(b["heads"]):
                ks = [(d, w) for d, w in h["key"]]; vals = {}
                for s, t, w in h["copy"]: vals.setdefault(t, []).append((s, w))
                if any(s in local for s, *_ in h["copy"]):
                    o.append(f"  _Alignas(32) float k{hi}[64]; FOR k{hi}[i] = {' + '.join(num(w) + '*' + ref(d) for d, w in ks) or '0'};")
                    o.append(f"  float m{hi} = k{hi}[0]; FOR m{hi} = k{hi}[i] > m{hi} ? k{hi}[i] : m{hi}; int c{hi} = 0, x{hi} = 0; FOR {{ int e = k{hi}[i] == m{hi}; c{hi} += e; x{hi} = e ? i : x{hi}; }}")
                for t, sw in vals.items():
                    e = []
                    for s, w in sw:
                        if s in local:
                            v = f"v{hi}_{t}_{s}"; o.append(f"  float {v}; if (c{hi} == 1) {v} = {ref(s, f'x{hi}')}; else {{ {v} = 0; FOR {v} += k{hi}[i] == m{hi} ? {ref(s)} : 0; {v} /= c{hi}; }}"); e.append(f"{num(w)}*{v}")
                        else: e.append(f"{num(w)}*{ref(s)}")
                    post.append(f"  g[{t}] += {' + '.join(e)};" if t not in local else f"  {{ float q = {' + '.join(e)}; FOR L[{li[t]}][i] += q; }}")
            o += post; o.append(" }")
        read = {x for _, i, _ in b["mlp"] for x, _ in i}; written = {x for *_, u in b["mlp"] for x, _ in u}
        buf = sorted(written); o.append(" {"); 
        for d in buf: o.append(f"  _Alignas(32) float D{d}[64]; int u{d} = 0;" if d in local else f"  float D{d} = 0;")
        for c, inp, out in b["mlp"]:
            G = [num(c)] + [f"{num(w)}*{ref(d)}" for d, w in inp if d not in local]; Lc = [(d, w) for d, w in inp if d in local]
            o.append(f"  {{ float q = {' + '.join(G)};")
            if not Lc:
                o.append("   if (q > 0) {" + " ".join(f"D{d} += {num(w)}*q;" if d not in local else f"if (!u{d}) {{ u{d} = 1; memset(D{d}, 0, sizeof D{d}); }} FOR D{d}[i] += {num(w)}*q;" for d, w in out) + "} }")
            else:
                hi = sum(max(w * bounds(names[d], kind[d])[0], w * bounds(names[d], kind[d])[1]) for d, w in Lc)
                body = " ".join(f"if (!u{d}) {{ u{d} = 1; memset(D{d}, 0, sizeof D{d}); }}" for d, _ in out)
                o.append(f"   if (q + {num(hi)} > 0) {{ {body} FOR {{ float h = q + {' + '.join(num(w) + '*' + ref(d) for d, w in Lc)}; h = RELU(h); " + " ".join(f"D{d}[i] += {num(w)}*h;" for d, w in out) + " } } }")
        for d in buf: o.append(f"  if (u{d}) FOR L[{li[d]}][i] += D{d}[i];" if d in local else f"  g[{d}] += D{d};")
        o.append(" }")
    o.append("}")
    D = {nm: i for i, nm in enumerate(names)}
    # state <-> dense, and the encoder/decoder (the only place that knows what the inputs mean)
    o.append("void to_dense(const State *S, float *X) { for (int t = 0; t < 64; t++) {" + "".join(f"X[t*ND+{d}] = {('S->L[%d][t]' % li[d]) if d in local else 'S->g[%d]' % d};" for d in range(n)) + "} }")
    o.append("void from_dense(State *S, const float *X) {" + "".join(f"for (int t = 0; t < 64; t++) S->L[{li[d]}][t] = X[t*ND+{d}];" if d in local else f"S->g[{d}] = X[{d}];" for d in range(n)) + "}")
    sets = {"SEL": "1", "F": "64", "T": "64", "b": "60000", "one": "1", "dep": "depth", "wh": "p[64]", "ep": "p[69]", "rk": "p[64]?p[65]:p[67]", "rq": "p[64]?p[66]:p[68]", "ok": "p[64]?p[67]:p[65]", "oq": "p[64]?p[68]:p[66]"}
    o.append("/* p: 64 signed piece codes, white-to-move, castling K Q k q, en-passant square */\nvoid encode(State *S, const signed char *p, int depth) { memset(S, 0, sizeof *S);" + "".join(f" S->g[{D[k]}] = {v};" for k, v in sets.items() if k in D) +
             f" FOR {{ int c = p[64] ? p[i] : -p[i]; S->L[{li[D['f']]}][i] = i % 8; S->L[{li[D['r']]}][i] = i / 8; S->L[{li[D['t']]}][i] = c < 0 ? -c : c; S->L[{li[D['own']]}][i] = c > 0; S->L[{li[D['opp']]}][i] = c < 0; }} }}")
    o.append(f"int halted(const State *S) {{ return S->g[{D['HLT']}] > 0; }}\nint best(const State *S) {{ return S->g[{D['a']}] > 0 ? (int)S->g[{D['best']}] : -1; }}\nint score(const State *S) {{ return (int)S->g[{D['a']}] - 30000; }}")
    return "\n".join(o) + "\n"

MAIN = r"""
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <io.h>
#endif
/* stdin: 70-byte positions. stdout: int32 best, score, iterations per position. */
int main(int c, char **v) {
    int depth = atoi(v[1]); long limit = c > 2 ? atol(v[2]) : 50000000; signed char p[70]; State S;
#ifdef _WIN32
    _setmode(0, 0x8000); _setmode(1, 0x8000);
#endif
    while (fread(p, 1, 70, stdin) == 70) {
        long n = 0; encode(&S, p, depth);
        while (!halted(&S) && n < limit) step(&S), n++;
        int r[3] = {halted(&S) ? best(&S) : -2, score(&S), (int)n}; fwrite(r, 4, 3, stdout);
    }
    return 0;
}
"""
if __name__ == "__main__":
    import subprocess
    out = ROOT / "verify" / "bin"; out.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["R1_KQK", "R2_KRK", "R3_pawnless", "R4_full", "R5_loopfish"]:
        src = out / f"{name}.c"; src.write_text(compile_net(ROOT / "weights" / f"{name}.json") + MAIN)
        subprocess.run(["gcc", "-O3", "-march=native", "-w", str(src), "-o", str(out / f"{name}.exe")], check=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-w", "-shared", "-Dmain=unused", str(src), "-o", str(out / f"{name}.dll")], check=True)
        print("built", name)
