"""Fails if anything in this project could have trained the weights. Run from anywhere.

1. No file imports a training or optimisation library, or names an optimiser, a gradient or a fit call.
2. weights/build.py, the only source of weights, may import nothing but json, sys and pathlib, may not
   read files, use random numbers, or loop with `while` on a numeric condition.
3. Rebuilding from build.py gives byte-identical weight files and images."""
import ast, json, subprocess, sys, tempfile, shutil
from pathlib import Path
R = Path(__file__).resolve().parent.parent; bad = []
LIB = {"torch", "tensorflow", "keras", "jax", "flax", "optax", "sklearn", "scipy", "autograd", "tinygrad", "mxnet", "lightgbm", "xgboost", "optuna", "nevergrad", "cma"}
NAME = {"backward", "optim", "optimizer", "Adam", "AdamW", "SGD", "zero_grad", "requires_grad", "GradientTape", "value_and_grad", "loss_fn", "learning_rate", "curve_fit", "minimize", "lstsq", "fit"}
for f in sorted(R.rglob("*.py")):
    if f.name == Path(__file__).name: continue
    T = ast.parse(f.read_text(encoding="utf-8")); rel = f.relative_to(R).as_posix()
    for n in ast.walk(T):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        for m in mods:
            if m.split(".")[0] in LIB: bad.append(f"{rel}:{n.lineno} imports {m}")
            if rel == "weights/build.py" and m.split(".")[0] not in {"json", "sys", "pathlib"}: bad.append(f"{rel}:{n.lineno} may not import {m}")
        name = n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else None
        if name in NAME: bad.append(f"{rel}:{n.lineno} uses {name}")
        if rel == "weights/build.py":
            if isinstance(n, ast.While): bad.append(f"{rel}:{n.lineno} while loop")
            if name in {"open", "read_text", "read_bytes", "random", "eval", "exec", "__import__"}: bad.append(f"{rel}:{n.lineno} uses {name}")
with tempfile.TemporaryDirectory() as t:
    shutil.copytree(R / "weights", Path(t) / "weights", ignore=shutil.ignore_patterns("*.json", "*.png", "__pycache__")); shutil.copytree(R / "ref", Path(t) / "ref", ignore=shutil.ignore_patterns("__pycache__"))
    for a in (["build.py"], ["png.py", "encode"]): subprocess.run([sys.executable, str(Path(t) / "weights" / a[0]), *a[1:]], check=True, stdout=subprocess.DEVNULL)
    for f in sorted((R / "weights").glob("R*.*")):
        if (Path(t) / "weights" / f.name).read_bytes() != f.read_bytes(): bad.append(f"weights/{f.name} is not what build.py produces")
print("\n".join(bad) or "ok: every weight comes from weights/build.py; no training code found"); sys.exit(bool(bad))
