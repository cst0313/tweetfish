"""web/template.html + weights/R4_full.png -> web/index.html (one file, no network access, works from file://)"""
import base64, json, sys
from pathlib import Path
R = Path(__file__).parent.parent; sys.path.insert(0, str(R / "weights")); import png
t = (R / "web/template.html").read_text(encoding="utf-8")
t = t.replace("__PNG__", base64.b64encode((R / "weights/R4_full.png").read_bytes()).decode()).replace("__INV__", str(png.INV)).replace("__IO__", json.dumps(png.IO))
(R / "web/index.html").write_text(t, encoding="utf-8", newline="\n"); print("web/index.html", len(t), "bytes")
