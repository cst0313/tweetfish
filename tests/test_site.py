import json, re
from pathlib import Path
R = Path(__file__).parent.parent; PAGE = (R / "site/index.html").read_text(encoding="utf-8"); SRC = (R / "engine/engine.c").read_text()

def test_page_shows_the_real_source():
    parts = json.loads("[" + re.search(r"const PARTS=\[(.*?)\];\nconst", PAGE, re.S)[1] + "]")
    assert "".join(p[0] for p in parts) == SRC

def test_page_states_the_real_length():
    assert {int(n) for n in re.findall(r"(\d{3}) characters", PAGE.split("<body>")[1])} == {len(SRC)}

def test_data_files():
    for f in ("wins", "golf"): assert isinstance(json.loads((R / f"site/data/{f}.json").read_text()), list)
