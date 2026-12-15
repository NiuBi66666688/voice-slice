"""把 metrics.json 注入 docs/index.html 的 const D = {...}，生成可发布的 demo。"""
import json
import re
import sys
from pathlib import Path


def main(src="reports/full/metrics.json", page="docs/index.html"):
    d = json.loads(Path(src).read_text(encoding="utf-8"))
    data = {
        "n": d.get("n"),
        "device": d.get("device"),
        "wer": d["wer"],
        "rows": [{"cond": r["cond"], "sub": r["sub"], "del": r["del"], "ins": r["ins"]}
                 for r in d["rows"]],
    }
    html = Path(page).read_text(encoding="utf-8")
    html = re.sub(r"const D = \{.*?\};", "const D = " + json.dumps(data, ensure_ascii=False) + ";",
                  html, count=1, flags=re.S)
    Path(page).write_text(html, encoding="utf-8")
    print("injected", len(data["wer"]), "conditions ->", page)


if __name__ == "__main__":
    main(*sys.argv[1:])
