"""把 reports/matrix/metrics.json 渲染进 README 的标记块。"""
import json
from pathlib import Path

M = Path("reports/matrix/metrics.json")
R = Path("README.md")
START = "<!-- MATRIX:START -->"
END = "<!-- MATRIX:END -->"


def render(d):
    n = d["n"]
    lines = [START, "", f"n={n}，faster-whisper {d['model']}，{d['compute_type']}，beam={d['beam']}：", "",
             "| 条件 | WER | 替换 | 删除 | 插入 | AURC |", "|---|---|---|---|---|---|"]
    for r in d["rows"]:
        lines.append(f"| {r['cond']} | {r['wer']:.4f} | {r['sub']} | {r['del']} | {r['ins']} | {r['aurc']:.3f} |")
    lines += ["", END]
    return "\n".join(lines)


def main():
    d = json.loads(M.read_text(encoding="utf-8"))
    text = R.read_text(encoding="utf-8")
    i, j = text.index(START), text.index(END) + len(END)
    R.write_text(text[:i] + render(d) + text[j:], encoding="utf-8")
    print("readme updated")


if __name__ == "__main__":
    main()
