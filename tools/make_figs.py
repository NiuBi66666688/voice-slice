"""从 metrics.json 生成 README 用的图和表。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceslice.report import plot  # noqa: E402


def main(root="reports/full"):
    p = Path(root) / "metrics.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    fig_dir = Path(root)
    plot(fig_dir, d["wer"])

    rows = d["rows"]
    lines = [f"| 条件 | WER | 替换 | 删除 | 插入 |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['cond']} | {r['wer']:.4f} | {r['sub']} | {r['del']} | {r['ins']} |")
    out = fig_dir / "table.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nn={d['n']} device={d.get('device')}")


if __name__ == "__main__":
    main(*sys.argv[1:])
