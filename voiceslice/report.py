"""出报告：JSON + Markdown + 曲线图。"""
from __future__ import annotations
import json
from pathlib import Path


def write_json(out: Path, data: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "metrics.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def write_markdown(out: Path, data: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "report.md"
    rows = data.get("rows")
    lines = [f"# {data['exp']}", "",
             f"- model: {data.get('model')}",
             f"- n: {data.get('n')}",
             f"- beam: {data.get('beam')}  vad: {data.get('vad')}",
             f"- latency p50/p95: {data.get('lat_p50_s')}s / {data.get('lat_p95_s')}s", ""]
    if rows:
        lines += ["| 条件 | WER | 替换 | 删除 | 插入 | AURC |", "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['cond']} | {r['wer']:.4f} | {r['sub']} | {r['del']} | "
                         f"{r['ins']} | {r.get('aurc', 0):.3f} |")
    else:
        lines += ["| 条件 | WER |", "|---|---|"]
        for k, v in data["wer"].items():
            lines.append(f"| {k} | {v:.4f} |")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def plot(out: Path, wer_map: dict) -> Path | None:
    """横轴按条件顺序，标签取自条件名，任何数量的条件都能画。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    out.mkdir(parents=True, exist_ok=True)
    conds = list(wer_map.keys())
    ys = [wer_map[c] * 100 for c in conds]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=150)
    ax.bar(range(len(conds)), ys, color="#c0392b", alpha=0.85)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("WER (%)")
    ax.set_title("WER by degradation condition")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(ys):
        ax.text(i, v + 0.6, f"{v:.0f}", ha="center", fontsize=7)
    p = out / "wer_curve.png"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p
