#!/usr/bin/env python
"""Write index.html for the Orion visualisation folder.

    python scripts/orion_index.py --dir /data/jupyter/orion_vis

Every image in the folder is listed newest-section-first, grouped by the
prefix before the first underscore (slide name). Descriptions come from a
small table; unknown files get their name as the caption.
"""

from __future__ import annotations

import argparse
import glob
import html
import os

DESC = {
    "he_preview": "H&E 全景缩略（1600 px）",
    "he_overview": "H&E 全景（金字塔第 4 层，3585×4902）",
    "_00_he_overview": "H&E 全景（inspect 生成）",
    "he_7170x9803": "H&E 更细一层（7170×9803）",
    "_01_cells": "全部细胞按 19 个 marker 的阳性/阴性着色（红=阳性），底图为 H&E",
    "_02_marker_density": "每个 marker 的阳性细胞密度（与 H&E 同布局）",
    "_03_mask": "细胞核 mask 覆盖范围（绿）叠在 H&E 上",
    "_03b_mask_window": "1024 px 原分辨率窗口：H&E 上的细胞核边界（红）",
    "_04_window": "1024 px 窗口：H&E、任意 marker 并集、细胞 mask、19 个 marker 各自的填充",
    "_channels": "两块 patch 各自的 19 通道目标",
    "patches": "训练 patch 抽样：H&E 与目标叠加",
}


def caption(path: str) -> str:
    stem = os.path.basename(path)
    for key, text in DESC.items():
        if key in stem:
            return text
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--title", default="Orion-CRC 数据浏览")
    args = ap.parse_args()

    d = args.dir
    imgs = sorted(
        p
        for ext in ("*.png", "*.jpg", "*.jpeg")
        for p in glob.glob(os.path.join(d, ext))
    )
    imgs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    rows = []
    for p in imgs:
        name = os.path.basename(p)
        cap = caption(p)
        rows.append(
            f'<figure><a href="{html.escape(name)}"><img src="{html.escape(name)}" '
            f'loading="lazy" alt="{html.escape(name)}"></a>'
            f"<figcaption><b>{html.escape(name)}</b>{'<br>' + html.escape(cap) if cap else ''}"
            f"</figcaption></figure>"
        )
    stats = sorted(glob.glob(os.path.join(d, "*_stats.csv")))
    stat_links = " · ".join(
        f'<a href="{html.escape(os.path.basename(s))}">{html.escape(os.path.basename(s))}</a>'
        for s in stats
    )
    readme = ""
    mp = os.path.join(d, "README.md")
    if os.path.exists(mp):
        readme = f'<p><a href="README.md">README.md</a>（指标说明与目标图构造方法）</p>'

    out = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(args.title)}</title>
<style>
:root {{ color-scheme: light dark; --fg:#1a1a1a; --bg:#fff; --muted:#666; }}
@media (prefers-color-scheme: dark) {{ :root {{ --fg:#e8e8e8; --bg:#111; --muted:#aaa; }} }}
body {{ margin:0 auto; max-width:1200px; padding:24px 16px 64px; background:var(--bg);
       color:var(--fg); font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,
       "Noto Sans SC",sans-serif; }}
h1 {{ font-size:22px; margin:0 0 4px; }}
p.note {{ color:var(--muted); margin:0 0 24px; }}
figure {{ margin:0 0 28px; border:1px solid rgba(128,128,128,.25); border-radius:10px;
          overflow:hidden; }}
figure img {{ display:block; width:100%; height:auto; background:#fff; }}
figcaption {{ padding:10px 12px; font-size:13px; color:var(--muted); }}
figcaption b {{ color:var(--fg); font-weight:600; }}
</style></head><body>
<h1>{html.escape(args.title)}</h1>
<p class="note">{readme}{('统计表：' + stat_links) if stat_links else ''}</p>
{''.join(rows)}
</body></html>"""
    out_path = os.path.join(d, "index.html")
    with open(out_path, "w") as f:
        f.write(out)
    print(f"wrote {out_path} ({len(imgs)} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
