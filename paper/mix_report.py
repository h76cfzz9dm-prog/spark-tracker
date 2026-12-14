#!/usr/bin/env python3
"""3つを均等（利益の質・R1・金と株）：3つの仮想運用の週ごとの成績を平均する（新しい売買はしない）。
週の区切りは各仮想運用の記録どおり（株は月曜始値〜金曜終値、金と株は金曜終値〜金曜終値）。週の終わりの日でそろえる"""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
parts = {}
for name, f in [("利益の質", "accruals_results.csv"), ("R1", "r1_results.csv"), ("金と株", "gold_results.csv")]:
    p = HERE / f
    if p.exists():
        d = pd.read_csv(p)
        d["week_end"] = pd.to_datetime(d.week_end).dt.to_period("W-FRI").astype(str)
        parts[name] = d.set_index("week_end")[["port", "spy"]]
lines = ["# 3つを均等：仮想運用レポート", ""]
if len(parts) == 3:
    port = pd.concat({k: v.port for k, v in parts.items()}, axis=1).dropna()
    spy = pd.concat({k: v.spy for k, v in parts.items()}, axis=1).loc[port.index].mean(axis=1)
    mix = port.mean(axis=1)
    ex = mix - spy
    lines += [f"- 週数：{len(ex)}　勝った週：{(ex > 0).mean():.0%}　累計の差（毎週10万円）：{(ex * 100000).sum():+,.0f}円", "",
              "| 週 | 利益の質 | R1 | 金と株 | 3つを均等 | S&P500 | 差 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {w} | {port.at[w, '利益の質']:+.2%} | {port.at[w, 'R1']:+.2%} | {port.at[w, '金と株']:+.2%} | {mix[w]:+.2%} | {spy[w]:+.2%} | {ex[w]:+.2%} |"
              for w in port.index]
    pd.DataFrame({"mix": mix, "spy": spy, "excess": ex}).to_csv(HERE / "mix_results.csv")
else:
    lines.append("まだ3つそろった週がない。")
(HERE / "mix_report.md").write_text("\n".join(lines), encoding="utf-8")
