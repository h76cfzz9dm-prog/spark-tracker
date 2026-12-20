#!/usr/bin/env python3
"""
E11 金と株の勢い（仮想運用、実際のお金は使わない）：毎月末に、S&P500（SPY）と金（GLD）のうち過去12か月で強い方を翌月持つ。
入れ替えは判断日の翌取引日の終値、片道0.1%。2026-12-14の終値から開始（11月末の判断を使う）。
python gold_paper.py   # 判断の記録と、週ごと（金曜終値〜金曜終値）の成績を作り直す
"""
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd, yfinance as yf
HERE = Path(__file__).resolve().parent
START = pd.Timestamp("2026-12-14")
import time
for _ in range(5):   # Yahoo が空で返すことがあるので、数回やり直す
    px = yf.download(["SPY", "GLD"], start="2025-01-01", auto_adjust=True, progress=False)["Close"].dropna(how="all").ffill().dropna()
    if len(px) > 300: break
    time.sleep(30)
if len(px) <= 300: raise SystemExit("SPY・GLD の株価が取れなかった")
r = px.pct_change()
s = pd.Series(px.index.to_period("M"), index=px.index)
me = px.index[(s != s.shift(-1)) & (px.index < px.index[-1])]          # 確定した月末だけ
m12 = px.loc[me] / px.shift(252).loc[me] - 1
dec = m12.dropna(how="any").idxmax(axis=1)
dec = dec[dec.index >= START - pd.offsets.MonthEnd(1) - pd.Timedelta(days=3)]
dec.rename("asset").to_frame().assign(decided_at=lambda x: x.index.date).to_csv(HERE / "gold_decisions.csv")
# 毎日の保有：判断日の翌取引日の終値で入れ替え（開始日は2026-12-14の終値で買う）
hold = pd.Series(index=px.index, dtype=object)
for d, a in dec.items():
    i = px.index.searchsorted(d) + 1
    eff = max(px.index[min(i, len(px.index) - 1)], START)
    hold[hold.index >= eff] = a
held = hold.shift(1)
port = pd.Series(0.0, index=px.index)
for a in ["SPY", "GLD"]:
    port += (held == a) * r[a].fillna(0)
port -= 0.001 * (hold != hold.shift(1)).astype(float) * hold.notna()
port, spy = port[px.index > START], r["SPY"][px.index > START]
wk = port.index.to_period("W-FRI")
res = pd.DataFrame({"port": (1 + port).groupby(wk).prod() - 1, "spy": (1 + spy).groupby(wk).prod() - 1})
res = res.loc[[p.end_time.normalize() <= px.index[-1] for p in res.index]] if len(res) else res  # 終わった週だけ
res["week_end"] = [str(p.end_time.date()) for p in res.index]
res["excess"] = res.port - res.spy
res.to_csv(HERE / "gold_results.csv", index=False)
now = hold.dropna().iloc[-1] if hold.notna().any() else "未定"
lines = ["# 金と株の勢い：仮想運用レポート", "", f"更新：{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC。今持っているもの：{now}", ""]
if len(res):
    lines += [f"- 週数：{len(res)}　累計の差（毎週10万円）：{(res.excess * 100000).sum():+,.0f}円", "",
              "| 週の終わり | 金と株 | S&P500 | 差 |", "| --- | --- | --- | --- |"]
    lines += [f"| {a.week_end} | {a.port:+.2%} | {a.spy:+.2%} | {a.excess:+.2%} |" for a in res.itertuples()]
(HERE / "gold_report.md").write_text("\n".join(lines), encoding="utf-8")
print("判断:", dec.to_dict(), "今:", now)
