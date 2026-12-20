#!/usr/bin/env python3
"""12か月で最も弱い10銘柄（12か月の勢いの裏）の仮想運用。実際のお金は使わない。
毎週：S&P500の構成銘柄（車関連は除く）で、12か月（直近1か月を除く）のリターンが最も低い10銘柄を等金額。採点は利益の質と同じ
python loser_paper.py score|pick|report"""
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, str(Path(__file__).resolve().parent))
import accruals_paper as A
HERE = Path(__file__).resolve().parent
A.PICKS, A.RES = HERE / "loser_picks.csv", HERE / "loser_results.csv"


def pick():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    univ = A.constituents()
    import time
    for _ in range(5):
        C = yf.download(univ, period="2y", auto_adjust=True, progress=False)["Close"].dropna(how="all").ffill()
        if len(C) > 260: break
        time.sleep(30)
    if len(C) <= 260: raise SystemExit("株価が取れなかった")
    m = (C.iloc[-22] / C.iloc[-253] - 1).dropna()
    top = m.nsmallest(10)
    pd.DataFrame({"recorded_at_utc": now, "ticker": top.index, "mom_12m": top.values}).to_csv(
        A.PICKS, mode="a", header=not A.PICKS.exists(), index=False)
    print(top.round(3).to_dict())


def report():
    lines = ["# 12か月で最も弱い株：仮想運用レポート", "", f"更新：{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", ""]
    if A.RES.exists():
        r = pd.read_csv(A.RES)
        ex = r.excess
        lines += [f"- 週数：{len(r)}　勝った週：{(ex > 0).mean():.0%}　累計の差（毎週10万円）：{(ex * 100000).sum():+,.0f}円", "",
                  "| 週 | 10銘柄 | S&P500 | 差 |", "| --- | --- | --- | --- |"]
        lines += [f"| {a.week_start}〜{a.week_end} | {a.port:+.2%} | {a.spy:+.2%} | {a.excess:+.2%} |" for a in r.itertuples()]
    if A.PICKS.exists():
        p = pd.read_csv(A.PICKS)
        lines += ["", "今週の10銘柄：" + ", ".join(p[p.recorded_at_utc == p.recorded_at_utc.max()].ticker)]
    (HERE / "loser_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    {"pick": pick, "score": A.score, "report": report}[sys.argv[1]]()
