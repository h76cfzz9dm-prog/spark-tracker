#!/usr/bin/env python3
"""
やり方の比較表と比較グラフを作る

同じ週に選んだ銘柄どうしは値動きが似るので、1銘柄ずつ数えるとp値が甘くなる。
そこで「毎週10万円を、その週に選んだ銘柄に均等に入れた」とみなし、週ごとの成績（S&P500との差）で比べる。
その週に選ぶ銘柄がなければ、その週は何もしない（0円）。
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sps

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "approaches" / "results"
STAKE = 100_000
SPLIT = pd.Timestamp("2022-01-01")
SOURCES = {
    "A_逆張り": OUT / "A_逆張り" / "scored.csv",
    "B_モメンタム": OUT / "B_モメンタム" / "scored.csv",
    "C_低ボラティリティ": OUT / "C_低ボラティリティ" / "scored.csv",
    "D_出来高を伴う急騰": OUT / "D_出来高を伴う急騰" / "scored.csv",
    "参考_ウィキペディア急増": ROOT / "backtest" / "results" / "scored.csv",
}
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#9D9D9D"]
for f in ["Noto Sans CJK JP", "IPAexGothic"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False


def weekly(path):
    d = pd.read_csv(path).dropna(subset=["vsSPY_5日"])
    d["entry"] = pd.to_datetime(d.entry_day)
    d["wk"] = d.entry.dt.to_period("W-SUN").dt.start_time
    w = d.groupby("wk").agg(ex5=("vsSPY_5日", "mean"), ex1=("vsSPY_1日", "mean"), n=("ticker", "count"))
    return w, len(d)


def boot_ci(x):
    rng = np.random.default_rng(0)
    m = rng.choice(x, (4000, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def main():
    allweeks = pd.date_range("2016-01-04", "2026-12-07", freq="W-MON")
    rows, curves = [], {}
    for name, path in SOURCES.items():
        w, npick = weekly(path)
        x = w.ex5.values
        t, p = sps.ttest_1samp(x, 0)
        lo, hi = boot_ci(x)
        pnl = (w.ex5 * STAKE).reindex(allweeks, fill_value=0.0).cumsum()
        dd = (pnl - np.maximum.accumulate(np.r_[0, pnl.values])[1:]).min()
        early, late = w[w.index < SPLIT].ex5, w[w.index >= SPLIT].ex5
        rows.append(dict(name=name, picks=npick, weeks=len(w), win=(x > 0).mean(), mean=x.mean(),
                         median=np.median(x), t=t, p=p, lo=lo, hi=hi, total=pnl.iloc[-1], maxdd=dd,
                         early=early.mean(), late=late.mean(), late_p=sps.ttest_1samp(late, 0).pvalue,
                         ex1=w.ex1.mean(), ex1_p=sps.ttest_1samp(w.ex1.dropna(), 0).pvalue))
        curves[name] = pnl
    df = pd.DataFrame(rows)
    # ホルム法：5つ比べている分を補正
    order = df.p.sort_values().index
    run, adj = 0.0, {}
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * df.p[i]))
        adj[i] = run
    df["p_adj"] = pd.Series(adj)
    df.to_csv(OUT / "compare.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for (name, c), col in zip(curves.items(), COLORS):
        ax.plot(c.index, c.values / 10_000, label=name, color=col, lw=1.6 if not name.startswith("参考") else 1.0,
                ls="-" if not name.startswith("参考") else "--")
    ax.axhline(0, color="black", lw=1)
    ax.axvline(SPLIT, color="gray", ls=":", lw=1)
    ax.set_ylabel("S&P500との差の累計（万円）")
    ax.set_title("毎週10万円を各やり方で運用した場合の、S&P500との差の累計（コスト込み）")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "compare_equity.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    xs = np.arange(len(df))
    ax.bar(xs - 0.2, df.early * 100, 0.4, label="2016〜2021年", color="#9ecae1")
    ax.bar(xs + 0.2, df.late * 100, 0.4, label="2022年〜", color="#3182bd")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(xs, df.name, fontsize=8)
    ax.set_ylabel("1週あたりのS&P500との差（%）")
    ax.set_title("前半と後半の比較（後半でも効いているか）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "compare_period.png", dpi=120)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(df[["name", "picks", "weeks", "win", "mean", "median", "t", "p", "p_adj", "lo", "hi", "total", "maxdd",
              "early", "late", "late_p", "ex1", "ex1_p"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
