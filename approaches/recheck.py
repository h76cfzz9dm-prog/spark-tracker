#!/usr/bin/env python3
"""
再検証：生存バイアスを減らし、Bの毎月入れ替え版も試す

- 各時点で選べるのは、その日までにS&P500に採用済みだった銘柄だけ（ウィキペディアの「採用日」）。
  後から指数に入る会社を、入る前に買ってしまうことを防ぐ。
  ※途中で外れた会社は株価データが取れないため入っていない（その分の偏りは残る）。
- A 逆張り（毎週）、B モメンタム（毎週）、B モメンタム（毎月）を同じ条件で比べる。
- どれも「10万円を常にそのやり方で運用した」とみなし、入れ替えごとのS&P500との差で比べる。往復コスト0.2%。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps
from bs4 import BeautifulSoup

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(sys.argv[1])
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "approaches" / "results" / "recheck"
OUT.mkdir(parents=True, exist_ok=True)
COST, TOPN, STAKE, SPLIT = 0.002, 10, 100_000, pd.Timestamp("2022-01-01")
for f in ["Noto Sans CJK JP", "IPAexGothic"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

# 採用日
h = json.load(open(ROOT / "approaches" / "data" / "sp500_page.json"))["parse"]["text"]
rows = []
for tr in BeautifulSoup(h, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:]:
    td = [c.get_text(" ", strip=True) for c in tr.find_all("td")]
    if len(td) >= 6:
        rows.append((td[0].replace(".", "-"), td[5][:10]))
added = pd.Series({s: pd.to_datetime(d, errors="coerce") for s, d in rows})

O = pd.read_parquet(SRC / "Open.parquet")
C = pd.read_parquet(SRC / "Close.parquet")
days = C.index
spyO, spyC = O["SPY"], C["SPY"]
stocks = [c for c in C.columns if c != "SPY" and c in added.index and pd.notna(added[c])]
O, C = O[stocks], C[stocks]
add_dates = added[stocks]
print("採用日が分かる銘柄", len(stocks))


def starts(freq):
    p = days.to_period(freq)
    return np.where(p != np.r_[[None], p[:-1]])[0]


def run(name, rank_fn, ascending, freq):
    st = starts(freq)
    out = []
    for k, i in enumerate(st):
        s = i - 1
        if s < 260 or k + 1 >= len(st) + 1:
            continue
        j = (st[k + 1] - 1) if k + 1 < len(st) else len(days) - 1  # 次の入れ替えの前日まで持つ
        if j <= i:
            continue
        elig = add_dates[add_dates <= days[s]].index
        v = rank_fn(s)[elig].dropna()
        pick = v.nsmallest(TOPN) if ascending else v.nlargest(TOPN)
        r = (C.iloc[j][pick.index] / O.iloc[i][pick.index] - 1 - COST).mean()
        b = spyC.iat[j] / spyO.iat[i] - 1
        out.append(dict(start=days[i], end=days[j], ex=r - b, picks=",".join(pick.index)))
    d = pd.DataFrame(out).set_index("start")
    d.to_csv(OUT / f"{name}.csv", encoding="utf-8-sig")
    return d


def summary(name, d, per_year):
    x = d.ex.values
    t, p = sps.ttest_1samp(x, 0)
    rng = np.random.default_rng(0)
    lo, hi = np.percentile(rng.choice(x, (4000, len(x))).mean(axis=1), [2.5, 97.5])
    cum = (d.ex * STAKE).cumsum()
    dd = (cum - np.maximum.accumulate(np.r_[0, cum.values])[1:]).min()
    e, l = d[d.index < SPLIT].ex, d[d.index >= SPLIT].ex
    return dict(name=name, n=len(x), win=(x > 0).mean(), mean=x.mean(), median=np.median(x), t=t, p=p, lo=lo, hi=hi,
                per_year=x.mean() * per_year, total=cum.iloc[-1], maxdd=dd, early_y=e.mean() * per_year,
                late_y=l.mean() * per_year, late_p=sps.ttest_1samp(l, 0).pvalue), cum


mom = lambda s: C.iloc[s - 21] / C.iloc[s - 252] - 1
rev = lambda s: C.iloc[s] / C.iloc[s - 5] - 1
res, curves = [], {}
for name, fn, asc, freq, py in [("A_逆張り_毎週", rev, True, "W-SUN", 52), ("B_モメンタム_毎週", mom, False, "W-SUN", 52),
                                ("B_モメンタム_毎月", mom, False, "M", 12)]:
    d = run(name, fn, asc, freq)
    s, cum = summary(name, d, py)
    res.append(s)
    curves[name] = cum
df = pd.DataFrame(res)
df.to_csv(OUT / "recheck_summary.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 4.4))
for (name, c), col in zip(curves.items(), ["#4C78A8", "#F58518", "#E45756"]):
    ax.plot(c.index, c.values / 10_000, label=name, color=col, lw=1.6)
ax.axhline(0, color="black", lw=1)
ax.axvline(SPLIT, color="gray", ls=":", lw=1)
ax.set_ylabel("S&P500との差の累計（万円）")
ax.set_title("再検証：10万円を常に運用した場合のS&P500との差（採用前の銘柄を除外、コスト込み）")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "recheck_equity.png", dpi=120)
