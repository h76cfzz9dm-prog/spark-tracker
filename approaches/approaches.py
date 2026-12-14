#!/usr/bin/env python3
"""
4つのやり方を、同じ条件で過去10年分検証する（AIは使わない）

共通の条件:
- 対象は今のS&P500構成銘柄（生存バイアスあり。下げた株を買うやり方ほど甘く出る）
- 前日の終値までの情報で選び、次の取引日の始値で買ったことにする
- 1日後（その日の終値）と5日後（5取引日目の終値）で、同じタイミングのS&P500（SPY）と比べる
- 往復コスト0.2%を引く。パラメータは教科書的な値で固定し、結果を見て調整しない

A 逆張り           : 毎週、直近5日で最も下げた10銘柄
B モメンタム       : 毎週、過去12か月（直近1か月を除く）で最も上げた10銘柄
C 低ボラティリティ : 毎週、直近60日の値動きが最も小さい10銘柄
D 出来高を伴う急騰 : 1日で+4%以上、かつ出来高が過去50日平均の3倍以上 → 翌日の始値で買う（同じ銘柄は7日に1回）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])          # Open/Close/Volume.parquet のあるフォルダ
OUT = Path(sys.argv[2])          # 結果の出力先
COST, TOPN = 0.002, 10

O = pd.read_parquet(SRC / "Open.parquet")
C = pd.read_parquet(SRC / "Close.parquet")
V = pd.read_parquet(SRC / "Volume.parquet")
days = C.index
spyO, spyC = O["SPY"], C["SPY"]
stocks = [c for c in C.columns if c != "SPY"]
O, C, V = O[stocks], C[stocks], V[stocks]


def score(i, tk):
    """i日目の始値で買った場合の1日後・5日後のリターン（SPYとの差、コスト込み）"""
    e = O.iat[i, O.columns.get_loc(tk)]
    if not np.isfinite(e) or e <= 0:
        return None
    r = {}
    for name, n in [("1日", 1), ("5日", 5)]:
        j = i + n - 1
        if j >= len(days):
            r[f"ret_{name}"] = r[f"vsSPY_{name}"] = None
            continue
        x = C.iat[j, C.columns.get_loc(tk)]
        a = x / e - 1 - COST if np.isfinite(x) else None
        b = spyC.iat[j] / spyO.iat[i] - 1
        r[f"ret_{name}"], r[f"vsSPY_{name}"] = a, (None if a is None else a - b)
    return r


def record(rows, src, sig_i, tk, m=None, base=None):
    i = sig_i + 1
    if i >= len(days):
        return
    s = score(i, tk)
    if s is None:
        return
    rows.append(dict(detected_at_utc=days[sig_i].strftime("%Y-%m-%dT21:00:00+00:00"), ticker=tk, source=src,
                     entry_day=days[i].date(), mentions=m, mentions_24h_ago=base, **s,
                     status="確定" if s["vsSPY_5日"] is not None else "採点待ち"))


def weekly(src, rank_fn, ascending):
    rows = []
    iso = days.isocalendar()
    wk = (iso.year.astype("int64") * 100 + iso.week.astype("int64")).to_numpy()
    first = np.where(wk != np.r_[np.int64(-1), wk[:-1]])[0]  # 各週の最初の取引日
    for i in first:
        s = i - 1
        if s < 260:
            continue
        v = rank_fn(s).dropna()
        pick = v.nsmallest(TOPN) if ascending else v.nlargest(TOPN)
        for tk in pick.index:
            record(rows, src, s, tk)
    return rows


ret = C.pct_change()
vol60 = ret.rolling(60).std()
approaches = {
    "A_逆張り": weekly("A_逆張り", lambda s: C.iloc[s] / C.iloc[s - 5] - 1, True),
    "B_モメンタム": weekly("B_モメンタム", lambda s: C.iloc[s - 21] / C.iloc[s - 252] - 1, False),
    "C_低ボラティリティ": weekly("C_低ボラティリティ", lambda s: vol60.iloc[s], True),
}

# D：出来高を伴う急騰（発生のたび）
vavg = V.rolling(50).mean().shift(1)
hit = (ret >= 0.04) & (V >= 3 * vavg)
rows, last = [], {}
for s in range(260, len(days) - 1):
    for tk in hit.columns[hit.iloc[s].values]:
        if tk in last and s - last[tk] < 5:  # 7暦日 ≒ 5取引日
            continue
        last[tk] = s
        record(rows, "D_出来高を伴う急騰", s, tk, m=float(V.iat[s, V.columns.get_loc(tk)]),
               base=float(vavg.iat[s, vavg.columns.get_loc(tk)]))
approaches["D_出来高を伴う急騰"] = rows

for name, rows in approaches.items():
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df[["detected_at_utc", "ticker", "source", "mentions", "mentions_24h_ago"]].assign(rule=name).to_csv(
        d / "sparks.csv", index=False)
    df.drop(columns=["mentions", "mentions_24h_ago"]).to_csv(d / "scored.csv", index=False, encoding="utf-8-sig")
    print(name, len(df), f"5日後のSPYとの差 平均 {df['vsSPY_5日'].mean():+.3%}")
