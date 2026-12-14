#!/usr/bin/env python3
"""
過去10年の「注目の火種」検証（ウィキペディアの閲覧数を、SNSの言及回数の代わりに使う）

火種の条件（固定、調整なし）:
- ある日の閲覧数が、それまでの28日間の中央値の3倍以上
- その日の閲覧数が1,000回以上（小さすぎる記事の偶然を除く）
- 同じ銘柄は7日に1回だけ
売買: 閲覧数の1日分が確定した後（米国時間の夕方）なので、翌取引日の始値で買ったことにする。
採点: 1日後・5日後の終値で、S&P500（SPY）を同じタイミングで持った場合と比べ、往復0.2%を引く。
注意: 銘柄は「今の」S&P500構成銘柄（途中で外れた会社が入っていない＝生存バイアスで成績は甘めに出る）。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DATA = Path(sys.argv[1])
OUTR = Path(sys.argv[2])
MULT, MIN_VIEWS, LOOKBACK, DEDUPE, COST = 3.0, 1000, 28, 7, 0.002


def main():
    sp = pd.read_csv(DATA / "sp500.csv")
    views = json.loads((DATA / "views.json").read_text())
    rows = []
    for sym, v in views.items():
        s = pd.Series(v, dtype=float)
        s.index = pd.to_datetime(s.index, format="%Y%m%d")
        s = s.asfreq("D")
        base = s.shift(1).rolling(LOOKBACK, min_periods=20).median()
        hit = s[(s >= MULT * base) & (s >= MIN_VIEWS)].dropna()
        last = None
        for d, val in hit.items():
            if last is not None and (d - last).days < DEDUPE:
                continue
            last = d
            rows.append(dict(detected_at_utc=(d + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00+00:00"),
                             ticker=sym, source="wikipedia", mentions=int(val), mentions_24h_ago=int(base[d]),
                             rule="wiki_v1", day=d))
    sparks = pd.DataFrame(rows).sort_values("detected_at_utc")
    print("火種", len(sparks))

    yt = {s: s.replace(".", "-") for s in sparks.ticker.unique()}
    px = yf.download(sorted(set(yt.values()) | {"SPY"}), start="2016-01-01", auto_adjust=True,
                     progress=False, group_by="ticker", threads=True)

    def series(t):
        try:
            d = px[t][["Open", "Close"]].dropna()
        except KeyError:
            return None
        d.index = pd.to_datetime(d.index).tz_localize(None)
        return d if len(d) else None

    spy = series("SPY")
    cache = {}
    out = []
    for _, r in sparks.iterrows():
        t = yt[r.ticker]
        if t not in cache:
            cache[t] = series(t)
        d = cache[t]
        row = dict(detected_at_utc=r.detected_at_utc, ticker=r.ticker, source=r.source, entry_day=None,
                   ret_1日=None, vsSPY_1日=None, ret_5日=None, vsSPY_5日=None, status="株価なし")
        if d is not None:
            after, safter = d[d.index > r.day], spy[spy.index > r.day]
            if len(after):
                row["entry_day"] = after.index[0].date()
                for name, n in [("1日", 1), ("5日", 5)]:
                    if len(after) >= n and len(safter) >= n:
                        a = after.Close.iloc[n - 1] / after.Open.iloc[0] - 1
                        b = safter.Close.iloc[n - 1] / safter.Open.iloc[0] - 1
                        row[f"ret_{name}"], row[f"vsSPY_{name}"] = a - COST, a - COST - b
                row["status"] = "確定" if row["vsSPY_5日"] is not None else "採点待ち"
        out.append(row)
    DATA.mkdir(parents=True, exist_ok=True)
    OUTR.mkdir(parents=True, exist_ok=True)
    sparks.drop(columns="day").to_csv(DATA / "sparks.csv", index=False)
    pd.DataFrame(out).to_csv(OUTR / "scored.csv", index=False, encoding="utf-8-sig")
    print("確定", sum(o["status"] == "確定" for o in out))


if __name__ == "__main__":
    main()
