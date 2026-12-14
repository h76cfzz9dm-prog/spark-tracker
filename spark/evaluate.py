#!/usr/bin/env python3
"""
火種の採点係

data/sparks.csv の各銘柄について、見つけた「後」の値動きを測る。
- 買い: 見つけた時刻より後に始まる、最初の取引日の始値
- 1日後: その日の終値 / 5日後: 5取引日目の終値
- 比べる相手: 同じタイミングでS&P500（SPY）を持った場合
- コスト: 往復0.2%を差し引く（小型株は実際にはもっと高いことがある）
結果は results/summary.md と results/scored.csv に出す。
"""
import datetime as dt
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
SPARKS = ROOT / "data" / "sparks.csv"
OUT = ROOT / "results"
NY = ZoneInfo("America/New_York")
COST = 0.002
HORIZONS = {"1日": 1, "5日": 5}


def entry_date(detected_utc):
    local = detected_utc.astimezone(NY)
    d = local.date()
    if (local.hour, local.minute) >= (9, 30):
        d += dt.timedelta(days=1)
    return pd.Timestamp(d)


def load_prices(tickers, start):
    data = yf.download(sorted(set(tickers) | {"SPY"}), start=start, auto_adjust=True,
                       progress=False, group_by="ticker", threads=True)
    out = {}
    for t in set(tickers) | {"SPY"}:
        try:
            d = data[t][["Open", "Close"]].dropna()
        except KeyError:
            continue
        d.index = pd.to_datetime(d.index).tz_localize(None)
        if len(d):
            out[t] = d
    return out


def ret(d, start, n):
    after = d[d.index >= start]
    if len(after) < n:
        return None
    return after.Close.iloc[n - 1] / after.Open.iloc[0] - 1


def tstat(x):
    x = pd.Series(x).dropna()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return x.mean() / x.std(ddof=1) * math.sqrt(len(x))


def main():
    OUT.mkdir(exist_ok=True)
    if not SPARKS.exists():
        (OUT / "summary.md").write_text("まだ火種の記録がありません。\n", encoding="utf-8")
        return
    sp = pd.read_csv(SPARKS)
    if sp.empty:
        (OUT / "summary.md").write_text("まだ火種の記録がありません。\n", encoding="utf-8")
        return
    sp["detected"] = pd.to_datetime(sp.detected_at_utc, utc=True)
    sp["entry"] = sp.detected.apply(lambda t: entry_date(t.to_pydatetime()))
    start = (sp.entry.min() - pd.Timedelta(days=5)).date().isoformat()
    px = load_prices(sp.ticker.unique().tolist(), start)
    rows = []
    for _, r in sp.iterrows():
        row = {"detected_at_utc": r.detected_at_utc, "ticker": r.ticker, "source": r.source,
               "entry_day": r.entry.date()}
        d, spy = px.get(r.ticker), px.get("SPY")
        for name, n in HORIZONS.items():
            a = ret(d, r.entry, n) if d is not None else None
            b = ret(spy, r.entry, n) if spy is not None else None
            row[f"ret_{name}"] = None if a is None else a - COST
            row[f"vsSPY_{name}"] = None if a is None or b is None else a - COST - b
        row["status"] = "株価なし" if d is None else ("採点待ち" if row["vsSPY_5日"] is None else "確定")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scored.csv", index=False, encoding="utf-8-sig")

    lines = [f"# 火種の採点（{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC）", "",
             f"記録した火種: {len(df)}件（確定 {int((df.status == '確定').sum())}件 / "
             f"採点待ち {int((df.status == '採点待ち').sum())}件 / 株価なし {int((df.status == '株価なし').sum())}件）", "",
             "| データ元 | 期間 | 件数 | S&P500に勝った割合 | S&P500との差（平均） | t値 |",
             "|---|---|---|---|---|---|"]
    for src, g in [("全体", df)] + list(df.groupby("source")):
        for name in HORIZONS:
            x = g[f"vsSPY_{name}"].dropna()
            if len(x) == 0:
                continue
            lines.append(f"| {src} | {name} | {len(x)} | {(x > 0).mean():.0%} | {x.mean():+.2%} | {tstat(x):+.2f} |")
    lines += ["", "目安: 件数100以上でt値が2〜3を超えれば「偶然ではなさそう」。それまでは判断しない。"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
