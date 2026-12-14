"""短期売買のルール探し（結果を見る前に決めた候補と手順）
市場：S&P500（SPY、配当込み）と日経平均（^N225）。終値で判断し、翌日の始値で売買。片道コスト SPY 0.03%、日経 0.05%
探索：1994〜2015年、確認：2016年〜。日ごとの成績を、同じ日の市場（持ちっぱなし）に回帰したアルファで評価
選び方：アルファ>0、t値≧2、3期間（1994〜2000、2001〜2008、2009〜2015）中2つ以上でアルファ>0。t値の上位3つを確認（ホルム法）
"""
import sys, json
import numpy as np, pandas as pd, scipy.stats as sps, yfinance as yf
MODE = sys.argv[1]
raw = {t: yf.download(t, start="1993-01-01", end="2026-12-12", auto_adjust=True, progress=False) for t in ["SPY", "^N225", "^VIX"]}
for t in raw:
    raw[t].columns = raw[t].columns.get_level_values(0)
COST = {"SPY": 0.0003, "^N225": 0.0005}


def rsi(c, n):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + up / dn)


def hold_until(entry, exit_):
    """entry/exit は終値で判断した真偽。持ち状態を作る（入ったら exit が真になるまで持つ）"""
    pos, on = np.zeros(len(entry)), False
    for i in range(len(entry)):
        if not on and entry.iat[i]:
            on = True
        elif on and exit_.iat[i]:
            on = False
        pos[i] = on
    return pd.Series(pos, index=entry.index)


def hold_n(entry, n):
    pos = np.zeros(len(entry)); k = 0
    for i in range(len(entry)):
        if entry.iat[i]:
            k = n
        pos[i] = k > 0
        k = max(k - 1, 0)
    return pd.Series(pos, index=entry.index)


def rules(t):
    d = raw[t].dropna()
    O, H, L, C = d.Open, d.High, d.Low, d.Close
    r2, ma200, ma5 = rsi(C, 2), C.rolling(200).mean(), C.rolling(5).mean()
    up = C > ma200
    bb_lo, bb_mid = C.rolling(20).mean() - 2 * C.rolling(20).std(), C.rolling(20).mean()
    ibs = (C - L) / (H - L).replace(0, np.nan)
    down3 = (C < C.shift(1)) & (C.shift(1) < C.shift(2)) & (C.shift(2) < C.shift(3))
    R = {
        "01 RSI2<10かつ200日平均より上→5日平均を超えたら売り": hold_until(up & (r2 < 10), C > ma5),
        "02 RSI2<5（条件なし）→5日平均を超えたら売り": hold_until(r2 < 5, C > ma5),
        "03 3日続けて下げたら買い→上げた日に売り": hold_until(down3, C > C.shift(1)),
        "04 10日の安値で買い→5日持つ": hold_n(C <= C.rolling(10).min(), 5),
        "05 ボリンジャー下限で買い→20日平均で売り": hold_until(C < bb_lo, C > bb_mid),
        "06 7日の安値かつ200日平均より上で買い→7日の高値で売り": hold_until((C <= C.rolling(7).min()) & up, C >= C.rolling(7).max()),
        "07 終値がその日の安値近く（IBS<0.2）なら1日持つ": hold_n(ibs < 0.2, 1),
        "08 RSI2<10→2日持つ": hold_n(r2 < 10, 2),
        "09 2日続けて下げ、200日平均より上なら3日持つ": hold_n((C < C.shift(1)) & (C.shift(1) < C.shift(2)) & up, 3),
        "10 20日の高値を更新したら5日持つ": hold_n(C >= C.rolling(20).max(), 5),
        "11 5日で3%以上下げたら5日持つ": hold_n(C / C.shift(5) - 1 <= -0.03, 5),
        "12 RSI2>90なら持たない（それ以外は持つ）": (r2 <= 90).astype(float),
        "13 200日平均より上の日だけ持つ": up.astype(float),
        "14 前日に1%以上下げたら1日持つ": hold_n(C / C.shift(1) - 1 <= -0.01, 1),
        "15 金曜に下げたら月曜を持つ": hold_n((C < C.shift(1)) & (C.index.weekday == 4), 1),
        "16 5日平均より下で200日平均より上なら持つ": ((C < ma5) & up).astype(float),
    }
    if t == "SPY":
        v = raw["^VIX"].Close.reindex(C.index).ffill()
        R["17 VIXが1日で20%以上上がったら5日持つ"] = hold_n(v / v.shift(1) - 1 >= 0.2, 5)
    return d, R


def daily_ret(t, name, pos):
    d = raw[t].dropna()
    O, C = d.Open, d.Close
    oc, co = C / O - 1, O.shift(-1) / C - 1                  # 始値→終値、終値→翌日の始値
    held = pos.shift(1).fillna(0)                              # 判断の翌日の始値から持つ
    r = held * oc + held.shift(-1).fillna(0) * held * co       # 翌日も持つなら夜の分も受ける
    r = r - COST[t] * held.diff().abs().fillna(0)
    return r


def special(t):
    d = raw[t].dropna()
    O, C = d.Open, d.Close
    oc, co = C / O - 1, O.shift(-1) / C - 1
    gap = O / C.shift(1) - 1
    return {
        "18 夜だけ持つ（終値→翌日の始値）": co.shift(1).fillna(0) - 2 * COST[t],
        "19 昼だけ持つ（始値→終値）": oc - 2 * COST[t],
        "20 朝に0.5%以上下げて始まった日は昼だけ持つ": (gap <= -0.005) * (oc - 2 * COST[t]),
    }


def all_series():
    out = {}
    for t in ["SPY", "^N225"]:
        d, R = rules(t)
        for n, p in R.items():
            out[f"{'米' if t == 'SPY' else '日'}{n}"] = (t, daily_ret(t, n, p), p.shift(1).fillna(0))
        for n, r in special(t).items():
            out[f"{'米' if t == 'SPY' else '日'}{n}"] = (t, r, None)
    return out


def ev(r, mkt, pos):
    df = pd.DataFrame({"r": r, "m": mkt}).dropna()
    b, a = np.polyfit(df.m, df.r, 1)
    res = df.r - (a + b * df.m)
    t = a / (res.std(ddof=2) / np.sqrt(len(df)))
    ex_time = pos.reindex(df.index).mean() if pos is not None else np.nan
    return dict(days=len(df), alpha_year=a * 252, t_alpha=t, p_alpha=2 * sps.t.sf(abs(t), len(df) - 2), beta=b,
                ret_year=df.r.mean() * 252, mkt_year=df.m.mean() * 252, sharpe=df.r.mean() / df.r.std() * np.sqrt(252),
                mkt_sharpe=df.m.mean() / df.m.std() * np.sqrt(252), time_in=ex_time)


S = all_series()
mkt = {t: raw[t].dropna().Close.pct_change() for t in ["SPY", "^N225"]}
pd.set_option("display.width", 260)
if MODE == "explore":
    rows = []
    for n, (t, r, pos) in S.items():
        rr = r[(r.index >= "1994-01-01") & (r.index < "2016-01-01")]
        e = ev(rr, mkt[t], pos)
        e["blocks"] = sum(ev(rr[(rr.index >= a) & (rr.index < b)], mkt[t], pos)["alpha_year"] > 0
                          for a, b in [("1994-01-01", "2001-01-01"), ("2001-01-01", "2009-01-01"), ("2009-01-01", "2016-01-01")])
        rows.append(dict(name=n, **e))
    df = pd.DataFrame(rows).sort_values("t_alpha", ascending=False)
    ok = df[(df.alpha_year > 0) & (df.t_alpha >= 2) & (df.blocks >= 2)]
    sel = ok.head(3).name.tolist()
    json.dump({"selected": sel, "n": len(df)}, open("short_selection.json", "w"), ensure_ascii=False)
    df.to_csv("short_explore.csv", index=False, encoding="utf-8-sig")
    print("候補:", len(df), " 基準を満たした:", len(ok))
    print(df[["name", "time_in", "ret_year", "mkt_year", "alpha_year", "t_alpha", "sharpe", "mkt_sharpe", "blocks"]].round(3).to_string(index=False))
    print("選んだ:", sel)
else:
    sel = json.load(open("short_selection.json"))["selected"]
    rows = []
    for n in sel:
        t, r, pos = S[n]
        rows.append(dict(name=n, **ev(r[r.index >= "2016-01-01"], mkt[t], pos)))
    df = pd.DataFrame(rows)
    o = df.p_alpha.sort_values().index; run_, adj = 0.0, {}
    for k, i in enumerate(o):
        run_ = max(run_, min(1, (len(o) - k) * df.p_alpha[i])); adj[i] = run_
    df["p_holm"] = pd.Series(adj)
    df.to_csv("short_confirm.csv", index=False, encoding="utf-8-sig")
    print(df[["name", "time_in", "ret_year", "mkt_year", "alpha_year", "t_alpha", "p_alpha", "p_holm", "sharpe", "mkt_sharpe"]].round(3).to_string(index=False))
