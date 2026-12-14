"""日本株：東証17業種ETF（NEXT FUNDS 1617〜1633、自動車・輸送機1622は除く）。結果を見る前に決めた候補と基準。
比べる相手：円で見たS&P500（SPY×ドル円、配当込み）。参考にTOPIX（1306）も出す
毎月末に判断、翌取引日の終値で入れ替え。コスト：片道0.25%（ETFの売買の差を見込む）
候補：
 J1 業種の勢い（12か月、直近1か月を除く）上位3業種
 J2 業種の逆張り（1か月で最も下げた3業種）  日本は逆張りが効きやすいとされる
 J3 値動きの小さい3業種（60日）
 J4 TOPIX持ちっぱなし（日本株そのもの）
 新1 勢い×逆張り：12か月で強い上位8業種のうち、1か月で最も下げた3業種
探索：2009年4月〜2021年、確認：2022年〜（選んだ2つだけ、1回だけ）
選び方：月次で (1) S&P500との差>0、(2) アルファ>0、(3) コロナ期間（2020/2〜4月）除外でもアルファ>0、
(4) 3期間（2009〜12、2013〜16、2017〜21）のうち2つ以上でアルファ>0。満たしたものからアルファのt値の上位2つ
"""
import json, sys
import numpy as np, pandas as pd, scipy.stats as sps, yfinance as yf
MODE = sys.argv[1]
SECT = [f"{c}.T" for c in range(1617, 1634) if c != 1622]
raw = yf.download(SECT + ["1306.T", "SPY", "JPY=X"], start="2008-01-01", end="2026-12-12", auto_adjust=True, progress=False)["Close"]
jp = raw[SECT + ["1306.T"]].dropna(how="all")
spy_jpy = (raw["SPY"] * raw["JPY=X"]).reindex(jp.index, method="ffill")
C = jp.assign(SPXJ=spy_jpy).ffill(limit=5)
R = C.pct_change()
# 1306のデータ誤り（2015年1月の10分割が未反映、2026年3〜4月の異常値）：1日で±50%を超える動きは0として扱う
R.loc[R["1306.T"].abs() > 0.5, "1306.T"] = 0
days = C.index
s = pd.Series(days.to_period("M"), index=days)
me = days[s != s.shift(-1)]
MC = C.loc[me]


def top(score, n, smallest=False):
    out = pd.DataFrame(0.0, index=me, columns=C.columns)
    for d in me:
        v = score.loc[d].dropna()
        if len(v) >= 10:
            pick = v.nsmallest(n).index if smallest else v.nlargest(n).index
            out.loc[d, pick] = 1 / n
    return out


m121 = MC[SECT].shift(1) / MC[SECT].shift(12) - 1
m1 = MC[SECT] / MC[SECT].shift(1) - 1
vol = R[SECT].rolling(60).std().loc[me]


def combo():
    out = pd.DataFrame(0.0, index=me, columns=C.columns)
    for d in me:
        a = m121.loc[d].dropna()
        if len(a) >= 10:
            b = m1.loc[d, a.nlargest(8).index].dropna().nsmallest(3).index
            out.loc[d, b] = 1 / 3
    return out


def hold_topix():
    out = pd.DataFrame(0.0, index=me, columns=C.columns)
    out["1306.T"] = 1.0
    return out


CANDS = {"J1 業種の勢い": lambda: top(m121, 3), "J2 業種の逆張り": lambda: top(m1, 3, True),
         "J3 値動きの小さい3業種": lambda: top(vol, 3, True), "J4 TOPIX持ちっぱなし": hold_topix,
         "新1 勢い×逆張り": combo}


def daily(W):
    W = W[W.sum(axis=1) > 0]
    Wd = W.reindex(days).shift(1).ffill().fillna(0)
    held = Wd.shift(1).fillna(0)
    ret = (held * R.fillna(0)).sum(axis=1) - 0.0025 * Wd.diff().abs().sum(axis=1).fillna(0)
    return ret[ret.index > Wd.sum(axis=1).gt(0).idxmax()]


def monthly(x):
    m = (1 + x).groupby(x.index.to_period("M")).prod() - 1
    b = (1 + R["SPXJ"].fillna(0)).groupby(R.index.to_period("M")).prod() - 1
    t = (1 + R["1306.T"].fillna(0)).groupby(R.index.to_period("M")).prod() - 1
    return pd.DataFrame({"port": m, "spy": b, "topix": t}).dropna().loc["2009-04":]


def ev(d):
    ex = d.port - d.spy
    b, a = np.polyfit(d.spy, d.port, 1)
    res = d.port - (a + b * d.spy)
    t = a / (res.std(ddof=2) / np.sqrt(len(d)))
    g = lambda x: (1 + x).prod() ** (12 / len(x)) - 1
    return dict(months=len(d), cagr=g(d.port), spx_jpy=g(d.spy), topix=g(d.topix), ex_year=ex.mean() * 12,
                beta=b, alpha_year=a * 12, t_alpha=t, p_alpha=2 * sps.t.sf(abs(t), len(d) - 2))


SPLIT = pd.Period("2022-01", "M")
pd.set_option("display.width", 250)
if MODE == "explore":
    print("データの開始:", C[SECT].apply(lambda x: x.first_valid_index().date()).min(), "〜", C.index[-1].date())
    rows = []
    for n, f in CANDS.items():
        d = monthly(daily(f()))
        d = d[d.index < SPLIT]
        e = ev(d)
        e["alpha_excl_covid"] = ev(d[(d.index < pd.Period("2020-02", "M")) | (d.index > pd.Period("2020-04", "M"))])["alpha_year"]
        e["blocks"] = sum(ev(d[(d.index >= pd.Period(a, "M")) & (d.index < pd.Period(b, "M"))])["alpha_year"] > 0
                          for a, b in [("2009-04", "2013-01"), ("2013-01", "2017-01"), ("2017-01", "2022-01")])
        rows.append(dict(name=n, **e))
    df = pd.DataFrame(rows).sort_values("t_alpha", ascending=False)
    ok = df[(df.ex_year > 0) & (df.alpha_year > 0) & (df.alpha_excl_covid > 0) & (df.blocks >= 2)]
    sel = ok.head(2).name.tolist()
    json.dump({"selected": sel}, open("jp_selection.json", "w"), ensure_ascii=False)
    df.to_csv("jp_explore.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False)); print("選んだ:", sel)
else:
    sel = json.load(open("jp_selection.json"))["selected"]
    rows = [dict(name=n, **ev(monthly(daily(CANDS[n]()))[lambda d: d.index >= SPLIT])) for n in sel]
    df = pd.DataFrame(rows); df.to_csv("jp_confirm.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False))
