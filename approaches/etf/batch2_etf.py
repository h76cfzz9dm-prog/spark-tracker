"""後半50案のうち、ETF・景気指標の15案（結果を見る前に決めた候補と手順）
毎月末に判断し翌取引日の終値で入れ替え（E14・E15は日ごと）。片道0.1%。探索：2000〜2021年、確認：2022年〜
選び方：S&P500との差>0、アルファ>0、コロナ期間除外でもアルファ>0、3期間（〜2007、2008〜14、2015〜21）中2つ以上でアルファ>0。t値の上位3つを確認
業種ETFは8つ（一般消費財XLYは車関連の比重が大きいので除く）
"""
import json, sys
import numpy as np, pandas as pd, scipy.stats as sps, yfinance as yf
MODE = sys.argv[1]
TK = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "EFA", "EEM", "IWM", "IVW", "IVE", "GLD", "TLT", "IEF", "SHY", "^VIX"]
C = yf.download(TK, start="1998-12-01", end="2026-12-12", auto_adjust=True, progress=False)["Close"]
R = C.pct_change()
cash = R["SHY"].fillna(0)
safe = R["IEF"].where(R["IEF"].notna(), cash)
days = C.index
s = pd.Series(days.to_period("M"), index=days)
me = days[s != s.shift(-1)]
MC = C.loc[me]
SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV"]
fred = lambda f: pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0].pipe(pd.to_numeric, errors="coerce").reindex(days, method="ffill")
t10y3m, baa = fred("t10y3m.csv"), fred("baa10y.csv")


def daily_from_monthly(W):
    """W：月末×資産（重み）。'SAFE' 列は中期国債（なければ短期国債）"""
    W = W.copy()
    Wd = W.reindex(days).shift(1).ffill()
    held = Wd.shift(1)
    out = pd.Series(0.0, index=days)
    for c in W.columns:
        rr = safe if c == "SAFE" else R[c].fillna(0)
        out += held[c].fillna(0) * rr
    turn = Wd.diff().abs().sum(axis=1).fillna(0)
    out -= 0.001 * turn
    start = held.sum(axis=1).gt(0).idxmax()
    return out[out.index > start]


def switch(cond, a="SPY", b="SAFE"):
    W = pd.DataFrame(0.0, index=me, columns=[a, b])
    cond = cond.reindex(me)
    W.loc[cond == True, a] = 1
    W.loc[cond == False, b] = 1
    return W[cond.notna()]


def best_of(assets, k):
    m = MC[assets] / MC[assets].shift(k) - 1
    W = pd.DataFrame(0.0, index=me, columns=assets)
    for d in me:
        v = m.loc[d].dropna()
        if len(v) == len(assets):
            W.loc[d, v.idxmax()] = 1
    return W[W.sum(axis=1) > 0]


def topn(score, n=3, smallest=False):
    W = pd.DataFrame(0.0, index=me, columns=SECT)
    for d in me:
        v = score.loc[d].dropna()
        if len(v) >= 8:
            W.loc[d, (v.nsmallest(n) if smallest else v.nlargest(n)).index] = 1 / n
    return W[W.sum(axis=1) > 0]


mret = MC[SECT].pct_change()
seas = pd.DataFrame(index=me, columns=SECT, dtype=float)
for d in me:
    nxt = (d + pd.offsets.MonthEnd(1)).month                       # 来月と同じ月の、過去10年の平均
    past = mret[(mret.index.month == nxt) & (mret.index < d) & (mret.index >= d - pd.DateOffset(years=10))]
    if len(past) >= 5:
        seas.loc[d] = past.mean()
vix = MC["^VIX"]
from pandas.tseries.holiday import USFederalHolidayCalendar
hol = USFederalHolidayCalendar().holidays(start="1998-01-01", end="2027-12-31")


def daily_rule(on):
    held = on.astype(float)
    r = held * R["SPY"].fillna(0) + (1 - held) * cash
    return r - 0.001 * held.diff().abs().fillna(0)


pre_hol = pd.Series([(d + pd.Timedelta(days=1)) in hol or ((d + pd.Timedelta(days=3)) in hol and d.weekday() == 4) for d in days], index=days)
on_pre = pre_hol.shift(-1).fillna(False)   # 祝日前日の値動きを取る＝その前日の終値で持つ → 当日分のリターンを受ける
CANDS = {
    "E01 5月に売れ（11〜4月だけS&P500）": lambda: daily_from_monthly(switch(pd.Series(((me + pd.offsets.MonthEnd(1)).month.isin([11, 12, 1, 2, 3, 4])), index=me))),
    "E02 逆イールドのときは国債": lambda: daily_from_monthly(switch(t10y3m.loc[me] >= 0)),
    "E03 信用スプレッドが広がったら国債": lambda: daily_from_monthly(switch(baa.loc[me] <= baa.loc[me].rolling(12).mean())),
    "E04 恐怖が大きい月の後だけS&P500": lambda: daily_from_monthly(switch((vix > vix.rolling(12).median()).where(vix.rolling(12).median().notna()), "SPY", "SHY")),
    "E05 地域の勢い（米国・先進国・新興国）": lambda: daily_from_monthly(best_of(["SPY", "EFA", "EEM"], 12)),
    "E06 大型と小型の勢い": lambda: daily_from_monthly(best_of(["SPY", "IWM"], 6)),
    "E07 グロースとバリューの勢い": lambda: daily_from_monthly(best_of(["IVW", "IVE"], 6)),
    "E08 値動きの小さい3業種": lambda: daily_from_monthly(topn(R[SECT].rolling(60).std().loc[me], smallest=True)),
    "E09 業種の逆張り（1か月）": lambda: daily_from_monthly(topn(MC[SECT] / MC[SECT].shift(1) - 1, smallest=True)),
    "E10 業種の季節性（来月と同じ月）": lambda: daily_from_monthly(topn(seas)),
    "E11 金と株の勢い": lambda: daily_from_monthly(best_of(["SPY", "GLD"], 12)),
    "E12 長期国債と株の勢い": lambda: daily_from_monthly(best_of(["SPY", "TLT"], 6)),
    "E13 業種の6か月の勢い": lambda: daily_from_monthly(topn(MC[SECT] / MC[SECT].shift(6) - 1)),
    "E14 祝日の前日だけS&P500": lambda: daily_rule(on_pre.shift(0)),
    "E15 月曜だけ避ける": lambda: daily_rule(pd.Series(days.weekday != 0, index=days)),
}


def monthly(x):
    m = (1 + x).groupby(x.index.to_period("M")).prod() - 1
    b = (1 + R["SPY"].fillna(0)).groupby(R.index.to_period("M")).prod() - 1
    return pd.DataFrame({"port": m, "spy": b.reindex(m.index)}).dropna().loc["2000-01":]


def ev(d):
    ex = d.port - d.spy
    b, a = np.polyfit(d.spy, d.port, 1)
    res = d.port - (a + b * d.spy)
    t = a / (res.std(ddof=2) / np.sqrt(len(d)))
    g = lambda x: (1 + x).prod() ** (12 / len(x)) - 1
    return dict(months=len(d), cagr=g(d.port), spy=g(d.spy), ex_year=ex.mean() * 12, beta=b, alpha_year=a * 12, t_alpha=t,
                p_alpha=2 * sps.t.sf(abs(t), len(d) - 2))


SPLIT = pd.Period("2022-01", "M")
pd.set_option("display.width", 250)
if MODE == "explore":
    rows = []
    for n, f in CANDS.items():
        d = monthly(f()); d = d[d.index < SPLIT]
        e = ev(d)
        e["alpha_nocovid"] = ev(d[(d.index < pd.Period("2020-02", "M")) | (d.index > pd.Period("2020-04", "M"))])["alpha_year"]
        e["blocks"] = sum(len(x) >= 20 and ev(x)["alpha_year"] > 0 for x in
                          [d[d.index < pd.Period("2008-01", "M")], d[(d.index >= pd.Period("2008-01", "M")) & (d.index < pd.Period("2015-01", "M"))], d[d.index >= pd.Period("2015-01", "M")]])
        e["start"] = str(d.index[0])
        rows.append(dict(name=n, **e))
    df = pd.DataFrame(rows).sort_values("t_alpha", ascending=False)
    ok = df[(df.ex_year > 0) & (df.alpha_year > 0) & (df.alpha_nocovid > 0) & (df.blocks >= 2)]
    sel = ok.head(3).name.tolist()
    json.dump({"selected": sel}, open("b2etf_selection.json", "w"), ensure_ascii=False)
    df.to_csv("b2etf_explore.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False)); print("選んだ:", sel)
else:
    sel = json.load(open("b2etf_selection.json"))["selected"]
    df = pd.DataFrame([dict(name=n, **ev(monthly(CANDS[n]())[lambda d: d.index >= SPLIT])) for n in sel])
    df.to_csv("b2etf_confirm.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False))
