"""3回目の50案のうち、資産配分・景気指標の20案（結果を見る前に決めた候補と手順）
毎月末に判断し翌取引日の終値で入れ替え（M15は日ごと）。片道0.1%。探索：2000〜2021年（ETFがある時期から）、確認：2022年〜
景気指標（失業率・鉱工業生産・消費者物価）は公表の遅れを考え、判断月の前月の値を使う
選び方：S&P500との差>0、アルファ>0、コロナ期間除外でもアルファ>0、3期間（〜2007、2008〜14、2015〜21）中2つ以上でアルファ>0。t値の上位3つを確認
"""
import json, sys
import numpy as np, pandas as pd, scipy.stats as sps, yfinance as yf
MODE = sys.argv[1]
TK = ["SPY", "TLT", "GLD", "SHY", "IEF", "EFA", "EEM", "VNQ", "DBC", "RSP", "DVY", "SPLV", "MTUM", "QUAL", "USMV", "VLUE", "SIZE", "IWM", "BTC-USD", "DX-Y.NYB"]
raw = yf.download(TK, start="1998-12-01", end="2026-12-12", auto_adjust=True, progress=False)["Close"]
days = raw["SPY"].dropna().index
C = raw.reindex(days).ffill(limit=5)
C["BTC-USD"] = raw["BTC-USD"].reindex(days, method="ffill")
R = C.pct_change()
cash = R["SHY"].fillna(0)
s = pd.Series(days.to_period("M"), index=days)
me = days[s != s.shift(-1)]
MC = C.loc[me]
fred = lambda f: pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0].pipe(pd.to_numeric, errors="coerce")
mlag = lambda x: x.resample("ME").last().shift(1).reindex(me, method="ffill")   # 前月の値
un, ip, cpi = mlag(fred("UNRATE.csv")), fred("INDPRO.csv"), fred("CPIAUCSL.csv")
ipy = mlag(ip.pct_change(12)); cpiy = mlag(cpi.pct_change(12))


def run_w(W):
    W = W.fillna(0)
    Wd = W.reindex(days).shift(1).ffill()
    held = Wd.shift(1)
    out = pd.Series(0.0, index=days)
    for c in W.columns:
        if c == "LEV":    # 借りた分（短期金利で借りる）
            out -= held[c].fillna(0) * cash
        else:
            out += held[c].fillna(0) * R[c].fillna(0)
    out -= 0.001 * Wd.drop(columns=[c for c in ["LEV"] if c in Wd]).diff().abs().sum(axis=1).fillna(0)
    start = held.abs().sum(axis=1).gt(0).idxmax()
    return out[out.index > start]


def W0(cols):
    return pd.DataFrame(0.0, index=me, columns=cols)


def need(*cols, look=0):
    ok = MC[list(cols)].notna().all(axis=1)
    if look:
        ok &= MC[list(cols)].shift(look).notna().all(axis=1)
    return ok


def fixed(wts):
    W = W0(list(wts))
    ok = need(*wts)
    for k, v in wts.items():
        W.loc[ok, k] = v
    return W[ok]


def best(assets, k):
    m = MC[assets] / MC[assets].shift(k) - 1
    W = W0(assets)
    ok = need(*assets, look=k)
    for d in me[ok.values]:
        W.loc[d, m.loc[d].idxmax()] = 1
    return W[ok]


def switch(cond, a, b, ok):
    W = W0(sorted({a, b}))
    W.loc[ok & cond, a] = 1
    W.loc[ok & ~cond, b] = 1
    return W[ok]


def riskparity():
    v = R[["SPY", "TLT", "GLD"]].rolling(60).std().loc[me]
    ok = need("SPY", "TLT", "GLD") & v.notna().all(axis=1)
    W = (1 / v).div((1 / v).sum(axis=1), axis=0)
    return W[ok]


def top3_assets():
    A = ["SPY", "EFA", "EEM", "TLT", "GLD", "IEF", "VNQ", "DBC"]
    m = MC[A] / MC[A].shift(12) - 1
    ok = need(*A, look=12)
    W = W0(A)
    for d in me[ok.values]:
        W.loc[d, m.loc[d].nlargest(3).index] = 1 / 3
    return W[ok]


def gtaa():
    A = ["SPY", "EFA", "IEF", "VNQ", "DBC"]
    ok = need(*A, look=10)
    up = MC[A] > MC[A].rolling(10).mean()
    W = W0(A + ["SHY"])
    W[A] = up.astype(float) * 0.2
    W["SHY"] = (~up).sum(axis=1) * 0.2
    return W[ok]


def voltarget():
    rv = R["SPY"].rolling(21).std().loc[me] * np.sqrt(252)
    w = (0.15 / rv).clip(upper=1.5)
    W = W0(["SPY", "SHY", "LEV"])
    W["SPY"] = w
    W["SHY"] = (1 - w).clip(lower=0)
    W["LEV"] = (w - 1).clip(lower=0)
    return W[rv.notna()]


def sq_avoid():
    d = pd.Series(days, index=days)
    third_fri = d.apply(lambda x: (x.weekday() == 4) and 15 <= x.day <= 21)
    wk = days.to_period("W-FRI")
    sq_week = pd.Series(wk, index=days).isin(set(wk[third_fri.values]))
    on = (~sq_week).astype(float)
    held = on.shift(1).fillna(0)
    r = held * R["SPY"].fillna(0) + (1 - held) * cash
    return r - 0.001 * 2 * on.diff().abs().fillna(0)


nxt = pd.Series((me + pd.offsets.MonthEnd(1)).month, index=me)
yr_next = pd.Series((me + pd.offsets.MonthEnd(1)).year, index=me)
spy_ok = need("SPY")
CANDS = {
    "M01 リスクパリティ（S&P500・長期国債・金）": riskparity,
    "M02 永久ポートフォリオ（4等分）": lambda: fixed({"SPY": .25, "TLT": .25, "GLD": .25, "SHY": .25}),
    "M03 60/40（S&P500と中期国債）": lambda: fixed({"SPY": .6, "IEF": .4}),
    "M04 資産クラスの勢い（8資産の上位3）": top3_assets,
    "M05 資産ごとの10か月平均（5資産）": gtaa,
    "M06 ボラティリティ目標（年15%、最大1.5倍）": voltarget,
    "M07 失業率が上向きなら国債": lambda: switch(~(un > un.rolling(12).mean()), "SPY", "IEF", need("IEF") & un.rolling(12).mean().notna()),
    "M08 鉱工業生産が前年割れなら国債": lambda: switch(~(ipy < 0), "SPY", "IEF", need("IEF") & ipy.notna()),
    "M09 物価の伸びが加速したら金と商品": lambda: (lambda c, ok: pd.DataFrame({"SPY": (~c & ok).astype(float), "GLD": (c & ok) * .5, "DBC": (c & ok) * .5}, index=me)[ok])(cpiy > cpiy.shift(3), need("GLD", "DBC") & cpiy.shift(3).notna()),
    "M10 等ウェイトS&P500との勢い": lambda: best(["SPY", "RSP"], 6),
    "M11 高配当ETFとの勢い": lambda: best(["SPY", "DVY"], 6),
    "M12 低ボラETFとの勢い": lambda: best(["SPY", "SPLV"], 6),
    "M13 ファクターETFの勢い（5つ）": lambda: best(["MTUM", "QUAL", "USMV", "VLUE", "SIZE"], 6),
    "M14 1月だけ小型株": lambda: switch(nxt == 1, "IWM", "SPY", need("IWM")),
    "M15 SQ週を避ける": None,
    "M16 大統領選挙の前年だけ株100%（ほかは60/40）": lambda: (lambda c, ok: pd.DataFrame({"SPY": np.where(c, 1.0, .6), "IEF": np.where(c, 0.0, .4)}, index=me)[ok])((yr_next % 4 == 3).values, need("IEF")),
    "M17 ビットコインの勢い（10か月平均より上なら1割）": lambda: (lambda up, ok: pd.DataFrame({"SPY": np.where(up, .9, 1.0), "BTC-USD": np.where(up, .1, 0.0)}, index=me)[ok])((MC["BTC-USD"] > MC["BTC-USD"].rolling(10).mean()).values, MC["BTC-USD"].rolling(10).mean().notna()),
    "M18 不動産ETFとの勢い": lambda: best(["SPY", "VNQ"], 12),
    "M19 ドル安なら海外株": lambda: switch(MC["DX-Y.NYB"] / MC["DX-Y.NYB"].shift(6) - 1 < 0, "EFA", "SPY", need("EFA", "DX-Y.NYB", look=6)),
    "M20 9月だけ国債": lambda: switch(nxt == 9, "IEF", "SPY", need("IEF")),
}


def daily(n):
    return sq_avoid() if n.startswith("M15") else run_w(CANDS[n]())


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
    for n in CANDS:
        d = monthly(daily(n)); d = d[d.index < SPLIT]
        e = ev(d)
        e["alpha_nocovid"] = ev(d[(d.index < pd.Period("2020-02", "M")) | (d.index > pd.Period("2020-04", "M"))])["alpha_year"]
        e["blocks"] = sum(len(x) >= 20 and ev(x)["alpha_year"] > 0 for x in
                          [d[d.index < pd.Period("2008-01", "M")], d[(d.index >= pd.Period("2008-01", "M")) & (d.index < pd.Period("2015-01", "M"))], d[d.index >= pd.Period("2015-01", "M")]])
        e["start"] = str(d.index[0])
        rows.append(dict(name=n, **e))
    df = pd.DataFrame(rows).sort_values("t_alpha", ascending=False)
    ok = df[(df.ex_year > 0) & (df.alpha_year > 0) & (df.alpha_nocovid > 0) & (df.blocks >= 2)]
    sel = ok.head(3).name.tolist()
    json.dump({"selected": sel}, open("b3etf_selection.json", "w"), ensure_ascii=False)
    df.to_csv("b3etf_explore.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False)); print("選んだ:", sel)
else:
    sel = json.load(open("b3etf_selection.json"))["selected"]
    df = pd.DataFrame([dict(name=n, **ev(monthly(daily(n))[lambda d: d.index >= SPLIT])) for n in sel])
    df.to_csv("b3etf_confirm.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False))
