"""S&P500のレバレッジ＋トレンド（結果を見る前に決めた候補と基準）
候補：
 L1 200日平均より上なら2倍、下なら短期国債（毎日判断、翌日の終値で入れ替え）  Gayed & Bilello 2016
 L2 月末に10か月平均より上なら2倍、下なら短期国債（月1回判断）               Faber 2007 ＋ 2倍
 L3 2倍で持ちっぱなし（比較用）
 L4 200日平均より上なら1.5倍、下なら短期国債
2倍の作り方：S&P500（SPY、配当込み）の日次リターン×倍率 −（倍率−1）×短期金利 − 年0.9%の運用コスト（日本のレバレッジ投信並み）
短期国債：13週米国債利回り（^IRX）。入れ替えコスト：片道0.1%
探索：1994〜2021年、確認：2022年〜（選んだ2つだけ、1回だけ）
選び方：月次の (1) S&P500との差（リスク調整なし）>0、(2) アルファ>0、(3) コロナ期間（2020/2〜4月）を除いてもアルファ>0、
(4) 3期間（1994〜2003、2004〜12、2013〜21）のうち2つ以上でアルファ>0。満たしたものからアルファのt値の上位2つ
"""
import json, sys
import numpy as np, pandas as pd, scipy.stats as sps, yfinance as yf

MODE = sys.argv[1]
px = yf.download(["SPY", "^IRX"], start="1993-01-01", end="2026-12-12", auto_adjust=True, progress=False)["Close"]
spy = px["SPY"].dropna()
r = spy.pct_change().fillna(0)
rf = (px["^IRX"].reindex(spy.index).ffill() / 100 / 252).fillna(0)
FEE = 0.009 / 252
sma200 = spy.rolling(200).mean()
me = spy.index[spy.index.to_period("M") != spy.index.to_period("M").shift(-1) if False else
               pd.Series(spy.index.to_period("M"), index=spy.index) != pd.Series(spy.index.to_period("M"), index=spy.index).shift(-1)]
m_up = (spy.loc[me] > spy.loc[me].rolling(10).mean()).reindex(spy.index).ffill().fillna(False)


def strat(lev, signal):
    pos = signal.astype(float).shift(1).fillna(0)          # 判断日の翌日の終値で入れ替え → その翌日から効く
    held = pos.shift(1).fillna(0)
    ret = held * (lev * r - (lev - 1) * rf - FEE) + (1 - held) * rf
    return ret - 0.001 * pos.diff().abs().fillna(0)


up200 = (spy > sma200) & sma200.notna()
CANDS = {
    "L1 200日平均より上なら2倍": lambda: strat(2, up200),
    "L2 月末に10か月平均より上なら2倍": lambda: strat(2, m_up),
    "L3 2倍で持ちっぱなし": lambda: strat(2, pd.Series(True, index=spy.index)),
    "L4 200日平均より上なら1.5倍": lambda: strat(1.5, up200),
}


def monthly(x):
    m = (1 + x).groupby(x.index.to_period("M")).prod() - 1
    s = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    return pd.DataFrame({"port": m, "spy": s}).loc["1994-01":]


def ev(d):
    ex = d.port - d.spy
    b, a = np.polyfit(d.spy, d.port, 1)
    res = d.port - (a + b * d.spy)
    t = a / (res.std(ddof=2) / np.sqrt(len(d)))
    cum = (1 + d.port).cumprod()
    return dict(months=len(d), cagr=cum.iat[-1] ** (12 / len(d)) - 1,
                spy_cagr=(1 + d.spy).prod() ** (12 / len(d)) - 1, ex_year=ex.mean() * 12, beta=b,
                alpha_year=a * 12, t_alpha=t, p_alpha=2 * sps.t.sf(abs(t), len(d) - 2),
                maxdd=(cum / cum.cummax() - 1).min(),
                spy_maxdd=((1 + d.spy).cumprod() / (1 + d.spy).cumprod().cummax() - 1).min())


SPLIT = pd.Period("2022-01", "M")
pd.set_option("display.width", 250)
if MODE == "explore":
    rows = []
    for n, f in CANDS.items():
        d = monthly(f())
        d = d[d.index < SPLIT]
        e = ev(d)
        e["alpha_excl_covid"] = ev(d[(d.index < pd.Period("2020-02", "M")) | (d.index > pd.Period("2020-04", "M"))])["alpha_year"]
        e["blocks"] = sum(ev(d[(d.index >= pd.Period(a, "M")) & (d.index < pd.Period(b, "M"))])["alpha_year"] > 0
                          for a, b in [("1994-01", "2004-01"), ("2004-01", "2013-01"), ("2013-01", "2022-01")])
        rows.append(dict(name=n, **e))
    df = pd.DataFrame(rows).sort_values("t_alpha", ascending=False)
    ok = df[(df.ex_year > 0) & (df.alpha_year > 0) & (df.alpha_excl_covid > 0) & (df.blocks >= 2)]
    sel = ok.head(2).name.tolist()
    json.dump({"selected": sel}, open("lev_selection.json", "w"), ensure_ascii=False)
    df.to_csv("lev_explore.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False)); print("選んだ:", sel)
else:
    sel = json.load(open("lev_selection.json"))["selected"]
    rows = []
    for n in sel:
        d = monthly(CANDS[n]())
        d = d[d.index >= SPLIT]
        d.to_csv(f"lev_confirm_{n.split()[0]}.csv")
        rows.append(dict(name=n, **ev(d)))
    df = pd.DataFrame(rows)
    df.to_csv("lev_confirm.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False))
