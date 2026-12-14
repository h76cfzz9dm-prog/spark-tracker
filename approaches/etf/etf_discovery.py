#!/usr/bin/env python3
"""
ETFで探索→確認（生存バイアスなし）。結果を見る前に決めた候補と基準：
- 探索：2000〜2021年、確認：2022年〜（確認は選んだ2つだけ、1回だけ）
- 毎月末の終値で判断し、翌取引日の終値で売買（1日遅らせて控えめに）。コストは売買した割合×片道0.1%（往復0.2%）
- 業種ETFは8つ（XLB XLE XLF XLI XLK XLP XLU XLV）。一般消費財XLYはテスラなど車関連の比重が大きいので使わない
- 選び方：月次でアルファ（S&P500と同じリスクを取った場合より何%良いか）>0、コロナ期間（2020/2/15〜4/30）を除いても>0、
  3期間（2000〜07、2008〜14、2015〜21）のうち2つ以上で>0。その中でアルファのt値の上位2つ
"""
import json, sys
import numpy as np, pandas as pd, scipy.stats as sps

MODE = sys.argv[1]
C = pd.read_parquet("close.parquet")
R = C.pct_change()
SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV"]
cash = R["SHY"].fillna(0.0)                                  # 2002年8月より前は現金（利回り0）
days = C.index
me = days[pd.Series(days.to_period("M"), index=days) != pd.Series(days.to_period("M"), index=days).shift(-1)]  # 月末
MC = C.loc[me]                                              # 月末の終値


def mom(k, skip=0):
    return MC.shift(skip) / MC.shift(k) - 1


def top3(score):
    return score[SECT].apply(lambda r: pd.Series(1 / 3, index=r.dropna().nlargest(3).index) if r.notna().sum() >= 3 else pd.Series(dtype=float), axis=1).reindex(columns=list(C.columns)).fillna(0)


def w(d):  # 列：銘柄、行：月末の判断
    return pd.DataFrame(d, index=me).reindex(columns=list(C.columns)).fillna(0)


sma10 = MC["SPY"].rolling(10).mean()
up = MC["SPY"] > sma10
cash_col = pd.Series(np.where(MC["SHY"].notna(), "SHY", "CASH"), index=me)


def to_cash(weights, cond):
    """cond が False の月は短期国債へ"""
    out = weights.copy()
    out[~cond] = 0
    out.loc[~cond, "SHY"] = 1
    return out


def trend():
    return to_cash(w({"SPY": 1.0}), up.fillna(False))


def dual():
    m12 = mom(12)
    out = w({})
    for d in me:
        s, e, b = m12.at[d, "SPY"], m12.at[d, "EFA"], m12.at[d, "SHY"]
        if np.isnan(s) or np.isnan(e) or np.isnan(b):
            continue
        best = "SPY" if s >= e else "EFA"
        out.loc[d, best if max(s, e) > b else "IEF"] = 1
    return out


def sector_mom():
    return top3(mom(12, 1))


def vix_ts():
    ok = (MC["^VIX"] < MC["^VIX3M"])
    out = to_cash(w({"SPY": 1.0}), ok.fillna(False))
    out[MC["^VIX3M"].isna()] = 0
    return out


def sector_trend():
    return to_cash(top3(mom(12, 1)), up.fillna(False))


def vix_trend():
    ok = (MC["^VIX"] < MC["^VIX3M"]) & up
    out = to_cash(w({"SPY": 1.0}), ok.fillna(False))
    out[MC["^VIX3M"].isna()] = 0
    return out


def ml():
    from sklearn.ensemble import HistGradientBoostingRegressor
    feats = {"m1": mom(1), "m3": mom(3), "m6": mom(6), "m12": mom(12, 1),
             "vol": R.rolling(63).std().loc[me], "dma": MC / MC.rolling(10).mean() - 1}
    nxt = MC.shift(-1) / MC - 1
    rows = []
    for d in me:
        for s in SECT:
            rows.append(dict(d=d, s=s, **{k: v.at[d, s] for k, v in feats.items()},
                             vix=MC.at[d, "^VIX"], spyup=float(up.get(d, np.nan)),
                             y=nxt.at[d, s] - nxt.at[d, "SPY"]))
    df = pd.DataFrame(rows)
    X = [c for c in df.columns if c not in ("d", "s", "y")]
    out = w({})
    for yr in range(2005, 2027):
        tr = df[(df.d < pd.Timestamp(f"{yr}-01-01")) & df.y.notna()].dropna(subset=["m12"])
        te = df[df.d.dt.year == yr]
        if len(tr) < 300 or te.empty:
            continue
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
        # 学習データの最後の月は、翌月の結果が判断日より後なので除く（未来の混入を防ぐ）
        tr = tr[tr.d < te.d.min()]
        tr = tr[tr.d.isin(me[me < te.d.min()][:-1])]
        m.fit(tr[X], tr.y)
        te = te.assign(p=m.predict(te[X]))
        for d, g in te.groupby("d"):
            for s in g.nlargest(3, "p").s:
                out.loc[d, s] = 1 / 3
    return out


def tom():
    """月末月初：月の最終取引日と翌月の最初の3取引日だけS&P500、ほかは短期国債（日ごとに計算）"""
    pos = pd.Series(0.0, index=days)
    idx = pd.Series(range(len(days)), index=days)
    for d in me:
        i = idx[d]
        pos.iloc[i:i + 4] = 1.0
    return pos


CANDS = {
    "文献1 トレンドフィルター（SPYが10か月平均より上の月だけ持つ）": trend,
    "文献2 デュアル・モメンタム（米国株・先進国株・債券を切り替え）": dual,
    "文献3 業種ETFの勢い（12か月で強い3業種）": sector_mom,
    "文献4 月末月初だけS&P500": None,
    "文献5 VIXの期間構造（市場が落ち着いている月だけ持つ）": vix_ts,
    "新1 業種の勢い＋トレンドフィルター": sector_trend,
    "新2 VIXの期間構造＋トレンドフィルター": vix_trend,
    "新3 機械学習（業種ETFの来月を予想、2005年〜）": ml,
}


def daily_returns(name):
    if CANDS[name] is None:
        pos = tom()
        held = pos.shift(1).fillna(0)                       # 前日の終値で持っている分が当日の値動きを受ける
        r = held * R["SPY"].fillna(0) + (1 - held) * cash
        trade = pos.diff().abs().fillna(0)
        return r - 0.001 * 2 * trade                         # SPYと国債を入れ替える（両方の片道）
    W = CANDS[name]()
    W["CASH"] = 0
    started = W.drop(columns="CASH").sum(axis=1) > 0
    W = W[started.cumsum() > 0]
    Wd = W.reindex(days).shift(1).ffill().fillna(0)          # 月末判断→翌取引日の終値で入れ替え
    held = Wd.shift(1).fillna(0)
    cols = [c for c in held.columns if c in R.columns]
    r = (held[cols] * R[cols].fillna(0)).sum(axis=1) + held.get("CASH", 0) * 0
    r = r + held["SHY"] * 0  # SHYは cols に含まれる
    turn = Wd.diff().abs().sum(axis=1).fillna(0)
    r = r - 0.001 * turn
    first = Wd.sum(axis=1).gt(0).idxmax()
    return r[r.index > first]


def monthly(r):
    m = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    spy = (1 + R["SPY"].fillna(0)).groupby(R.index.to_period("M")).prod() - 1
    return pd.DataFrame({"port": m, "spy": spy.reindex(m.index)}).dropna()


def evaluate(d):
    ex = d.port - d.spy
    b, a = np.polyfit(d.spy, d.port, 1)
    res = d.port - (a + b * d.spy)
    t_a = a / (res.std(ddof=2) / np.sqrt(len(d)))
    return dict(months=len(d), win=(ex > 0).mean(), ret_year=d.port.mean() * 12, spy_year=d.spy.mean() * 12,
                ex_year=ex.mean() * 12, beta=b, alpha_year=a * 12, t_alpha=t_a,
                p_alpha=2 * sps.t.sf(abs(t_a), len(d) - 2),
                maxdd=((1 + d.port).cumprod() / (1 + d.port).cumprod().cummax() - 1).min(),
                spy_maxdd=((1 + d.spy).cumprod() / (1 + d.spy).cumprod().cummax() - 1).min())


SPLIT = pd.Period("2022-01", "M")
pd.set_option("display.width", 250)
if MODE == "explore":
    res = []
    for n in CANDS:
        d = monthly(daily_returns(n))
        d = d[d.index < SPLIT]
        d.to_csv(f"explore_{n.split()[0]}.csv")
        e = evaluate(d)
        nc = d[(d.index < pd.Period("2020-02", "M")) | (d.index > pd.Period("2020-04", "M"))]
        e["alpha_excl_covid"] = evaluate(nc)["alpha_year"]
        blk = [(None, "2008-01"), ("2008-01", "2015-01"), ("2015-01", "2022-01")]
        cnt = 0
        for a, b in blk:
            x = d[((d.index >= pd.Period(a, "M")) if a else True) & (d.index < pd.Period(b, "M"))]
            cnt += len(x) >= 20 and evaluate(x)["alpha_year"] > 0
        e["blocks_positive"] = cnt
        e["start"] = str(d.index[0])
        res.append(dict(name=n, **e))
    df = pd.DataFrame(res).sort_values("t_alpha", ascending=False)
    order = df.p_alpha.sort_values().index
    run, adj = 0.0, {}
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * df.p_alpha[i]))
        adj[i] = run
    df["p_holm"] = pd.Series(adj)
    df.to_csv("explore_summary.csv", index=False, encoding="utf-8-sig")
    ok = df[(df.alpha_year > 0) & (df.alpha_excl_covid > 0) & (df.blocks_positive >= 2)]
    sel = ok.head(2).name.tolist()
    json.dump({"selected": sel}, open("selection.json", "w"), ensure_ascii=False)
    print(df.drop(columns=["spy_maxdd"]).round(3).to_string(index=False))
    print("選んだ2つ:", sel)
else:
    sel = json.load(open("selection.json"))["selected"]
    res = []
    for n in sel:
        d = monthly(daily_returns(n))
        d = d[d.index >= SPLIT]
        d.to_csv(f"confirm_{n.split()[0]}.csv")
        res.append(dict(name=n, **evaluate(d)))
    df = pd.DataFrame(res)
    df.to_csv("confirm_summary.csv", index=False, encoding="utf-8-sig")
    print(df.round(3).to_string(index=False))
