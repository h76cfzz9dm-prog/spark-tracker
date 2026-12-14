#!/usr/bin/env python3
"""
探索→確認（2段階）でS&P500に勝つ方法を探す。AIの予想は使わない（株価だけ）。

python discovery.py <価格フォルダ> explore   # 2016〜2021年だけで候補を比べ、上位2つを selection.json に固定
python discovery.py <価格フォルダ> confirm   # selection.json の2つだけを、2022年以降で1回だけ試す

共通:
- 毎週、最初の取引日の始値で10銘柄を等金額で買い、その週の最終取引日の終値で評価（その時点でS&P500採用済みの銘柄だけ）
- コスト：入れ替えた銘柄の割合 × 往復0.2%
- 評価：S&P500（SPY）との差と、取ったリスク（ベータ）を差し引いた成績（アルファ）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps
from bs4 import BeautifulSoup

SRC, MODE = Path(sys.argv[1]), sys.argv[2]
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "approaches" / "results" / "discovery"
OUT.mkdir(parents=True, exist_ok=True)
EXPLORE_END, TOPN, COST = pd.Timestamp("2022-01-01"), 10, 0.002

# ---------- データ ----------
h = json.load(open(ROOT / "approaches" / "data" / "sp500_page.json"))["parse"]["text"]
meta = {}
for tr in BeautifulSoup(h, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:]:
    td = [c.get_text(" ", strip=True) for c in tr.find_all("td")]
    if len(td) >= 6:
        meta[td[0].replace(".", "-")] = (td[2], pd.to_datetime(td[5][:10], errors="coerce"))
O = pd.read_parquet(SRC / "Open.parquet")
C = pd.read_parquet(SRC / "Close.parquet")
V = pd.read_parquet(SRC / "Volume.parquet")
days = C.index
spyO, spyC = O["SPY"], C["SPY"]
stocks = [s for s in C.columns if s in meta and pd.notna(meta[s][1])]
O, C, V = O[stocks], C[stocks], V[stocks]
added = pd.Series({s: meta[s][1] for s in stocks})
sector = pd.Series({s: meta[s][0] for s in stocks})

# ---------- 週ごとの売買日とリターン ----------
p = days.to_period("W-SUN")
st = np.where(p != np.r_[[None], p[:-1]])[0]
weeks = []
for k, i in enumerate(st):
    j = st[k + 1] - 1 if k + 1 < len(st) else len(days) - 1
    if i >= 300 and j > i:
        weeks.append((i - 1, i, j))
WR = pd.DataFrame({days[i]: C.iloc[j] / O.iloc[i] - 1 for s, i, j in weeks}).T          # 週ごとの各銘柄リターン
SPYW = pd.Series({days[i]: spyC.iat[j] / spyO.iat[i] - 1 for s, i, j in weeks})
SIG = {days[i]: s for s, i, j in weeks}                                                  # 週 → 判断に使う日

# ---------- 特徴量（すべて判断日の終値までで計算） ----------
ret = C.pct_change()
spyr = spyC.pct_change()
F = {
    "ret_5d": C / C.shift(5) - 1,
    "ret_1m": C / C.shift(21) - 1,
    "mom_6m": C.shift(21) / C.shift(126) - 1,
    "mom_12m": C.shift(21) / C.shift(252) - 1,
    "near_52wh": C / C.rolling(252).max(),
    "vol_60d": ret.rolling(60).std(),
    "beta_60d": (ret.mul(spyr, axis=0).rolling(60).mean() - ret.rolling(60).mean().mul(spyr.rolling(60).mean(), axis=0))
                .div(spyr.rolling(60).var(ddof=0), axis=0),
    "max_1m": ret.rolling(21).max(),
    "volu_ratio": V.rolling(5).mean() / V.rolling(60).mean(),
    "overnight_1m": np.log(O / C.shift(1)).rolling(21).sum(),
}
F["ind_mom_6m"] = F["mom_6m"].T.groupby(sector).transform("mean").T
# 同じ月の季節性：過去最大5年分の、来月と同じ月の月間リターンの平均
mret = C.resample("ME").last().pct_change()
seas = pd.DataFrame(index=mret.index, columns=mret.columns, dtype=float)
for d in mret.index:
    past = mret[(mret.index.month == d.month) & (mret.index < d) & (mret.index >= d - pd.DateOffset(years=5, days=5))]
    seas.loc[d] = past.mean()
F["season"] = seas.reindex(days, method="ffill").shift(-0)  # 判断日の月の値（その月の過去平均）


def feat_at(name, s):
    return F[name].iloc[s]


# ---------- 候補ルール（文献8つ＋新しい法則） ----------
def rank_rule(name, ascending):
    return lambda s: feat_at(name, s), ascending


CANDS = {
    "文献1 52週高値に近い株": rank_rule("near_52wh", False),
    "文献2 6か月の勢い": rank_rule("mom_6m", False),
    "文献3 12か月の勢い": rank_rule("mom_12m", False),
    "文献4 1か月で下げた株の戻り": rank_rule("ret_1m", True),
    "文献5 業種の勢い": rank_rule("ind_mom_6m", False),
    "文献6 同じ月の季節性": rank_rule("season", False),
    "文献7 宝くじ型を避ける（1か月の最大上昇が小さい）": rank_rule("max_1m", True),
    "文献8 夜間に上がる株": rank_rule("overnight_1m", False),
    # 今回の結果から作った新しい法則：12か月で強い上位50銘柄のうち、直近1週間で最も下げた10銘柄（勢いの押し目）
    "新1 勢いのある株の押し目": (lambda s: (lambda m, r: r[m.nlargest(50).index])(feat_at("mom_12m", s).dropna(),
                                                                   feat_at("ret_5d", s)), True),
    # 新しい法則：出来高が急増していない（注目されていない）中で、12か月で強い株（注目の逆）
    "新2 注目されていない勢い株": (lambda s: (lambda v, m: m[v[v < v.median()].index])(feat_at("volu_ratio", s).dropna(),
                                                                     feat_at("mom_12m", s)), False),
}
FEATS = list(F.keys())


def eligible(s):
    return added[added <= days[s]].index


def ml_scores(train_weeks, pred_week):
    """機械学習（決定木の集まり）で来週のS&P500との差を予想。学習は予想する週より前のデータだけ"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    key = tuple(train_weeks[[0, -1]])
    if ml_scores.cache.get("key") != key:
        X, y = [], []
        for w in train_weeks:
            s = SIG[w]
            el = eligible(s)
            df = pd.DataFrame({f: feat_at(f, s)[el] for f in FEATS})
            df["y"] = WR.loc[w, el] - SPYW[w]
            df = df.dropna()
            # 週ごとに順位へ直す（相場全体の上下を消す）
            X.append(df[FEATS].rank(pct=True))
            y.append(df["y"].rank(pct=True))
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
        m.fit(pd.concat(X), pd.concat(y))
        ml_scores.cache = {"key": key, "m": m}
    s = SIG[pred_week]
    el = eligible(s)
    df = pd.DataFrame({f: feat_at(f, s)[el] for f in FEATS}).dropna()
    return pd.Series(ml_scores.cache["m"].predict(df.rank(pct=True)), index=df.index)


ml_scores.cache = {}


def run(name, wks):
    rows, prev = [], set()
    for w in wks:
        s = SIG[w]
        if name == "新3 機械学習":
            yr = w.year
            train = WR.index[(WR.index < pd.Timestamp(f"{yr}-01-01")) & (WR.index >= pd.Timestamp("2016-01-01"))]
            if len(train) < 100:
                continue
            v = ml_scores(train, w)
            pick = v.nlargest(TOPN).index
        else:
            fn, asc = CANDS[name]
            v = fn(s)
            v = v[v.index.intersection(eligible(s))].dropna()
            if len(v) < TOPN:
                continue
            pick = (v.nsmallest(TOPN) if asc else v.nlargest(TOPN)).index
        r = WR.loc[w, pick].mean()
        turn = 1 - len(prev & set(pick)) / TOPN
        prev = set(pick)
        rows.append(dict(week=w, port=r - COST * turn, spy=SPYW[w], turnover=turn))
    return pd.DataFrame(rows).set_index("week")


def evaluate(d):
    ex = d.port - d.spy
    b, a = np.polyfit(d.spy, d.port, 1)                 # ポートフォリオ ＝ a ＋ b × S&P500
    resid = d.port - (a + b * d.spy)
    t_a = a / (resid.std(ddof=2) / np.sqrt(len(d)))
    p_a = 2 * sps.t.sf(abs(t_a), len(d) - 2)
    t_e, p_e = sps.ttest_1samp(ex, 0)
    return dict(weeks=len(d), win=(ex > 0).mean(), ex_year=ex.mean() * 52, p_ex=p_e, beta=b, alpha_year=a * 52,
                t_alpha=t_a, p_alpha=p_a, turnover=d.turnover.mean(), cum_ex=(ex * 100_000).sum())


names = list(CANDS) + ["新3 機械学習"]
if MODE == "explore":
    wks = [w for w in WR.index if w < EXPLORE_END]
    res = []
    for n in names:
        d = run(n, wks)
        d.to_csv(OUT / f"explore_{n.split()[0]}.csv")
        res.append(dict(name=n, **evaluate(d)))
    df = pd.DataFrame(res).sort_values("t_alpha", ascending=False)
    order = df.p_alpha.sort_values().index
    run_, adj = 0.0, {}
    for k, i in enumerate(order):
        run_ = max(run_, min(1.0, (len(order) - k) * df.p_alpha[i]))
        adj[i] = run_
    df["p_alpha_holm"] = pd.Series(adj)
    # 頑健さのチェック（結果を見る前に決めた基準）
    covid = (pd.Timestamp("2020-02-15"), pd.Timestamp("2020-04-30"))
    blocks = [("2016-01-01", "2018-01-01"), ("2018-01-01", "2020-01-01"), ("2020-01-01", "2022-01-01")]
    ex_covid, blk = {}, {}
    for n in names:
        d = pd.read_csv(OUT / f"explore_{n.split()[0]}.csv", index_col=0, parse_dates=True)
        nc = d[(d.index < covid[0]) | (d.index > covid[1])]
        ex_covid[n] = evaluate(nc)["alpha_year"]
        blk[n] = sum(len(x) >= 20 and evaluate(x)["alpha_year"] > 0 for x in (d[(d.index >= a) & (d.index < b)] for a, b in blocks))
    df["alpha_year_excl_covid"] = df.name.map(ex_covid)
    df["blocks_positive"] = df.name.map(blk)
    df.to_csv(OUT / "explore_summary.csv", index=False, encoding="utf-8-sig")
    # 事前に決めた基準：アルファがプラス、コロナ期間を除いてもプラス、3期間のうち2つ以上でプラス。その中でアルファのt値の上位2つ
    ok = df[(df.alpha_year > 0) & (df.alpha_year_excl_covid > 0) & (df.blocks_positive >= 2)]
    sel = ok.head(2).name.tolist()
    json.dump({"selected": sel, "rule": "探索期間（2016〜2021年）でアルファ>0、コロナ期間（2020/2/15〜4/30）除外でもアルファ>0、"
               "2年ごとの3期間のうち2つ以上でアルファ>0。その中でアルファのt値の上位2つ", "n_candidates": len(names)},
              open(OUT / "selection.json", "w"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    print("選んだ2つ:", sel)
elif MODE == "confirm":
    sel = json.load(open(OUT / "selection.json"))["selected"]
    wks = [w for w in WR.index if w >= EXPLORE_END]
    res = []
    for n in sel:
        d = run(n, wks)
        d.to_csv(OUT / f"confirm_{n.split()[0]}.csv")
        res.append(dict(name=n, **evaluate(d)))
    df = pd.DataFrame(res)
    df["p_alpha_holm"] = np.minimum(1, df.p_alpha.sort_values().values * np.arange(len(df), 0, -1))[np.argsort(np.argsort(df.p_alpha.values))]
    df.to_csv(OUT / "confirm_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
