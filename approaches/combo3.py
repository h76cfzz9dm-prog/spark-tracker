#!/usr/bin/env python3
"""組み合わせる数を増やす（k=1〜20）。手順は結果を見る前に決めた：
材料20個（株価系10＋決算系10、機械学習除く）。各kで全通り（3,000超なら無作為に3,000通り、乱数0）に資金を均等に分ける。
見るもの：各kの2022年以降のアルファ（中央値）、ブレ（S&P500との差の週ごとの標準偏差）、2021年までの基準を満たした組の2022年以降、
探索のt値と2022年以降のt値の相関。理論値：平均相関ρのとき、ブレは √(ρ + (1−ρ)/k) 倍になる
python combo3.py <価格フォルダ>
"""
import sys, itertools, math
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "combo"
base_file = OUT / "base_weekly.csv"
if not base_file.exists():
    sys.argv = [str(HERE / "fundamentals.py"), sys.argv[1], "lib"]
    G = {"__file__": str(HERE / "fundamentals.py"), "__name__": "combo3"}
    exec((HERE / "fundamentals.py").read_text(encoding="utf-8"), G)
    g = G["g"]
    BASE = {**{f"株{k}": v for k, v in g["PRICE_CANDS"].items()}, **{f"決{k}": v for k, v in g["CANDS"].items()}}
    g["CANDS"] = BASE
    wks = [w for w in g["WR"].index if w >= pd.Timestamp("2016-01-01")]
    res = {n: g["run"](n, wks) for n in BASE}
    df = pd.DataFrame({n: d.port for n, d in res.items()})
    df["SPY"] = g["SPYW"].reindex(df.index)
    df.to_csv(base_file)
B = pd.read_csv(base_file, index_col=0, parse_dates=True)
spy = B.pop("SPY").values
names = list(B.columns)
R = B.values                                   # 週×20
idx = B.index
EX = idx < pd.Timestamp("2022-01-01")
COV = (idx >= pd.Timestamp("2020-02-15")) & (idx <= pd.Timestamp("2020-04-30"))
BL = [(idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b)) for a, b in [("2016-01-01", "2018-01-01"), ("2018-01-01", "2020-01-01"), ("2020-01-01", "2022-01-01")]]


def reg(Y, m):
    """Y: 週×組。S&P500への回帰で年率アルファとt値（まとめて計算）"""
    y, x = Y[m], spy[m]
    X = np.c_[np.ones(m.sum()), x]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    se = np.sqrt((res ** 2).sum(0) / (len(x) - 2) * np.linalg.inv(X.T @ X)[0, 0])
    return coef[0] * 52, coef[0] / se, (y - x[:, None]).mean(0) * 52


rng = np.random.default_rng(0)
rows = []
for k in range(1, 21):
    tot = math.comb(20, k)
    if tot <= 3000:
        subs = [np.array(c) for c in itertools.combinations(range(20), k)]
    else:
        subs = list({tuple(sorted(rng.choice(20, k, replace=False))) for _ in range(6000)})[:3000]
        subs = [np.array(c) for c in subs]
    M = np.zeros((20, len(subs)))
    for j, c in enumerate(subs):
        M[c, j] = 1 / k
    Y = R @ M
    a_e, t_e, x_e = reg(Y, EX)
    a_nc, _, _ = reg(Y, EX & ~COV)
    blocks = sum((reg(Y, b)[0] > 0).astype(int) for b in BL)
    a_c, t_c, x_c = reg(Y, ~EX)
    te = (Y - spy[:, None])[~EX].std(0) * np.sqrt(52)
    ok = (x_e > 0) & (a_e > 0) & (a_nc > 0) & (blocks >= 2)
    best = np.argmax(np.where(ok, t_e, -9)) if ok.any() else None
    rows.append(dict(k=k, combos=len(subs), pass_explore=int(ok.sum()),
                     alpha2022_median=np.median(a_c), alpha2022_pass_median=np.median(a_c[ok]) if ok.any() else np.nan,
                     share_t196=(t_c > 1.96).mean(), te2022_median=np.median(te),
                     corr_explore_2022=np.corrcoef(t_e, t_c)[0, 1] if len(subs) > 2 else np.nan,
                     best_name="＋".join(names[i].split()[0] for i in subs[best]) if best is not None else "",
                     best_alpha2022=a_c[best] if best is not None else np.nan, best_t2022=t_c[best] if best is not None else np.nan))
df = pd.DataFrame(rows)
ex_s = (B.values - spy[:, None])[EX]
rho = (np.corrcoef(ex_s.T).sum() - 20) / (20 * 19)
df["theory_te_ratio"] = np.sqrt(rho + (1 - rho) / df.k)
df.to_csv(OUT / "combo3_by_k.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 260)
print("材料どうしの平均相関（S&P500との差、2021年まで）:", round(rho, 3))
print(df.drop(columns=["best_name"]).round(3).to_string(index=False))
print(df[["k", "best_name"]].to_string(index=False))
