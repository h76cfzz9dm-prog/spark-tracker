#!/usr/bin/env python3
"""組み合わせを大量に作って試す（結果を見る前に決めた手順）
材料：株価系10＋決算系10（機械学習を除く）
F1 ペアに資金を半分ずつ（190）/ F2 3つ組に3等分（1140）/ F3 単一指標16個から2つの順位を平均して上位10銘柄（120）
選び方：2016〜2021年で S&P500との差>0、アルファ>0、コロナ期間除外でもアルファ>0、3期間中2つ以上でアルファ>0 を満たすもののうち、
アルファのt値の上位5つ。2022年以降はその5つをホルム法（5件分）で判定。全件の「探索のt値」と「2022年以降のt値」の相関も出す
"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.argv = [str(HERE / "fundamentals.py"), sys.argv[1], "lib"]
G = {"__file__": str(HERE / "fundamentals.py"), "__name__": "combo2"}
exec((HERE / "fundamentals.py").read_text(encoding="utf-8"), G)
g = G["g"]
fa, evaluate, WR = g["feat_at"], g["evaluate"], g["WR"]
P = {f"株{k}": v for k, v in g["PRICE_CANDS"].items()}
Fc = {f"決{k}": v for k, v in g["CANDS"].items()}
BASE = {**P, **Fc}
SIMPLE = {  # 単一の指標で選ぶもの：名前 → (指標, 小さい方が良いか)
    **{f"株{k}": v for k, v in {"文献1 52週高値に近い株": ("near_52wh", False), "文献2 6か月の勢い": ("mom_6m", False),
       "文献3 12か月の勢い": ("mom_12m", False), "文献4 1か月で下げた株の戻り": ("ret_1m", True), "文献5 業種の勢い": ("ind_mom_6m", False),
       "文献6 同じ月の季節性": ("season", False), "文献7 宝くじ型を避ける（1か月の最大上昇が小さい）": ("max_1m", True),
       "文献8 夜間に上がる株": ("overnight_1m", False)}.items()},
    **{f"決{k}": v for k, v in {"文献1 割安（利益÷時価総額）": ("ey", False), "文献2 割安（純資産÷時価総額）": ("bm", False),
       "文献3 稼ぐ力（粗利÷総資産）": ("gpa", False), "文献4 利益の質（利益と現金のずれが小さい）": ("accr", True),
       "文献5 投資を控えている（総資産の伸びが小さい）": ("agr", True), "文献6 借金が少ない": ("lev", True),
       "文献7 割安（営業キャッシュフロー÷時価総額）": ("cfy", False), "文献8 決算後の勢い（前年同期より利益が伸びた）": ("sue", False)}.items()}}
assert all(k in BASE for k in SIMPLE), [k for k in SIMPLE if k not in BASE]


def comp(a, b):
    (fa_, aa), (fb, ab) = SIMPLE[a], SIMPLE[b]
    return (lambda s: (fa(fa_, s).rank(pct=True, ascending=not aa) + fa(fb, s).rank(pct=True, ascending=not ab)) / 2, False)


wks = [w for w in WR.index if w >= pd.Timestamp("2016-01-01")]
g["CANDS"] = dict(BASE)
port = {}
for n in BASE:
    d = g["run"](n, wks)
    port[n], spy = d.port, d.spy
pairs3 = list(itertools.combinations(SIMPLE, 2))
for a, b in pairs3:
    n = f"F3 {a.split()[0]}{a.split()[1]}×{b.split()[0]}{b.split()[1]}"
    g["CANDS"] = {n: comp(a, b)}
    port[n] = g["run"](n, wks).port
P_ = pd.DataFrame(port)
spy = g["SPYW"].reindex(P_.index)
combos = {}
for a, b in itertools.combinations(BASE, 2):
    combos[f"F1 {a.split()[0]}＋{b.split()[0]}"] = P_[[a, b]].mean(axis=1)
for a, b, c in itertools.combinations(BASE, 3):
    combos[f"F2 {a.split()[0]}＋{b.split()[0]}＋{c.split()[0]}"] = P_[[a, b, c]].mean(axis=1)
for n in P_.columns:
    if n.startswith("F3"):
        combos[n] = P_[n]
EX = P_.index < pd.Timestamp("2022-01-01")
COV = (P_.index >= pd.Timestamp("2020-02-15")) & (P_.index <= pd.Timestamp("2020-04-30"))
BL = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in [("2016-01-01", "2018-01-01"), ("2018-01-01", "2020-01-01"), ("2020-01-01", "2022-01-01")]]


def ev(x, m):
    return evaluate(pd.DataFrame({"port": x[m], "spy": spy[m], "turnover": 0}).dropna())


rows = []
for n, x in combos.items():
    e, c = ev(x, EX), ev(x, ~EX)
    rows.append(dict(name=n, ex_explore=e["ex_year"], alpha_explore=e["alpha_year"], t_explore=e["t_alpha"],
                     alpha_nocovid=ev(x, EX & ~COV)["alpha_year"],
                     blocks=sum(ev(x, (P_.index >= a) & (P_.index < b))["alpha_year"] > 0 for a, b in BL),
                     ex_2022=c["ex_year"], alpha_2022=c["alpha_year"], t_2022=c["t_alpha"], p_2022=c["p_alpha"]))
df = pd.DataFrame(rows).sort_values("t_explore", ascending=False)
ok = df[(df.ex_explore > 0) & (df.alpha_explore > 0) & (df.alpha_nocovid > 0) & (df.blocks >= 2)]
sel = ok.head(5).copy()
o = sel.p_2022.sort_values().index
run_, adj = 0.0, {}
for k, i in enumerate(o):
    run_ = max(run_, min(1, (len(o) - k) * sel.p_2022[i])); adj[i] = run_
sel["p_holm5"] = pd.Series(adj)
out = HERE / "results" / "combo"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "combo2_all.csv", index=False, encoding="utf-8-sig")
sel.to_csv(out / "combo2_selected.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print("組み合わせの数:", len(df), " 探索の基準を満たした数:", len(ok))
print(sel.round(3).to_string(index=False))
print("全件：探索のt値と2022年以降のt値の相関 =", round(df.t_explore.corr(df.t_2022), 3))
print("基準を満たした組の2022年以降のアルファ 中央値:", round(ok.alpha_2022.median(), 3), " 全件の中央値:", round(df.alpha_2022.median(), 3))
