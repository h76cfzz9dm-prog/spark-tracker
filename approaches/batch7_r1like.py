#!/usr/bin/env python3
"""負けの共通項から出した論理で、R1に近い投資法を作る（結果を見る前に決めた手順）
材料：これまでの株の方法（裏・機械学習を除く）のうち、2016〜2021年で アルファ>0、毎週の入れ替え<20%、ベータ≥0.9 のもの。
      ヒステリシス版・月1回版は、元の方法が条件を満たさないときだけ加える（同じ指標の重複を避ける）
A 全部を均等 / B 値動きが互いに似ていない8つ（探索期間の相関で順に選ぶ）/ C 利益の質を軸に、似ていない順に7つ / D 決算系だけ均等
python batch7_r1like.py <価格フォルダ>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
SRC = sys.argv[1]
B6 = {"__file__": str(HERE / "batch6_hyst.py"), "__name__": "lib"}
sys.argv = [str(HERE / "batch6_hyst.py"), SRC, "lib"]
exec((HERE / "batch6_hyst.py").read_text(encoding="utf-8").split('CANDS = {f"{m}版')[0], B6)
g, POOL, run2, evaluate = B6["g"], B6["POOL"], B6["run2"], B6["evaluate"]
D = pd.read_csv(HERE / "results" / "meta_methods.csv")
D = D[D.group != "裏"]
okD = D[(D.alpha_year > 0) & (D.turnover < 0.2) & (D.beta >= 0.9)]
H = pd.read_csv(HERE / "results" / "batch6" / "explore_summary.csv")
okH = H[(H.alpha_year > 0) & (H.turnover < 0.2) & (H.beta >= 0.9)].copy()
okH["base"] = okH.name.str[3:]
okH = okH[~okH.base.isin({f"{r.group}:{r.name}" for r in okD.itertuples()})]
okH = okH.sort_values("t_alpha", ascending=False).drop_duplicates("base")
kind = dict(zip(D.group + ":" + D.name, D.kind))
wks = [w for w in g["WR"].index if w >= pd.Timestamp("2016-01-01")]
ser = {}
for r in okD.itertuples():
    g["CANDS"] = {r.name: POOL[r.group][r.name]}
    ser[f"{r.group}:{r.name}"] = g["run"](r.name, wks).port
for r in okH.itertuples():
    grp, nm = r.base.split(":", 1)
    fn, asc = POOL[grp][nm]
    ser[r.name] = run2(fn, asc, wks, r.name[0]).port
    kind[r.name] = kind.get(r.base, "株価系")
P = pd.DataFrame(ser)
spy = g["SPYW"].reindex(P.index)
EX = P.index < pd.Timestamp("2022-01-01")
exr = P[EX].sub(spy[EX], axis=0)
corr = exr.corr()
tE = {c: evaluate(pd.DataFrame({"port": P[c], "spy": spy, "turnover": 0})[EX].dropna())["t_alpha"] for c in P}


def greedy(start, n):
    sel = [start]
    while len(sel) < n:
        rest = [c for c in P.columns if c not in sel]
        sel.append(min(rest, key=lambda c: corr.loc[c, sel].mean()))
    return sel


accr = [c for c in P.columns if "利益の質（利益と現金のずれが小さい）" in c][0]
SETS = {"A 条件を満たした全部": list(P.columns),
        "B 値動きが似ていない8つ": greedy(max(tE, key=tE.get), 8),
        "C 利益の質を軸に7つ": greedy(accr, 7),
        "D 決算系だけ": [c for c in P.columns if kind.get(c) == "決算系"]}
w = pd.read_csv(HERE / "results" / "combo" / "combo_weekly.csv", index_col=0, parse_dates=True)
rows = []
for n, cols in list(SETS.items()) + [("（比較）R1", None)]:
    x = P[cols].mean(axis=1) if cols else w["R1 7つに均等"].reindex(P.index)
    for ph, m in [("2016〜2021", EX), ("2022〜（参考）", ~EX)]:
        e = evaluate(pd.DataFrame({"port": x, "spy": spy, "turnover": 0})[m].dropna())
        rows.append(dict(name=n, phase=ph, n=len(cols) if cols else 7, ex_year=e["ex_year"], beta=e["beta"],
                         alpha_year=e["alpha_year"], t_alpha=e["t_alpha"], p_alpha=e["p_alpha"]))
out = pd.DataFrame(rows)
OUT = HERE / "results" / "batch7"
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "r1like_summary.csv", index=False, encoding="utf-8-sig")
json.dump({k: v for k, v in SETS.items()}, open(OUT / "r1like_sets.json", "w"), ensure_ascii=False, indent=1)
P.assign(spy=spy).to_csv(OUT / "materials_weekly.csv")
pd.set_option("display.width", 250)
print("材料の数:", P.shape[1], "（元の方法", len(okD), "、ヒステリシス・月1回版", len(okH), "）")
print(out.round(3).to_string(index=False))
for k in ["B 値動きが似ていない8つ", "C 利益の質を軸に7つ"]:
    print(k, ":", [c.split(":", 1)[-1][:18] for c in SETS[k]])
