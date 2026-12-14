#!/usr/bin/env python3
"""惜しい7つの組み合わせ（組み合わせ方は2021年までのデータだけで決める。2022年以降は参考）
R1 7つに資金を均等に分ける / R2 21ペアのうち2016〜2021年でアルファのt値が最大のペアを半分ずつ / R3 7指標の順位の平均で上位10銘柄
python combo.py <価格フォルダ>
"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.argv = [str(HERE / "fundamentals.py"), sys.argv[1], "lib"]
g = {"__file__": str(HERE / "fundamentals.py"), "__name__": "combo"}
exec((HERE / "fundamentals.py").read_text(encoding="utf-8"), g)
g = g["g"]   # fundamentals.py の中の、株価・評価の道具一式
fa, evaluate, WR = g["feat_at"], g["evaluate"], g["WR"]
P, Fc = g["PRICE_CANDS"], g["CANDS"]
SEVEN = {"季節性": P["文献6 同じ月の季節性"], "6か月の勢い": P["文献2 6か月の勢い"],
         "質と割安": Fc["新1 質と割安の合成"], "利益の質": Fc["文献4 利益の質（利益と現金のずれが小さい）"],
         "稼ぐ力": Fc["文献3 稼ぐ力（粗利÷総資産）"], "CF割安": Fc["文献7 割安（営業キャッシュフロー÷時価総額）"],
         "投資を控える": Fc["文献5 投資を控えている（総資産の伸びが小さい）"]}
SIG = [("season", False), ("mom_6m", False), ("ey", False), ("gpa", False), ("accr", True), ("cfy", False), ("agr", True)]


def composite(s):
    ranks = [fa(k, s).rank(pct=True, ascending=not asc) for k, asc in SIG]   # 良い方向ほど1に近い
    m = pd.concat(ranks, axis=1)
    return m.mean(axis=1).where(m.notna().sum(axis=1) >= 5)


g["CANDS"] = {**SEVEN, "R3 7指標の総合点": (composite, False)}
wks = [w for w in WR.index if w >= pd.Timestamp("2016-01-01")]
series = {n: g["run"](n, wks) for n in g["CANDS"]}
EX = pd.Timestamp("2022-01-01")
ret = pd.DataFrame({n: d.port for n, d in series.items()})
spy = series["利益の質"].spy
ex_part = ret.index < EX
# R2：探索期間だけでペアを選ぶ
best, bt = None, -9
for a, b in itertools.combinations(SEVEN, 2):
    d = pd.DataFrame({"port": ret[[a, b]].mean(axis=1), "spy": spy, "turnover": 0})[ex_part].dropna()
    t = evaluate(d)["t_alpha"]
    if t > bt:
        best, bt = (a, b), t
ret["R1 7つに均等"] = ret[list(SEVEN)].mean(axis=1)
ret[f"R2 {best[0]}＋{best[1]}"] = ret[list(best)].mean(axis=1)
rows = []
for n in ret.columns:
    for ph, m in [("探索〜2021", ex_part), ("参考2022〜", ~ex_part)]:
        d = pd.DataFrame({"port": ret[n], "spy": spy, "turnover": 0})[m].dropna()
        e = evaluate(d)
        rows.append(dict(name=n, phase=ph, weeks=e["weeks"], ex_year=e["ex_year"], beta=e["beta"],
                         alpha_year=e["alpha_year"], t_alpha=e["t_alpha"], p_alpha=e["p_alpha"]))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))
print("\n探索期間の相関（S&P500との差どうし）")
print(ret[list(SEVEN)][ex_part].sub(spy[ex_part], axis=0).corr().round(2).to_string())
o = HERE / "results" / "combo"
o.mkdir(exist_ok=True, parents=True)
out.to_csv(o / "combo_summary.csv", index=False, encoding="utf-8-sig")
ret.assign(spy=spy).to_csv(o / "combo_weekly.csv")
