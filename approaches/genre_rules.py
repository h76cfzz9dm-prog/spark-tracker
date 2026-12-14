"""ジャンルの中で理論（ルール）を当てはめて選ぶと、+30%に先に届く割合が上がるか（結果を見る前に決めた手順）
毎月末、各ジャンルの採用済み銘柄から、ルールの上位3銘柄を選ぶ。勝ち負けは paper/genre30.py と同じ（6か月以内に+30%／−20%）
探索：2016〜2021年、確認：2022年〜（2026年6月まで）。比べる相手は、同じ月のジャンル全銘柄の勝率
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.stats as sps
HERE = Path(__file__).resolve().parent
sys.argv = [str(HERE / "fundamentals.py"), sys.argv[1], "lib"]
G = {"__file__": str(HERE / "fundamentals.py"), "__name__": "gr"}
exec((HERE / "fundamentals.py").read_text(encoding="utf-8"), G)
g = G["g"]
sys.path.insert(0, str(HERE.parent / "paper"))
import genre30 as G30
C, days, fa, elig = g["C"], g["days"], g["feat_at"], g["eligible"]
R = lambda k, s, asc: fa(k, s).rank(pct=True, ascending=not asc)
RULES = {
    "利益の質": lambda s: R("accr", s, True),
    "質と割安": lambda s: (R("gpa", s, False) + R("ey", s, False)) / 2,
    "12か月で最も弱い": lambda s: R("mom_12m", s, True),
    "6か月の勢い": lambda s: R("mom_6m", s, False),
    "値動きが大きい": lambda s: R("vol_60d", s, False),
}
GEN = G30.genres()
me = pd.Series(days, index=days).groupby(days.to_period("M")).last()
rows = []
for d in me[(me >= "2016-01-01") & (me <= "2026-06-30")]:
    s = days.get_loc(d)
    el = set(elig(s))
    for gname, mem in GEN.items():
        cand = [t for t in mem if t in el and t in C.columns]
        if len(cand) < 5:
            continue
        outcome = {}
        for t in cand:
            w, ret, _ = G30.race(C[t].dropna().loc[:], C[t].dropna().index.get_loc(d)) if d in C[t].dropna().index else ("x", 0, None)
            if w in (0, 1, None):
                outcome[t] = (w, ret)
        base = pd.Series(outcome)
        for rn, fn in RULES.items():
            sc = fn(s).reindex(cand).dropna()
            for t in sc.nlargest(3).index:
                if t in outcome:
                    rows.append(dict(d=d, genre=gname, rule=rn, t=t, win=outcome[t][0], ret=outcome[t][1]))
        bw = pd.Series({k: v[0] for k, v in outcome.items()}); br = pd.Series({k: v[1] for k, v in outcome.items()})
        rows.append(dict(d=d, genre=gname, rule="（基準）全銘柄", t="*", win=np.nan, base_win=(bw == 1).mean(), base_lose=(bw == 0).mean(), base_ret=br.mean(), base_n=len(bw)))
df = pd.DataFrame(rows)
df["phase"] = np.where(df.d < "2022-01-01", "探索", "確認")
B = df[df.rule == "（基準）全銘柄"].groupby(["genre", "phase"])[["base_win", "base_lose", "base_ret"]].mean()
bs = B.base_win
out = []
for (gname, rn, ph), x in df[df.rule != "（基準）全銘柄"].groupby(["genre", "rule", "phase"]):
    k, n = int((x.win == 1).sum()), len(x)
    b = bs[(gname, ph)]
    out.append(dict(genre=gname, rule=rn, phase=ph, n=n, win=k / n, base=b, diff=k / n - b,
                    lose=(x.win == 0).mean(), base_lose=B.loc[(gname, ph), "base_lose"], ret=x.ret.mean(), base_ret=B.loc[(gname, ph), "base_ret"],
                    t_ret=sps.ttest_1samp(x.ret - B.loc[(gname, ph), "base_ret"], 0).statistic, p=sps.binomtest(k, n, b, alternative="greater").pvalue))
o = pd.DataFrame(out)
o.to_csv(HERE / "results" / "genre_rules.csv", index=False, encoding="utf-8-sig")
o["ret_diff"] = o.ret - o.base_ret
pv = o.pivot_table(index=["genre", "rule"], columns="phase", values=["win", "base", "lose", "base_lose", "ret_diff"]).round(3)
pd.set_option("display.width", 220)
print(pv.to_string())
ex = o[o.phase == "探索"].set_index(["genre", "rule"])
sel = ex[(ex["diff"] > 0) & (ex.p < 0.05)].index.tolist()
print("\n探索で基準を上回った（p<0.05）組:", sel)
cf = o[o.phase == "確認"].set_index(["genre", "rule"])
for k in sel:
    print(k, "確認:", f"勝率{cf.loc[k, 'win']:.0%} 基準{cf.loc[k, 'base']:.0%} p={cf.loc[k, 'p']:.2f}")
