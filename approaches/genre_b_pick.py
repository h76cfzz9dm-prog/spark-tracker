"""B（値動きが似ていない8つの仕組み）の合成点で、5ジャンルの中から最新日の上位銘柄を出す
8つそれぞれで順位（0〜1、良い方が1）をつけ、平均したものを合成点とする。車関連は除く（genre30.genres() の時点で除外済み）"""
import sys, json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
SETS = json.load(open(ROOT / "approaches/results/batch7/r1like_sets.json", encoding="utf-8"))
HIST = len(sys.argv) > 2 and sys.argv[2] == "hist"
sys.argv = [str(ROOT / "approaches/batch6_hyst.py"), sys.argv[1], "lib"]
ns = {"__file__": str(ROOT / "approaches/batch6_hyst.py"), "__name__": "lib"}
exec((ROOT / "approaches/batch6_hyst.py").read_text(encoding="utf-8").split('CANDS = {f"{m}版')[0], ns)
g, POOL = ns["g"], ns["POOL"]
sys.path.insert(0, str(ROOT / "paper"))
import genre30 as G
gm = {t: k for k, m in G.genres().items() for t in m}
s = len(g["days"]) - 1
el = set(g["eligible"](s))
cols = {}
for m in SETS["B 値動きが似ていない8つ"]:
    mode = m[0] if m[:2] in ("H版", "M版") else "N"
    grp, nm = (m[3:] if mode != "N" else m).split(":", 1)
    fn, asc = POOL[grp][nm]
    v = fn(s)
    v = v[v.index.isin(el)].dropna()
    cols[nm] = v.rank(pct=True, ascending=not asc)
df = pd.DataFrame(cols)
df["合成点"] = df.mean(axis=1, skipna=True)
df["使えた数"] = df.drop(columns="合成点").notna().sum(axis=1)
df["ジャンル"] = df.index.map(gm)
out = df[df["ジャンル"].notna() & (df["使えた数"] >= 6)].sort_values("合成点", ascending=False)
print("判断日:", g["days"][s].date(), " 候補:", len(out))
pd.set_option("display.width", 250)
print(out.round(2).head(15).to_string())
out.round(3).to_csv(ROOT / "approaches/results/genre_b_scores.csv", encoding="utf-8-sig")

# 過去の成績：同じ作り方（毎月末、5ジャンルの中から合成点の上位5、車関連除く）で、6か月以内に+30%／−20%のどちらが先か
if HIST:
    import numpy as np, scipy.stats as sps
    C, days = g["C"], g["days"]
    me = pd.Series(days, index=days).groupby(days.to_period("M")).last()
    rows = []
    for d in me[(me >= "2016-01-01") & (me <= "2026-06-30")]:
        s = days.get_loc(d); el = set(g["eligible"](s))
        mem = [t for t in gm if t in el and t in C.columns]
        cols = {}
        for m in SETS["B 値動きが似ていない8つ"]:
            mode = m[0] if m[:2] in ("H版", "M版") else "N"
            grp, nm = (m[3:] if mode != "N" else m).split(":", 1)
            fn, asc = POOL[grp][nm]
            v = fn(s); v = v[v.index.isin(el)].dropna()
            cols[nm] = v.rank(pct=True, ascending=not asc)
        sc = pd.DataFrame(cols); ok = sc.notna().sum(axis=1) >= 6
        sc = sc[ok].mean(axis=1).reindex(mem).dropna()
        top = set(sc.nlargest(5).index)
        for t in mem:
            x = C[t].dropna()
            if d not in x.index: continue
            w, ret, _ = G.race(x, x.index.get_loc(d))
            if w in (0, 1, None):
                rows.append(dict(d=d, t=t, pick=t in top, win=w, ret=ret))
    h = pd.DataFrame(rows); h["phase"] = np.where(h.d < "2022-01-01", "探索", "確認")
    for ph, x in h.groupby("phase"):
        a, b = x[x.pick], x[~x.pick]
        print(ph, f"B上位5: 勝ち{(a.win==1).mean():.0%} 負け{(a.win==0).mean():.0%} 平均{a.ret.mean():+.1%} (n={len(a)}) / ジャンル全体: 勝ち{(x.win==1).mean():.0%} 負け{(x.win==0).mean():.0%} 平均{x.ret.mean():+.1%}",
              " p(勝率が上)=%.2f" % sps.binomtest(int((a.win==1).sum()), len(a), (x.win==1).mean(), alternative="greater").pvalue)
