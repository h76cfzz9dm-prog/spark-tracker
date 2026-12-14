#!/usr/bin/env python3
"""市場の心理を突く11案（結果を見る前に決めた候補と手順）。仕組みは discovery.py と同じ（毎週10銘柄、往復0.2%、探索2016〜2021年・確認2022年〜）
選び方：S&P500との差>0、アルファ>0、コロナ期間除外でもアルファ>0、3期間中2つ以上でアルファ>0 を満たすうち t値の上位3つを確認
python batch4_psych.py <価格フォルダ> explore|confirm
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
SRC, MODE = sys.argv[1], sys.argv[2]
sys.argv = [str(HERE / "fundamentals.py"), SRC, "lib"]
G = {"__file__": str(HERE / "fundamentals.py"), "__name__": "batch4"}
exec((HERE / "fundamentals.py").read_text(encoding="utf-8"), G)
g = G["g"]
F, C, V, days, stocks = g["F"], g["C"], g["V"], g["days"], g["stocks"]
RAW = G["RAW"].reindex(columns=C.columns)
ret = C.pct_change()
OUT = HERE / "results" / "batch4"
OUT.mkdir(parents=True, exist_ok=True)

# ① 含み益：1年の出来高で重みを付けた平均の値段（買われた平均値段の代わり）と今の株価の差
rp = (V * C).rolling(252).sum() / V.rolling(252).sum()
F["cgo"] = (C - rp) / C
# ②③④ 決算書の提出日（四半期の利益の伸び sue は提出から60営業日だけ値がある）
su = G["su"]
su_ = su.assign(fi=(su.filed - pd.Timestamp("1970-01-01")).dt.days.astype(float))
fd = su_.pivot_table(index="filed", columns="ticker", values="fi", aggfunc="max")
fd = fd.reindex(days.union(fd.index)).ffill().reindex(days).reindex(columns=C.columns).shift(1)   # 提出日の翌日から使う
wkday = (fd + 3) % 7                                                       # 1970-01-01 は木曜（3）
cnt = su_.groupby("fi").size()
busy = fd.apply(lambda col: col.map(cnt))
good = F["sue"] > 0
F["fri_good"] = F["sue"].where(good & (wkday == 4))
F["busy_good"] = F["sue"].where(good & (busy >= cnt.quantile(0.75)))
F["quiet_good"] = (F["sue"].rank(axis=1, pct=True) - F["volu_ratio"].rank(axis=1, pct=True)).where(good)
# ⑤ 50ドル刻みの節目を直近5日で上抜けた（実際の株価で判定）
cross = (np.floor(RAW / 50) > np.floor(RAW.shift(5) / 50)) & (RAW > 0)
F["round"] = (cross.astype(float) + F["mom_6m"].rank(axis=1, pct=True) * 1e-3).where(cross)
# ⑥ 最高値（データの期間内）を直近5日で更新した
ath = (C >= C.cummax()).rolling(5).max() > 0
F["ath"] = F["mom_12m"].where(ath)
# ⑦ 1年の安値から5%以内で、出来高が急増
F["capit"] = F["volu_ratio"].where(C / C.rolling(252).min() <= 1.05)
# ⑧ 連続で下げた日数
dn = (ret < 0).astype(int)
a = dn.values.astype(float); st = np.zeros_like(a)
for i in range(1, len(a)):
    st[i] = (st[i - 1] + 1) * a[i]
F["streak"] = pd.DataFrame(st, index=dn.index, columns=dn.columns).where(C.notna())
# ⑨ 直近5日のうち最も大きく下げた1日
F["big_drop"] = ret.rolling(5).min()
# ⑩ 業種は強いのに出遅れ
F["laggard"] = (F["ind_mom_6m"].rank(axis=1, pct=True) + (-F["ret_1m"]).rank(axis=1, pct=True)) / 2
# ⑪ S&P500に入って1年以内（新しいほど上位）
added = g["added"].reindex(C.columns)
dnum = ((days - pd.Timestamp("1970-01-01")).days.values.astype(float))[:, None]
anum = ((pd.to_datetime(added) - pd.Timestamp("1970-01-01")).dt.days.values.astype(float))[None, :]
age = pd.DataFrame(dnum - anum, index=days, columns=C.columns)
F["new_add"] = (-age).where((age >= 0) & (age <= 365))

rr = g["rank_rule"]
CANDS = {
    "心01 含み益が大きい（気質効果）": rr("cgo", False),
    "心02 金曜に決算書を出した好決算": rr("fri_good", False),
    "心03 決算書が多い日に出した好決算": rr("busy_good", False),
    "心04 注目されていない好決算": rr("quiet_good", False),
    "心05 50ドルの節目を上抜けた": rr("round", False),
    "心06 最高値を更新した": rr("ath", False),
    "心07 安値近くで投げ売り": rr("capit", False),
    "心08 連続で下げた日数が長い": rr("streak", False),
    "心09 直近5日に1日で大きく下げた": rr("big_drop", True),
    "心10 業種は強いのに出遅れ": rr("laggard", False),
    "心11 S&P500に入って1年以内": rr("new_add", False),
}
if MODE == "lib":
    raise SystemExit
chk = [g["SIG"][w] for w in g["WR"].index if pd.Timestamp("2016-01-01") <= w < pd.Timestamp("2022-01-01")][::13]
drop = []
for n, (fn, asc) in list(CANDS.items()):
    if sum(fn(s)[lambda v: v.index.isin(g["eligible"](s))].dropna().shape[0] >= 10 for s in chk) < len(chk) * 0.5:
        drop.append(n); CANDS.pop(n)
print("データ不足で外した候補:", drop)
g["CANDS"], g["OUT"], g["MODE"] = CANDS, OUT, MODE
src = (HERE / "discovery.py").read_text(encoding="utf-8").split("names = list(CANDS)")[1]
src = src.replace(' + ["新3 機械学習"]', '', 1)
src = src.replace("ok = df[(df.alpha_year > 0)", "ok = df[(df.ex_year > 0) & (df.alpha_year > 0)").replace("ok.head(2)", "ok.head(3)")
exec("names = list(CANDS)" + src, g)
