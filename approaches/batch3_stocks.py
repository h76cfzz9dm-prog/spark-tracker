#!/usr/bin/env python3
"""3回目の50案のうち、株の30案（結果を見る前に決めた候補と手順）
仕組みは discovery.py と同じ（S&P500の採用済み銘柄、毎週10銘柄、往復0.2%、探索2016〜2021年・確認2022年〜）
選び方：S&P500との差>0、アルファ>0、コロナ期間除外でもアルファ>0、3期間中2つ以上でアルファ>0 を満たすうち t値の上位3つを確認
python batch3_stocks.py <価格フォルダ> explore|confirm
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
SRC, MODE = sys.argv[1], sys.argv[2]
sys.argv = [str(HERE / "batch2_stocks.py"), SRC, "lib"]
B = {"__file__": str(HERE / "batch2_stocks.py"), "__name__": "batch3"}
try:
    exec((HERE / "batch2_stocks.py").read_text(encoding="utf-8"), B)
except SystemExit:
    pass
g, G = B["g"], B["G"]
F, C, V, days, stocks, sector = g["F"], g["C"], g["V"], g["days"], g["stocks"], g["sector"]
asof, pick, chg, X, mcap = G["asof"], G["pick"], G["change_in_filing"], G["X"], G["mcap"]
ret, spyr = C.pct_change(), g["spyC"].pct_change()
OUT = HERE / "results" / "batch3"
OUT.mkdir(parents=True, exist_ok=True)
nz = lambda df: df.replace([np.inf, -np.inf], np.nan)
RAW = G["RAW"]

# ---------- 株価 ----------
F["lt_rev"] = C.shift(252) / C.shift(756) - 1                                   # 3年（直近1年を除く）
dn = (spyr < 0).astype(float)
cov_dn = (ret.mul(spyr * dn, axis=0)).rolling(252).sum() / dn.rolling(252).sum()
var_dn = ((spyr ** 2) * dn).rolling(252).sum() / dn.rolling(252).sum()
F["dbeta"] = cov_dn.div(var_dn, axis=0)
F["corr"] = ret.rolling(252).corr(spyr)
F["dvol"] = (V * C).rolling(60).mean()
fl = G["sec"][G["sec"].form.str.startswith(("10-Q", "10-K"))][["ticker", "filed"]].drop_duplicates()
ear = pd.DataFrame(np.nan, index=days, columns=C.columns)
for t, x in fl.groupby("ticker"):
    if t not in ear.columns:
        continue
    for d in x.filed:
        i = days.searchsorted(d)
        if 1 <= i < len(days) - 2:
            r3 = C[t].iat[i + 1] / C[t].iat[i - 1] - 1 - (g["spyC"].iat[i + 1] / g["spyC"].iat[i - 1] - 1)
            ear.iloc[i + 2:i + 2 + 60, ear.columns.get_loc(t)] = r3            # 反応が出そろった翌日から60営業日
F["ear"] = ear
F["upvol"] = (V * (ret > 0)).rolling(60).sum() / V.rolling(60).sum()
F["vol_chg"] = ret.rolling(60).std() / ret.rolling(252).std()
F["mom_vadj"] = F["mom_12m"] / ret.rolling(252).std()
F["ret_1w"] = C / C.shift(5) - 1
F["mom_24"] = C.shift(21) / C.shift(504) - 1
F["off_low"] = C / C.rolling(252).min()
F["price"] = RAW.reindex(columns=C.columns)
F["ind_1m"] = F["ret_1m"].T.groupby(sector).transform("mean").T

# ---------- 決算 ----------
s3 = pd.read_csv(HERE / "data" / "sec_facts3.csv.gz", parse_dates=["start", "end", "filed"])
s3 = s3[s3.ticker.isin(stocks)]
s3["dur"] = (s3.end - s3.start).dt.days
G["sec"] = pd.concat([G["sec"], s3], ignore_index=True)
I = lambda n: asof(pick([n], "inst"))
ca, cl, cash, gw = I("AssetsCurrent"), I("LiabilitiesCurrent"), I("CashAndCashEquivalentsAtCarryingValue"), I("Goodwill")
capex = asof(pick(["PaymentsToAcquirePropertyPlantAndEquipment"], "year"))
A = X["assets"]


def yoy(names, kind, how):
    d = pick(names, kind)
    d = d[d.form.str.startswith("10-K")]
    c = chg(d, 365)
    c["val"] = (c.cur / c.prev - 1) if how == "g" else (c.cur - c.prev)
    return asof(c)


cxg = yoy(["PaymentsToAcquirePropertyPlantAndEquipment"], "year", "g")
d_ca, d_cl, d_cash = yoy(["AssetsCurrent"], "inst", "d"), yoy(["LiabilitiesCurrent"], "inst", "d"), yoy(["CashAndCashEquivalentsAtCarryingValue"], "inst", "d")
divg = yoy(["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"], "year", "g")
gpg = yoy(["GrossProfit"], "year", "g")
rdg = yoy(["ResearchAndDevelopmentExpense"], "year", "g")
div = asof(pick(["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"], "year"))
F.update({k: nz(v) for k, v in {
    "cash_a": cash / A, "capexg": cxg, "capex_a": capex / A, "wc_accr": ((d_ca - d_cash) - d_cl) / A,
    "divg": divg, "gw_a": gw.fillna(0).where(A.notna()) / A, "curr": ca / cl, "dey": B["F"]["nig"] / mcap,
    "gpg": gpg, "rdg": rdg, "dy": div / mcap, "netdebt": (X["liab"] - cash.fillna(0)) / mcap,
}.items()})

fa, rr = g["feat_at"], g["rank_rule"]
R = lambda k, s, asc: fa(k, s).rank(pct=True, ascending=not asc)
avg = lambda *a: (lambda s: sum(R(k, s, asc) for k, asc in a) / len(a), False)
CANDS = {
    "株01 長期の逆張り（3年で最も下げた）": rr("lt_rev", True), "株02 下げ相場でのベータが低い": rr("dbeta", True),
    "株03 S&P500との相関が低い": rr("corr", True), "株04 売買代金が大きい": rr("dvol", False),
    "株05 決算提出前後の反応が大きかった": rr("ear", False), "株06 上がる日に出来高が多い": rr("upvol", False),
    "株07 値動きが落ち着いてきた": rr("vol_chg", True), "株08 ブレで割った12か月の勢い": rr("mom_vadj", False),
    "株09 1週間で最も上げた": rr("ret_1w", False), "株10 2年の勢い": rr("mom_24", False),
    "株11 1年の安値から最も上げた": rr("off_low", False), "株12 株価が低い": rr("price", True),
    "株13 業種の1か月の勢い": rr("ind_1m", False), "株14 S&P500との相関が高い": rr("corr", False),
    "決01 手元資金が多い": rr("cash_a", False), "決02 設備投資の伸びが小さい": rr("capexg", True),
    "決03 設備投資÷総資産が小さい": rr("capex_a", True), "決04 運転資本の積み上がりが小さい": rr("wc_accr", True),
    "決05 増配した": rr("divg", False), "決06 のれんが少ない": rr("gw_a", True), "決07 流動比率が高い": rr("curr", False),
    "決08 利益が時価総額比で伸びた": rr("dey", False), "決09 粗利の伸びが大きい": rr("gpg", False),
    "決10 研究開発費の伸びが大きい": rr("rdg", False), "決11 配当利回りが高い": rr("dy", False), "決12 純負債が小さい": rr("netdebt", True),
    "組1 CF割安×12か月の勢い": avg(("cfy", False), ("mom_12m", False)),
    "組2 質の総合（ROA・粗利率・低負債・利益の質）": avg(("roa", False), ("gm", False), ("lev", True), ("accr", True)),
    "組3 低ボラ×割安×質": avg(("vol_60d", True), ("ey", False), ("roa", False)),
    "組4 52週高値に近い×利益の質": avg(("near_52wh", False), ("accr", True)),
}
if MODE == "lib":
    raise SystemExit
# データが足りず、探索期間にほとんど銘柄を選べない候補は外して記録する（試した数には数える）
chk = [g["SIG"][w] for w in g["WR"].index if pd.Timestamp("2016-01-01") <= w < pd.Timestamp("2022-01-01")][::13]
drop = []
for n, (fn, asc) in list(CANDS.items()):
    ok_n = sum(fn(s)[lambda v: v.index.isin(g["eligible"](s))].dropna().shape[0] >= 10 for s in chk)
    if ok_n < len(chk) * 0.5:
        drop.append(n); CANDS.pop(n)
print("データ不足で外した候補:", drop)
json.dump(drop, open(OUT / "dropped.json", "w"), ensure_ascii=False)
g["CANDS"], g["OUT"], g["MODE"] = CANDS, OUT, MODE
src = (HERE / "discovery.py").read_text(encoding="utf-8").split("names = list(CANDS)")[1]
src = src.replace(' + ["新3 機械学習"]', '', 1)
src = src.replace("ok = df[(df.alpha_year > 0)", "ok = df[(df.ex_year > 0) & (df.alpha_year > 0)").replace("ok.head(2)", "ok.head(3)")
exec("names = list(CANDS)" + src, g)
