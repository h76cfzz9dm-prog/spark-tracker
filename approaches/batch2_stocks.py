#!/usr/bin/env python3
"""後半50案のうち、株の35案（結果を見る前に決めた候補と手順）
共通：S&P500の採用済み銘柄、毎週10銘柄、往復0.2%、探索2016〜2021年・確認2022年〜（discovery.py と同じ仕組み）
選び方：S&P500との差>0、アルファ>0、コロナ期間除外でもアルファ>0、3期間中2つ以上でアルファ>0 を満たすうち、t値の上位3つを確認
python batch2_stocks.py <価格フォルダ> explore|confirm
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
SRC, MODE = sys.argv[1], sys.argv[2]
sys.argv = [str(HERE / "fundamentals.py"), SRC, "lib"]
G = {"__file__": str(HERE / "fundamentals.py"), "__name__": "batch2"}
exec((HERE / "fundamentals.py").read_text(encoding="utf-8"), G)
g = G["g"]
F, C, O, V, days, stocks, sector = g["F"], g["C"], g["O"], g["V"], g["days"], g["stocks"], g["sector"]
asof, pick, chg, X, mcap = G["asof"], G["pick"], G["change_in_filing"], G["X"], G["mcap"]
ret, spyr = C.pct_change(), g["spyC"].pct_change()
OUT = HERE / "results" / "batch2"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- 株価から作る特徴 ----------
var_r, var_m = ret.rolling(60).var(), spyr.rolling(60).var()
F["ivol"] = np.sqrt((var_r - F["beta_60d"] ** 2 * pd.DataFrame({c: var_m for c in C.columns})).clip(lower=0))
F["skew"] = ret.rolling(60).skew()
b252 = (ret.mul(spyr, axis=0).rolling(252).mean() - ret.rolling(252).mean().mul(spyr.rolling(252).mean(), axis=0)).div(spyr.rolling(252).var(ddof=0), axis=0)
e = ret - b252.shift(1).mul(spyr, axis=0)
F["resmom"] = e.rolling(231).sum().shift(21) / e.rolling(231).std().shift(21)
F["pos_days"] = (ret > 0).astype(float).rolling(231).mean().shift(21)
secmean = lambda df: df.T.groupby(sector).transform("mean").T
F["ind_rev"] = F["ret_1m"] - secmean(F["ret_1m"])
F["ind_mom"] = F["mom_12m"] - secmean(F["mom_12m"])
F["turnover"] = (V * C).rolling(60).mean() / mcap.reindex(columns=C.columns)
F["intraday"] = np.log(C / O).rolling(21).sum()
F["dma200"] = C / C.rolling(200).mean()
F["mdd"] = (C / C.rolling(252).max() - 1).rolling(252).min()
F["size"] = mcap.reindex(columns=C.columns)
F["mom_3m"] = C.shift(5) / C.shift(68) - 1
# 決算発表を控えた株：前年の同じ時期の提出日から1年後が、判断日の1〜8日後に入る
fl = G["sec"][G["sec"].form.str.startswith(("10-Q", "10-K"))][["ticker", "filed"]].drop_duplicates()
fl["exp"] = fl.filed + pd.Timedelta(days=364)
ann = pd.DataFrame(0.0, index=days, columns=C.columns)
pos = pd.Series(np.arange(len(days)), index=days)
for t, x in fl.groupby("ticker"):
    if t not in ann.columns:
        continue
    for d in x.exp:
        lo, hi = days.searchsorted(d - pd.Timedelta(days=8)), days.searchsorted(d - pd.Timedelta(days=1), side="right")
        ann.iloc[lo:hi, ann.columns.get_loc(t)] = 1.0
F["ann"] = ann

# ---------- 決算から作る特徴 ----------
sec2 = pd.read_csv(HERE / "data" / "sec_facts2.csv.gz", parse_dates=["start", "end", "filed"])
sec2 = sec2[sec2.ticker.isin(stocks)]
sec2["dur"] = (sec2.end - sec2.start).dt.days
G["sec"] = pd.concat([G["sec"], sec2], ignore_index=True)   # pick() が読む表に追加
Y = lambda names: asof(pick(names, "year"))
div = Y(["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"])
buy = Y(["PaymentsForRepurchaseOfCommonStock"])
rd = Y(["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"])
sh = G["sh"]
spl = pd.read_parquet(Path(SRC) / "SplitAfter.parquet").reindex(index=days, columns=stocks).fillna(1)
shares = asof(sh, stale=200) * spl                                   # 分割をならした株数
F["iss"] = shares / shares.shift(252) - 1


def yoy(names, kind, form="10-K"):
    d = pick(names, kind)
    d = d[d.form.str.startswith(form)]
    c = chg(d, 365)
    return c


inv = yoy(["InventoryNet"], "inst")
inv["val"] = inv.cur - inv.prev
revc = yoy(G["ITEMS"]["rev"][0], "year"); revc["val"] = revc.cur / revc.prev - 1
nic = yoy(G["ITEMS"]["ni"][0], "year"); nic["val"] = nic.cur - nic.prev
lic = yoy(["Liabilities"], "inst"); lic["val"] = lic.cur / lic.prev - 1
A = X["assets"]
nz = lambda df: df.replace([np.inf, -np.inf], np.nan)
F.update({k: nz(v) for k, v in {
    "roe": (X["ni"] / X["equity"]).where(X["equity"] > 0), "roa": X["ni"] / A, "cfoa": X["cfo"] / A,
    "sp": X["rev"] / mcap, "payout": (div.fillna(0) + buy.fillna(0)).where(div.notna() | buy.notna()) / mcap,
    "rdm": rd / mcap, "invg": asof(inv) / A, "salesg": asof(revc), "nig": asof(nic) / A, "liabg": asof(lic),
    "aturn": X["rev"] / A, "gm": X["gp"] / X["rev"],
}.items()})
fs = sum([(F["roa"] > 0), (X["cfo"] > 0), (F["nig"] > 0), (F["accr"] < 0), (F["liabg"] < F["agr"]),
          (F["salesg"] > F["agr"]), (F["iss"] <= 0.01)]).astype(float)
F["fscore"] = fs.where(F["roa"].notna() & F["agr"].notna())
F["ey_ind"] = F["ey"] - F["ey"].T.groupby(sector).transform("median").T

fa, rr = g["feat_at"], g["rank_rule"]
R = lambda k, s, asc: fa(k, s).rank(pct=True, ascending=not asc)
CANDS = {
    "株01 ベータが低い": rr("beta_60d", True), "株02 固有の値動きが小さい": rr("ivol", True),
    "株03 リターンの歪みが小さい": rr("skew", True), "株04 残差モメンタム": rr("resmom", False),
    "株05 じわじわ上がった勢い株": (lambda s: (lambda m, p: p[m.nlargest(50).index])(fa("mom_12m", s).dropna(), fa("pos_days", s)), False),
    "株06 業種内の逆張り": rr("ind_rev", True), "株07 業種内の勢い": rr("ind_mom", False),
    "株08 出来高が急に増えた": rr("volu_ratio", False), "株09 売買の回転が少ない": rr("turnover", True),
    "株10 日中に下げ続けた株": rr("intraday", True), "株11 200日平均より大きく上": rr("dma200", False),
    "株12 1年の最大の下げが小さい": rr("mdd", False), "株13 時価総額が小さい": rr("size", True),
    "株14 3か月の勢い": rr("mom_3m", False),
    "株15 決算発表を控えた株": (lambda s: (fa("ann", s) + fa("size", s).rank(pct=True) * 1e-3).where(fa("ann", s) > 0), False),
    "決01 ROEが高い": rr("roe", False), "決02 ROAが高い": rr("roa", False), "決03 営業CF÷総資産が高い": rr("cfoa", False),
    "決04 売上÷時価総額が高い": rr("sp", False), "決05 株数を減らしている（自社株買い）": rr("iss", True),
    "決06 株主還元利回りが高い": rr("payout", False), "決07 研究開発費÷時価総額が高い": rr("rdm", False),
    "決08 在庫の伸びが小さい": rr("invg", True), "決09 売上の伸びが小さい": rr("salesg", True),
    "決10 利益の伸びが大きい": rr("nig", False), "決11 負債の伸びが小さい": rr("liabg", True),
    "決12 資産回転率が高い": rr("aturn", False), "決13 粗利率が高い": rr("gm", False),
    "決14 簡易Fスコアが高い": (lambda s: fa("fscore", s) + fa("size", s).rank(pct=True) * 1e-3, False),
    "決15 業種内で割安": rr("ey_ind", False),
    "組1 業種内の割安×Fスコア": (lambda s: (R("ey_ind", s, False) + R("fscore", s, False)) / 2, False),
    "組2 自社株買い×利益の質": (lambda s: (R("iss", s, True) + R("accr", s, True)) / 2, False),
    "組3 研究開発×6か月の勢い": (lambda s: (R("rdm", s, False) + R("mom_6m", s, False)) / 2, False),
    "組4 低ベータ×ROA": (lambda s: (R("beta_60d", s, True) + R("roa", s, False)) / 2, False),
    "組5 決算発表前×利益の質": (lambda s: (-fa("accr", s)).where(fa("ann", s) > 0), False),
}
if MODE == "lib":
    raise SystemExit
g["CANDS"] = CANDS
g["OUT"] = OUT
g["MODE"] = MODE
src = (HERE / "discovery.py").read_text(encoding="utf-8").split("names = list(CANDS)")[1]
src = src.replace(' + ["新3 機械学習"]', '', 1)
src = src.replace("ok.head(2)", "ok.head(3)").replace("上位2つ", "上位3つ")
exec("names = list(CANDS)" + src, g)
