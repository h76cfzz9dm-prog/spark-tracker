#!/usr/bin/env python3
"""
決算データ（SEC EDGAR）を使った探索→確認。仕組みは discovery.py と同じ（毎週10銘柄、事前に決めた基準で上位2つ）。

python fundamentals.py <価格フォルダ> explore|confirm
価格フォルダには Open/Close/Volume.parquet に加え、実際の株価 RawClose.parquet（分割を戻したもの）が必要。
決算の数字は、SECへの提出日の翌日から使う（その時点で知り得た情報だけ）。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
src = (HERE / "discovery.py").read_text(encoding="utf-8")
head, tail = src.split("names = list(CANDS)")
g = {"__file__": str(HERE / "discovery.py"), "__name__": "fund"}
exec(head, g)                                   # 株価・週・株価の特徴・評価の関数をそのまま使う
days, stocks, F = g["days"], g["stocks"], g["F"]
g["OUT"] = OUT = HERE / "results" / "fundamentals"
OUT.mkdir(parents=True, exist_ok=True)
RAW = pd.read_parquet(Path(sys.argv[1]) / "RawClose.parquet").reindex(index=days, columns=stocks)

# ---------- 決算データ → 「その日に知り得た最新の値」 ----------
sec = pd.read_csv(HERE / "data" / "sec_facts.csv.gz", parse_dates=["start", "end", "filed"])
sec = sec[sec.ticker.isin(stocks)]
sec["dur"] = (sec.end - sec.start).dt.days
ITEMS = {  # 項目: (使う勘定科目（優先順）, 種類)
    "assets": (["Assets"], "inst"),
    "equity": (["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "inst"),
    "liab": (["Liabilities"], "inst"),
    "ni": (["NetIncomeLoss", "ProfitLoss"], "year"),
    "rev": (["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"], "year"),
    "cogs": (["CostOfRevenue", "CostOfGoodsAndServicesSold"], "year"),
    "gp": (["GrossProfit"], "year"),
    "cfo": (["NetCashProvidedByUsedInOperatingActivities"], "year"),
}


def pick(names, kind):
    d = sec[sec.concept.isin(names)].copy()
    d["pri"] = d.concept.map({n: k for k, n in enumerate(names)})
    if kind == "year":
        d = d[d.dur.between(330, 400)]
    elif kind == "quarter":
        d = d[d.dur.between(80, 100)]
    else:
        d = d[d.start.isna()]
    return d.sort_values(["ticker", "filed", "end", "pri"]).drop_duplicates(["ticker", "filed", "end"])


def asof(d, stale=450):
    """提出日の翌日から、その時点で最も新しい期末の値を使う。期末から stale 日を過ぎたら使わない"""
    d = d.sort_values(["ticker", "filed", "end"]).copy()
    d["latest"] = d.groupby("ticker").end.cummax()
    d = d[d.end == d.latest]
    d["avail"] = d.filed + pd.Timedelta(days=1)
    idx = days.union(pd.DatetimeIndex(d.avail.unique()))
    val = d.pivot_table(index="avail", columns="ticker", values="val", aggfunc="last").reindex(idx).ffill()
    d["end_i"] = d.end.astype("int64") / 86400e9
    end = d.pivot_table(index="avail", columns="ticker", values="end_i", aggfunc="last").reindex(idx).ffill()
    val, end = val.reindex(days), end.reindex(columns=val.columns).reindex(days)
    age = (days.asi8 / 86400e9)[:, None] - end.values
    return val.where(age <= stale).reindex(columns=stocks)


X = {k: asof(pick(*v)) for k, v in ITEMS.items()}
X["liab"] = X["liab"].fillna(X["assets"] - X["equity"])
X["gp"] = X["gp"].fillna(X["rev"] - X["cogs"])
sh = sec[(sec.concept == "EntityCommonStockSharesOutstanding")]
sh = sh.groupby(["ticker", "filed", "end"], as_index=False).val.sum()   # 複数クラスの株式は合計
mcap = RAW * asof(sh, stale=200)


def change_in_filing(d, lag):
    """同じ提出書類の中で、最新の期と1年前の同じ期を比べる（10-Q/10-Kには前年同期が並んで載っている）"""
    rows = []
    for (t, f), x in d.groupby(["ticker", "filed"]):
        cur = x[x.end == x.end.max()].iloc[0]
        prev = x[(cur.end - x.end).dt.days.between(330, 400)]
        if len(prev):
            rows.append((t, f, cur.end, cur.val, prev.val.iloc[0]))
    return pd.DataFrame(rows, columns=["ticker", "filed", "end", "cur", "prev"])


# 総資産の伸び（年次の決算書の中で前年と比べる）
a10k = pick(["Assets"], "inst")
a10k = a10k[a10k.form.str.startswith("10-K")]
ag = change_in_filing(a10k, 365)
ag["val"] = ag.cur / ag.prev - 1
# 決算の伸び：四半期の1株利益の前年同期との差（株価で割る）。提出から60営業日だけ使う
eq = pick(["EarningsPerShareDiluted", "EarningsPerShareBasic"], "quarter")
su = change_in_filing(eq, 365)
su["val"] = su.cur - su.prev
sue = asof(su, stale=10_000)
pos = asof(su.assign(val=days.searchsorted(su.filed + pd.Timedelta(days=1))), stale=10_000)   # 提出日の営業日番号
age_tr = pd.DataFrame(np.arange(len(days))[:, None] - pos.values, index=days, columns=pos.columns)
print("決算の伸びの件数:", len(su))
sue = (sue / RAW).where((age_tr >= 1) & (age_tr <= 60))

F.update({
    "ey": X["ni"] / mcap,                                   # 利益÷時価総額（割安さ）
    "bm": X["equity"] / mcap,                               # 純資産÷時価総額（割安さ）
    "gpa": X["gp"] / X["assets"],                           # 粗利÷総資産（稼ぐ力）
    "accr": (X["ni"] - X["cfo"]) / X["assets"],             # 利益と現金のずれ（小さいほど質が高い）
    "agr": asof(ag, stale=450),                             # 総資産の伸び
    "lev": X["liab"] / X["assets"],                         # 借金の比率
    "cfy": X["cfo"] / mcap,                                 # 営業キャッシュフロー÷時価総額
    "sue": sue,                                             # 決算の伸び（前年同期比、株価比）
})
FUND = ["ey", "bm", "gpa", "accr", "agr", "lev", "cfy", "sue"]
for k in FUND:
    F[k] = F[k].replace([np.inf, -np.inf], np.nan)
g["PRICE_CANDS"] = dict(g["CANDS"])
fa = g["feat_at"]
rr = g["rank_rule"]
g["CANDS"] = {
    "文献1 割安（利益÷時価総額）": rr("ey", False),
    "文献2 割安（純資産÷時価総額）": rr("bm", False),
    "文献3 稼ぐ力（粗利÷総資産）": rr("gpa", False),
    "文献4 利益の質（利益と現金のずれが小さい）": rr("accr", True),
    "文献5 投資を控えている（総資産の伸びが小さい）": rr("agr", True),
    "文献6 借金が少ない": rr("lev", True),
    "文献7 割安（営業キャッシュフロー÷時価総額）": rr("cfy", False),
    "文献8 決算後の勢い（前年同期より利益が伸びた）": rr("sue", False),
    # 新しい法則：稼ぐ力と割安さの順位の平均（質の高い株を安く買う）
    "新1 質と割安の合成": (lambda s: (fa("gpa", s).rank(pct=True) + fa("ey", s).rank(pct=True)) / 2, False),
    # 新しい法則：決算で利益が大きく伸びた上位50のうち、直近1か月で株価が最も上がっていない10（反応の遅れを狙う）
    "新2 決算は良いのに株価が反応していない": (lambda s: (lambda e, r: r[e.nlargest(50).index])(fa("sue", s).dropna(),
                                                                         fa("ret_1m", s)), True),
}
g["FEATS"] = list(F.keys())                      # 新3 機械学習：株価12＋決算8の特徴
cov = pd.DataFrame({k: F[k].notna().sum(axis=1) for k in FUND}).iloc[::250]
print("各特徴の銘柄数（約1年ごと）\n", cov.to_string())
if sys.argv[2] == "lib":
    pass
elif sys.argv[2] == "confirm_extra":
    # 繰り上げ確認：探索で基準を満たした3位を、新1が確認で不合格だった後に追加で確認する（試した数に数える）
    import json
    g["OUT"] = OUT / "extra"
    g["OUT"].mkdir(exist_ok=True)
    json.dump({"selected": ["文献3 稼ぐ力（粗利÷総資産）"], "rule": "探索で基準を満たした3位を繰り上げ。新1・文献4に続く3つ目の確認"},
              open(g["OUT"] / "selection.json", "w"), ensure_ascii=False, indent=1)
    g["MODE"] = "confirm"
if sys.argv[2] != "lib":
    exec("names = list(CANDS)" + tail, g)
