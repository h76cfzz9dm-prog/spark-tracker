"""有事の買い（結果を見る前に決めたルール）
- 急上昇日：地政学リスク指数の7日平均が、過去1年の中央値の1.5倍を超えた日。直前60営業日に急上昇日がなければ新しい出来事とする
- 買い：急上昇日から5営業日後の終値（指数の公表の遅れも考えて控えめに）。売り：その63営業日後（約3か月）の終値
- 対象：防衛株ETF（ITA）、エネルギー（XLE）、金（GLD）。比べる相手は同じ期間のS&P500（SPY）。往復コスト0.2%
- 探索：2021年までの出来事、確認：2022年以降の出来事。探索で平均・中央値ともにプラスのものだけを確認する
"""
import numpy as np, pandas as pd, scipy.stats as sps, yfinance as yf
g = pd.read_excel("gpr.xls").set_index("date")["GPRD_MA7"].dropna()
px = yf.download(["ITA", "XLE", "GLD", "SPY"], start="2000-01-01", auto_adjust=True, progress=False)["Close"]
days = px.index
gd = g.reindex(days, method="ffill")
base = g.rolling(365, min_periods=200).median().shift(1).reindex(days, method="ffill")
hit = gd > 1.5 * base
ev, last = [], -999
for i, d in enumerate(days):
    if hit.iat[i] and i - last > 60:
        ev.append(i)
    if hit.iat[i]:
        last = i
rows = []
for i in ev:
    a, b = i + 5, i + 5 + 63
    if b >= len(days):
        continue
    r = px.iloc[b] / px.iloc[a] - 1
    rows.append(dict(spike=days[i].date(), **{k: r[k] - r["SPY"] - 0.002 for k in ["ITA", "XLE", "GLD"]}, spy=r["SPY"]))
df = pd.DataFrame(rows)
df["phase"] = np.where(pd.to_datetime(df.spike) < "2022-01-01", "探索", "確認")
print(df.round(3).to_string(index=False))
for ph, x in df.groupby("phase", sort=False):
    for k in ["ITA", "XLE", "GLD"]:
        s = x[k].dropna()
        if len(s) > 1:
            print(ph, k, f"件数{len(s)} 平均{s.mean():+.1%} 中央値{s.median():+.1%} 勝ち{(s>0).mean():.0%} p={sps.ttest_1samp(s,0).pvalue:.2f}")
df.to_csv("gpr_events.csv", index=False)
