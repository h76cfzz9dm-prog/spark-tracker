"""突飛な関係を3つ（結果を見る前に決めた仮説と判定）。探索：〜2021年、確認：2022年〜。両方で p<0.05 なら合格
H1 晴れ：NY（ラガーディア空港）の朝6〜9時の天気が快晴・晴れ（天気コード1〜2）の日は、S&P500の始値→終値が、曇り以下の日より高い
H1b 雨の次の日：日中（6〜18時）に雨が降った日の翌取引日は、S&P500の始値→終値が、そうでない日より高い（ユーザーの例）
H2 マンU：マンUが勝った試合の翌取引日の、MANUの始値→終値が、負けた翌日より高い（参考に前日終値→始値も出す）
H3 月：新月の前後7日のS&P500の日々のリターンが、満月の前後7日より高い
"""
import glob, numpy as np, pandas as pd, scipy.stats as sps, yfinance as yf
px = yf.download(["SPY", "MANU"], start="1999-12-01", end="2026-12-12", auto_adjust=True, progress=False)
O, C = px["Open"], px["Close"]
spy_oc = (C.SPY / O.SPY - 1).dropna()
spy_cc = C.SPY.pct_change().dropna()
w = pd.read_csv("lga.csv.gz", header=None, names=["date", "hour", "temp", "dwpt", "rhum", "prcp", "snow", "wdir", "wspd", "wpgt", "pres", "tsun", "coco"])
w["ts"] = pd.to_datetime(w.date) + pd.to_timedelta(w.hour, unit="h")
w["ts"] = w.ts.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
w["d"] = w.ts.dt.tz_localize(None).dt.normalize()
w["h"] = w.ts.dt.hour
morn = w[w.h.between(6, 9)].groupby("d").coco.mean()
rain = w[w.h.between(6, 18)].groupby("d").prcp.sum()
SPLIT = pd.Timestamp("2022-01-01")


def test(a, b, label):
    out = []
    for ph, m in [("探索", lambda x: x[x.index < SPLIT]), ("確認", lambda x: x[x.index >= SPLIT])]:
        x, y = m(a).dropna(), m(b).dropna()
        t, p = sps.ttest_ind(x, y, equal_var=False)
        out.append(f"{ph}: {len(x)}日 平均{x.mean():+.3%} vs {len(y)}日 平均{y.mean():+.3%} 差{x.mean() - y.mean():+.3%} p={p:.3f}")
    print(label, "\n  " + "\n  ".join(out))


sun = morn.reindex(spy_oc.index)
print("朝の天気コードがある日:", sun.notna().sum(), "/", len(spy_oc))
test(spy_oc[sun <= 2], spy_oc[sun >= 3], "H1 晴れの日（始値→終値）vs 曇り以下")
rd = (rain > 0.2).astype(float)
prev_rain = pd.Series([rd.get(spy_oc.index[i - 1], np.nan) if i else np.nan for i in range(len(spy_oc))], index=spy_oc.index)
test(spy_oc[prev_rain == 1], spy_oc[prev_rain == 0], "H1b 前の取引日に雨（始値→終値）vs 雨なし")
rows = []
for f in sorted(glob.glob("E0_*.csv")):
    d = pd.read_csv(f, encoding="latin1", usecols=lambda c: c in ["Date", "HomeTeam", "AwayTeam", "FTR"]).dropna()
    d = d[(d.HomeTeam == "Man United") | (d.AwayTeam == "Man United")]
    for r in d.itertuples():
        res = "D" if r.FTR == "D" else ("W" if (r.FTR == "H") == (r.HomeTeam == "Man United") else "L")
        rows.append((pd.to_datetime(r.Date, dayfirst=True), res))
mu = pd.DataFrame(rows, columns=["date", "res"]).drop_duplicates()
mdays = C.MANU.dropna().index
recs = []
for r in mu.itertuples():
    i = mdays.searchsorted(r.date, side="right")
    if 1 <= i < len(mdays):
        d1, d0 = mdays[i], mdays[i - 1]
        recs.append(dict(day=d1, res=r.res, oc=C.MANU[d1] / O.MANU[d1] - 1, gap=O.MANU[d1] / C.MANU[d0] - 1))
mr = pd.DataFrame(recs).set_index("day")
print("マンUの試合:", mr.res.value_counts().to_dict())
test(mr.oc[mr.res == "W"], mr.oc[mr.res == "L"], "H2 マンU勝ちの翌日（MANU始値→終値）vs 負けの翌日")
test(mr.gap[mr.res == "W"], mr.gap[mr.res == "L"], "（参考・売買できない）勝ちの翌朝の窓（前日終値→始値）vs 負け")
ref = pd.Timestamp("2000-01-06 18:14")
age = ((spy_cc.index - ref) / pd.Timedelta(days=1)) % 29.530588853
newm = (age <= 7) | (age >= 29.530588853 - 7)
fullm = (abs(age - 14.765) <= 7)
test(spy_cc[newm], spy_cc[fullm], "H3 新月の前後7日（日々のリターン）vs 満月の前後7日")
