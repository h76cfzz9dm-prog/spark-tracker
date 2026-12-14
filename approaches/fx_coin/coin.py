"""ドル円の±2円勝負：どの条件なら50%を超えるか（結果を見る前に決めた手順）
終値で入り、±2円のどちらに先に届くか（日足の高値・安値で判定、同じ日に両方なら負け）。決着の翌日に次の勝負。スプレッド0.2銭
探索：2003〜2015年、確認：2016年〜。勝率を50%と二項検定で比べる。探索で p<0.05 かつ勝率>50% のものだけ確認
"""
import numpy as np, pandas as pd, yfinance as yf, scipy.stats as sps
d = yf.download("USDJPY=X", start="2001-01-01", end="2026-12-12", auto_adjust=True, progress=False)
d.columns = d.columns.get_level_values(0)
d = d[(d.High > d.Low) & (d.High - d.Low < 8)].dropna()
O, H, L, C = d.Open, d.High, d.Low, d.Close
us = pd.read_csv("DGS2.csv", index_col=0, parse_dates=True).iloc[:, 0].pipe(pd.to_numeric, errors="coerce")
jp = pd.read_csv("IRJP.csv", index_col=0, parse_dates=True).iloc[:, 0].pipe(pd.to_numeric, errors="coerce").resample("D").ffill().shift(45)  # 月次・公表の遅れを考慮
diff = (us.reindex(C.index, method="ffill") - jp.reindex(C.index, method="ffill"))
d_chg = diff - diff.shift(60)
delta = C.diff(); up = delta.clip(lower=0).ewm(alpha=1 / 14).mean(); dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14).mean()
rsi = 100 - 100 / (1 + up / dn)
ma200 = C.rolling(200).mean()
DIR = {  # その日に勝負するなら +1（買い）/ −1（売り）/ 0（見送り）
    "いつも買う": pd.Series(1, index=C.index),
    "いつも売る": pd.Series(-1, index=C.index),
    "200日平均の向きに乗る": np.sign(C - ma200).where(ma200.notna(), 0),
    "50日の高値・安値を抜けた向き": (C >= C.rolling(50).max()).astype(int) - (C <= C.rolling(50).min()).astype(int),
    "RSIの行き過ぎの逆": (rsi < 30).astype(int) - (rsi > 70).astype(int),
    "金利差が広がっている向き": np.sign(d_chg).fillna(0),
}
SP, B = 0.002, 2.0


def play(dirs, a, b):
    idx = C.index
    i, res = idx.searchsorted(pd.Timestamp(a)), []
    end = idx.searchsorted(pd.Timestamp(b))
    while i < end - 1:
        s = dirs.iat[i]
        if s == 0 or np.isnan(s):
            i += 1; continue
        entry = C.iat[i] + SP / 2 * s
        tp, sl = entry + B * s, entry - B * s
        j = i + 1
        while j < len(idx):
            hi, lo = H.iat[j], L.iat[j]
            win = hi >= tp if s > 0 else lo <= tp
            lose = lo <= sl if s > 0 else hi >= sl
            if win or lose:
                res.append(dict(day=idx[i], dir=s, win=bool(win and not lose), days=j - i))
                break
            j += 1
        i = j + 1
    return pd.DataFrame(res)


rows = []
for n, dirs in DIR.items():
    for ph, a, b in [("探索", "2003-01-01", "2016-01-01"), ("確認", "2016-01-01", "2026-12-12")]:
        r = play(dirs, a, b)
        k, m = int(r.win.sum()), len(r)
        p = sps.binomtest(k, m, 0.5).pvalue if m else np.nan
        rows.append(dict(name=n, phase=ph, games=m, win_rate=k / m if m else np.nan, p=p, avg_days=r.days.mean() if m else np.nan))
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
df.to_csv("coin_results.csv", index=False, encoding="utf-8-sig")
