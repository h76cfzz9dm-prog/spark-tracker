#!/usr/bin/env python3
"""
文献4 利益の質（利益と現金のずれが小さい10銘柄）の仮想運用。実際のお金は使わない。

python accruals_paper.py score   # 終わった週の成績をつける（買い：記録後最初の始値、評価：その週の最終終値、SPYと比較）
python accruals_paper.py pick    # 来週の10銘柄を選んで記録する
python accruals_paper.py report  # レポートと図を作る

ルール（過去検証と同じ）:
- 対象：その時点のS&P500構成銘柄（ウィキペディアの表）
- 指標：（最新の年次の純利益 − 営業キャッシュフロー）÷ 総資産。小さいほど良い。小さい順に10銘柄を等金額
- コスト：入れ替えた銘柄の割合 × 往復0.2%
- 過去検証はSECの数字、こちらはYahoo Financeの数字なので、定義が少し違うことがある
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
PICKS, RES = HERE / "accruals_picks.csv", HERE / "accruals_results.csv"
TOPN, COST = 10, 0.002
CAR_HEAVY = {"NXPI", "ON"}   # 売上の大半が車載の半導体会社。ほかに見つかったらここに足す
UA = {"User-Agent": "spark-tracker/1.0 (https://github.com/h76cfzz9dm-prog/spark-tracker; personal research)"}


def constituents():
    url = ("https://en.wikipedia.org/w/api.php?action=parse&page=List_of_S%26P_500_companies"
           "&prop=text&format=json&formatversion=2")
    try:
        h = requests.get(url, headers=UA, timeout=60).json()["parse"]["text"]
    except Exception:   # 取得できないときは保存済みの表（approaches/data/sp500_page.json）を使う
        h = json.load(open(HERE.parent / "approaches" / "data" / "sp500_page.json"))["parse"]["text"]
    out = []
    for tr in BeautifulSoup(h, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:]:
        td = [c.get_text(strip=True) for c in tr.find_all("td")]
        # 車関連は買わない（自動車メーカー・自動車部品・タイヤ）。過去検証との違いはこの除外だけ
        if td and not any(k in td[3] for k in ("Automobile", "Automotive", "Tires", "Motorcycle")) \
                and td[0] not in CAR_HEAVY:
            out.append(td[0].replace(".", "-"))
    return out


def first(df, names):
    for n in names:
        if df is not None and n in df.index:
            s = df.loc[n].dropna()
            if len(s):
                return s.sort_index().iloc[-1], s.sort_index().index[-1]
    return np.nan, None


def accruals(t):
    for k in range(3):
        try:
            tk = yf.Ticker(t)
            ni, d1 = first(tk.income_stmt, ["Net Income", "Net Income Common Stockholders"])
            cfo, d2 = first(tk.cashflow, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
            ta, d3 = first(tk.balance_sheet, ["Total Assets"])
            if d1 is not None and d1 == d2 == d3 and ta > 0:
                return t, (ni - cfo) / ta, str(pd.Timestamp(d1).date())
            return t, np.nan, None
        except Exception:
            time.sleep(3)
    return t, np.nan, None


def pick():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(accruals, constituents()))
    df = pd.DataFrame(res, columns=["ticker", "accr", "fy_end"]).dropna()
    top = df.nsmallest(TOPN, "accr")
    top.insert(0, "recorded_at_utc", now)
    top.to_csv(PICKS, mode="a", header=not PICKS.exists(), index=False)
    print(f"{len(df)}銘柄から選択:", top.ticker.tolist())


def score():
    if not PICKS.exists():
        return
    p = pd.read_csv(PICKS)
    done = set(pd.read_csv(RES).recorded_at_utc) if RES.exists() else set()
    todo = [r for r in p.recorded_at_utc.unique() if r not in done]
    if not todo:
        return
    tick = sorted(set(p[p.recorded_at_utc.isin(todo)].ticker) | {"SPY"})
    px = yf.download(tick, start=pd.Timestamp(min(todo)[:10]) - pd.Timedelta(days=3), auto_adjust=True, progress=False)
    O, C = px["Open"], px["Close"]
    O.index = O.index.tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
    C.index = O.index
    rows, allrec = [], sorted(p.recorded_at_utc.unique())
    for r in todo:
        t0 = pd.Timestamp(r)
        days = O.index[O.index > t0]
        if len(days) == 0:
            continue
        d0 = days[0]
        wk = days[days.to_period("W-SUN") == d0.to_period("W-SUN")]
        if wk[-1].to_period("W-SUN") == pd.Timestamp.now(tz="America/New_York").to_period("W-SUN") \
                or len(days[days.to_period("W-SUN") > d0.to_period("W-SUN")]) == 0:
            continue                                     # その週がまだ終わっていない
        d1 = wk[-1]
        names = p[p.recorded_at_utc == r].ticker.tolist()
        rets = (C.loc[d1, names] / O.loc[d0, names] - 1).dropna()
        k = allrec.index(r)
        prev = set(p[p.recorded_at_utc == allrec[k - 1]].ticker) if k else set()
        turn = 1 - len(prev & set(names)) / TOPN
        port = rets.mean() - COST * turn
        spy = C.loc[d1, "SPY"] / O.loc[d0, "SPY"] - 1
        rows.append(dict(recorded_at_utc=r, week_start=str(d0.date()), week_end=str(d1.date()), n=len(rets),
                         port=port, spy=spy, excess=port - spy, turnover=turn))
    if rows:
        pd.DataFrame(rows).to_csv(RES, mode="a", header=not RES.exists(), index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False))


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fp = [f for f in fm.findSystemFonts() if "NotoSansCJK" in f or "NotoSansJP" in f]
    if fp:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fp[0]).get_name()
    lines = ["# 文献4 利益の質：仮想運用レポート", "",
             f"更新：{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC。実際のお金は使っていない。", ""]
    if PICKS.exists():
        p = pd.read_csv(PICKS)
        last = p[p.recorded_at_utc == p.recorded_at_utc.max()]
        lines += [f"## 今週の10銘柄（{last.recorded_at_utc.iat[0][:10]} 記録）", "",
                  ", ".join(last.ticker), ""]
    if RES.exists():
        r = pd.read_csv(RES)
        ex = r.excess
        t = ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex))) if len(ex) > 1 else np.nan
        lines += ["## 成績（S&P500との差、コスト込み）", "",
                  f"- 週数：{len(r)}　勝った週：{(ex > 0).mean():.0%}",
                  f"- 1週あたりの差：平均 {ex.mean():+.2%}　中央値 {ex.median():+.2%}　t値 {t:.2f}",
                  f"- 毎週10万円の場合の累計：{(ex * 100000).sum():+,.0f}円", "",
                  "| 週 | 10銘柄 | S&P500 | 差 |", "| --- | --- | --- | --- |"]
        lines += [f"| {a.week_start}〜{a.week_end} | {a.port:+.2%} | {a.spy:+.2%} | {a.excess:+.2%} |"
                  for a in r.itertuples()]
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(pd.to_datetime(r.week_end), (ex * 100000).cumsum(), marker="o", color="#E45756")
        ax.axhline(0, color="black", lw=.6)
        ax.set_title("仮想運用：S&P500との差の累計（円、毎週10万円）", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(HERE / "accruals_equity.png", dpi=120)
        lines += ["", "![累計](accruals_equity.png)"]
    lines += ["", "判断の目安：過去検証の差は年+6%程度。偶然と区別するには年単位のデータが必要で、数週間の結果では判断しない。"]
    (HERE / "accruals_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    {"pick": pick, "score": score, "report": report}[sys.argv[1]]()
