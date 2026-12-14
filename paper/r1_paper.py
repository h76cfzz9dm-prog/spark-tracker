#!/usr/bin/env python3
"""
R1 惜しい7つに均等（仮想運用、実際のお金は使わない）。7つそれぞれで10銘柄を選び、資金を7等分（重なった銘柄は合算）。
 季節性（過去5年の同じ月の平均）/ 6か月の勢い / 質と割安（粗利÷総資産と利益÷時価総額の順位の平均）/ 利益の質（小さい順）/
 稼ぐ力（粗利÷総資産）/ CF割安（営業CF÷時価総額）/ 投資を控える（総資産の伸びが小さい順）
過去検証と同じ：S&P500の構成銘柄、毎週入れ替え、コストは入れ替えた割合×往復0.2%。決算の数字はYahoo Finance（過去検証はSEC）。車関連は除く
python r1_paper.py score|pick|report
"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, str(Path(__file__).resolve().parent))
from accruals_paper import constituents, first  # 構成銘柄（車関連を除く）と表の読み取り

HERE = Path(__file__).resolve().parent
PICKS, RES = HERE / "r1_picks.csv", HERE / "r1_results.csv"
COST = 0.002


def fund(t):
    for k in range(3):
        try:
            tk = yf.Ticker(t)
            inc, cf, bs = tk.income_stmt, tk.cashflow, tk.balance_sheet
            ni, _ = first(inc, ["Net Income", "Net Income Common Stockholders"])
            gp, _ = first(inc, ["Gross Profit"])
            cfo, _ = first(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
            ta_s = bs.loc["Total Assets"].dropna().sort_index() if bs is not None and "Total Assets" in bs.index else pd.Series(dtype=float)
            ta = ta_s.iloc[-1] if len(ta_s) else np.nan
            ta_prev = ta_s.iloc[-2] if len(ta_s) > 1 else np.nan
            mcap = tk.fast_info.get("marketCap")
            return dict(ticker=t, ni=ni, gp=gp, cfo=cfo, ta=ta, ta_prev=ta_prev, mcap=mcap)
        except Exception:
            time.sleep(3)
    return dict(ticker=t)


def pick():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    univ = constituents()
    with ThreadPoolExecutor(4) as ex:
        F = pd.DataFrame(list(ex.map(fund, univ))).set_index("ticker")
    px = yf.download(univ, period="7y", auto_adjust=True, progress=False)["Close"].dropna(how="all")
    C = px.ffill()
    mom6 = C.iloc[-22] / C.iloc[-127] - 1                                     # 6か月の勢い（直近1か月を除く）
    mret = C.resample("ME").last().pct_change()
    last_me = mret.index[mret.index <= C.index[-1]][-1]
    if last_me.month == C.index[-1].month and C.index[-1] < last_me:           # 安全のため：完了した月末だけ使う
        last_me = mret.index[-2]
    past = mret[(mret.index.month == last_me.month) & (mret.index < last_me) & (mret.index >= last_me - pd.DateOffset(years=5, days=5))]
    season = past.mean()
    gpa, ey = F.gp / F.ta, F.ni / F.mcap
    sig = {
        "季節性": (season, False), "6か月の勢い": (mom6, False),
        "質と割安": ((gpa.rank(pct=True) + ey.rank(pct=True)) / 2, False),
        "利益の質": ((F.ni - F.cfo) / F.ta, True), "稼ぐ力": (gpa, False),
        "CF割安": (F.cfo / F.mcap, False), "投資を控える": (F.ta / F.ta_prev - 1, True),
    }
    rows = []
    for name, (v, asc) in sig.items():
        v = v.replace([np.inf, -np.inf], np.nan).reindex(univ).dropna()
        top = v.nsmallest(10) if asc else v.nlargest(10)
        rows += [dict(recorded_at_utc=now, part=name, ticker=t, value=x, weight=1 / 70) for t, x in top.items()]
    df = pd.DataFrame(rows)
    df.to_csv(PICKS, mode="a", header=not PICKS.exists(), index=False)
    print(f"{F.dropna(how='all').shape[0]}銘柄の決算、{C.shape[1]}銘柄の株価から選択")
    print(df.groupby("part").ticker.apply(list).to_string())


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
    allrec, rows = sorted(p.recorded_at_utc.unique()), []
    for r in todo:
        days = O.index[O.index > pd.Timestamp(r)]
        if len(days) == 0:
            continue
        d0 = days[0]
        if len(days[days.to_period("W-SUN") > d0.to_period("W-SUN")]) == 0:
            continue                                                         # その週がまだ終わっていない
        d1 = days[days.to_period("W-SUN") == d0.to_period("W-SUN")][-1]
        w = p[p.recorded_at_utc == r].groupby("ticker").weight.sum()
        ret = (C.loc[d1, w.index] / O.loc[d0, w.index] - 1)
        ok = ret.notna()
        port = (ret[ok] * w[ok]).sum() / w[ok].sum()
        k = allrec.index(r)
        prev = p[p.recorded_at_utc == allrec[k - 1]].groupby("ticker").weight.sum() if k else pd.Series(dtype=float)
        turn = (w.reindex(w.index.union(prev.index), fill_value=0) - prev.reindex(w.index.union(prev.index), fill_value=0)).abs().sum() / 2 if k else 1.0
        port -= COST * turn
        spy = C.loc[d1, "SPY"] / O.loc[d0, "SPY"] - 1
        rows.append(dict(recorded_at_utc=r, week_start=str(d0.date()), week_end=str(d1.date()), port=port, spy=spy,
                         excess=port - spy, turnover=turn))
    if rows:
        pd.DataFrame(rows).to_csv(RES, mode="a", header=not RES.exists(), index=False)


def report():
    lines = ["# R1 惜しい7つに均等：仮想運用レポート", "", f"更新：{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC。実際のお金は使っていない。", ""]
    if RES.exists():
        r = pd.read_csv(RES)
        ex = r.excess
        t = ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex))) if len(ex) > 1 else np.nan
        lines += [f"- 週数：{len(r)}　勝った週：{(ex > 0).mean():.0%}　1週あたりの差：平均 {ex.mean():+.2%}　t値 {t:.2f}",
                  f"- 毎週10万円の場合の累計：{(ex * 100000).sum():+,.0f}円", "", "| 週 | R1 | S&P500 | 差 |", "| --- | --- | --- | --- |"]
        lines += [f"| {a.week_start}〜{a.week_end} | {a.port:+.2%} | {a.spy:+.2%} | {a.excess:+.2%} |" for a in r.itertuples()]
    if PICKS.exists():
        p = pd.read_csv(PICKS)
        last = p[p.recorded_at_utc == p.recorded_at_utc.max()]
        lines += ["", f"## 今週の銘柄（{last.recorded_at_utc.iat[0][:10]} 記録）", ""]
        lines += [f"- {k}：{', '.join(v)}" for k, v in last.groupby("part").ticker.apply(list).items()]
    (HERE / "r1_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    {"pick": pick, "score": score, "report": report}[sys.argv[1]]()
