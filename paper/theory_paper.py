#!/usr/bin/env python3
"""
論理から作った組み合わせ A〜D の仮想運用（実際のお金は使わない）。
材料37個の今週の10銘柄を、過去検証と同じプログラム（approaches/batch6_hyst.py の読み込み部分）で最新日について計算する。
A 全部 / B 値動きが似ていない8つ / C 利益の質を軸に7つ / D 決算系だけ（中身は approaches/results/batch7/r1like_sets.json に固定）
各組み合わせは材料に資金を均等に分け、材料ごとに10銘柄を等金額（重なった銘柄は合算）。車関連は除く。
python theory_paper.py <価格フォルダ> pick   /   python theory_paper.py - score|report
"""
import sys, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SETS = json.load(open(ROOT / "approaches/results/batch7/r1like_sets.json", encoding="utf-8"))
PICKS, RES, STATE = HERE / "theory_picks.csv", HERE / "theory_results.csv", HERE / "theory_state.json"
COST = 0.002


def pick(src):
    sys.argv = [str(ROOT / "approaches/batch6_hyst.py"), src, "lib"]
    ns = {"__file__": str(ROOT / "approaches/batch6_hyst.py"), "__name__": "lib"}
    exec((ROOT / "approaches/batch6_hyst.py").read_text(encoding="utf-8").split('CANDS = {f"{m}版')[0], ns)
    g, POOL = ns["g"], ns["POOL"]
    import accruals_paper as A
    sec = json.load(open(ROOT / "approaches/data/sp500_page.json"))["parse"]["text"]
    from bs4 import BeautifulSoup
    car = set()
    for tr in BeautifulSoup(sec, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:]:
        td = [c.get_text(strip=True) for c in tr.find_all("td")]
        if td and (any(k in td[3] for k in ("Automobile", "Automotive", "Tires", "Motorcycle")) or td[0] in A.CAR_HEAVY):
            car.add(td[0].replace(".", "-"))
    s = len(g["days"]) - 1                                   # 最新の終値の日で判断
    state = json.load(open(STATE)) if STATE.exists() else {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    held_by = {}
    for m in SETS["A 条件を満たした全部"]:
        mode = m[0] if m[:2] in ("H版", "M版") else "N"
        grp, nm = (m[3:] if mode != "N" else m).split(":", 1)
        fn, asc = POOL[grp][nm]
        v = fn(s)
        v = v[v.index.isin(g["eligible"](s)) & ~v.index.isin(car)].dropna()
        order = list(v.sort_values(ascending=asc).index)
        st = state.get(m, {"held": [], "k": 0})
        if mode == "H":
            top30 = set(order[:30]); new = [h for h in st["held"] if h in top30]
            for t in order:
                if len(new) >= 10: break
                if t not in new: new.append(t)
        elif mode == "M":
            new = order[:10] if (st["k"] % 4 == 0 or not st["held"]) else st["held"]
        else:
            new = order[:10]
        state[m] = {"held": new, "k": st["k"] + 1}
        held_by[m] = new
    rows = []
    for setname, mats in SETS.items():
        for m in mats:
            for t in held_by[m]:
                rows.append(dict(recorded_at_utc=now, set=setname, material=m, ticker=t, weight=1 / (10 * len(mats))))
    pd.DataFrame(rows).to_csv(PICKS, mode="a", header=not PICKS.exists(), index=False)
    json.dump(state, open(STATE, "w"), ensure_ascii=False)
    print("判断日:", g["days"][s].date(), " 記録:", len(rows), "行")
    for k in SETS:
        w = pd.DataFrame(rows).query("set == @k").groupby("ticker").weight.sum().nlargest(5)
        print(k, "上位:", w.round(3).to_dict())


def score():
    import yfinance as yf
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
        if len(days) == 0 or len(days[days.to_period("W-SUN") > days[0].to_period("W-SUN")]) == 0:
            continue
        d0 = days[0]; d1 = days[days.to_period("W-SUN") == d0.to_period("W-SUN")][-1]
        spy = C.loc[d1, "SPY"] / O.loc[d0, "SPY"] - 1
        k = allrec.index(r)
        for setname in SETS:
            w = p[(p.recorded_at_utc == r) & (p.set == setname)].groupby("ticker").weight.sum()
            ret = C.loc[d1, w.index] / O.loc[d0, w.index] - 1
            ok = ret.notna()
            port = (ret[ok] * w[ok]).sum() / w[ok].sum()
            if k:
                pw = p[(p.recorded_at_utc == allrec[k - 1]) & (p.set == setname)].groupby("ticker").weight.sum()
                u = w.index.union(pw.index)
                turn = (w.reindex(u, fill_value=0) - pw.reindex(u, fill_value=0)).abs().sum() / 2
            else:
                turn = 1.0
            port -= COST * turn
            rows.append(dict(recorded_at_utc=r, set=setname, week_start=str(d0.date()), week_end=str(d1.date()),
                             port=port, spy=spy, excess=port - spy, turnover=turn))
    if rows:
        pd.DataFrame(rows).to_csv(RES, mode="a", header=not RES.exists(), index=False)


def report():
    lines = ["# 論理から作った組み合わせ A〜D：仮想運用レポート", "", f"更新：{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC。実際のお金は使っていない。", ""]
    if RES.exists():
        r = pd.read_csv(RES)
        lines += ["| 組み合わせ | 週数 | 勝った週 | 1週あたりの差（平均） | 累計の差（毎週10万円） |", "| --- | --- | --- | --- | --- |"]
        for k, x in r.groupby("set"):
            lines.append(f"| {k} | {len(x)} | {(x.excess > 0).mean():.0%} | {x.excess.mean():+.2%} | {(x.excess * 100000).sum():+,.0f}円 |")
    else:
        lines.append("まだ採点した週がない。")
    (HERE / "theory_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    {"pick": lambda: pick(sys.argv[1]), "score": score, "report": report}[sys.argv[2]]()
