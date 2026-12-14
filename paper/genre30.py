#!/usr/bin/env python3
"""
ジャンル別の「+30%狙い」予想の記録と採点（実際のお金は使わない）。
勝ち負け：記録の後の最初の始値で買ったことにし、6か月（126営業日）以内に終値が+30%に先に届けば勝ち、−20%に先に届けば負け。
どちらにも届かなければ6か月後の終値で判定（「判定なし」として、S&P500との差だけ記録）。車関連は除く。
基準の割合：同じジャンルの全銘柄で、2016年以降の各月末に買った場合の同じ勝ち負けの割合（genre30_base.json）。
python genre30.py base <価格フォルダ>   # 基準の割合を作る
python genre30.py report                # 採点とレポート（genre30_picks.csv を読む）
genre30_picks.csv の列：recorded_at_utc, genre, picker（AI／あなた）, ticker, thesis（なぜ+30%か）, kill（外れと認める条件）
"""
import sys, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
from bs4 import BeautifulSoup
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PICKS, BASE = HERE / "genre30_picks.csv", HERE / "genre30_base.json"
UP, DN, N = 0.30, -0.20, 126


def genres():
    h = json.load(open(ROOT / "approaches/data/sp500_page.json"))["parse"]["text"]
    out = {}
    for tr in BeautifulSoup(h, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:]:
        td = [c.get_text(strip=True) for c in tr.find_all("td")]
        if len(td) < 4:
            continue
        t, sec, sub = td[0].replace(".", "-"), td[2], td[3]
        if any(k in sub for k in ("Automobile", "Automotive", "Tires", "Motorcycle")) or t in ("NXPI", "ON"):
            continue
        g = []
        if any(k in sub for k in ("Semiconductor", "Electronic Components", "Electronic Manufacturing", "Electronic Equipment")):
            g.append("半導体・電子部品")
        if sec == "Information Technology":
            g.append("IT")
        if sec == "Energy":
            g.append("エネルギー")
        if sub in ("Electrical Components & Equipment", "Heavy Electrical Equipment", "Construction & Engineering"):
            g.append("電力設備・送配電")
        if sub == "Building Products":
            g.append("空調・冷却")
        for x in g:
            out.setdefault(x, []).append(t)
    return out


def race(px, i0):
    """px：終値の列、i0：買った日の位置。勝ち=1、負け=0、判定なし=None と、決着（または6か月後）までのリターン"""
    p0 = px.iat[i0]
    seg = px.iloc[i0 + 1:i0 + 1 + N] / p0 - 1
    up, dn = seg[seg >= UP], seg[seg <= DN]
    if len(up) and (not len(dn) or up.index[0] < dn.index[0]):
        return 1, UP, up.index[0]
    if len(dn):
        return 0, DN, dn.index[0]
    if len(seg) < N:
        return "途中", seg.iat[-1] if len(seg) else 0.0, None
    return None, seg.iat[-1], seg.index[-1]


def base(src):
    C = pd.read_parquet(Path(src) / "Close.parquet")
    me = C.resample("ME").last().index
    out = {}
    for g, ts in genres().items():
        res = []
        for t in [x for x in ts if x in C.columns]:
            s = C[t].dropna()
            for d in me[(me >= "2016-01-01") & (me <= C.index[-1] - pd.Timedelta(days=190))]:
                i = s.index.searchsorted(d, side="right") - 1
                if i < 0:
                    continue
                w, _, _ = race(s, i)
                if w in (0, 1, None):
                    res.append(w)
        r = pd.Series(res)
        out[g] = dict(n=len(r), win=float((r == 1).mean()), lose=float((r == 0).mean()), none=float(r.isna().mean()), members=len(ts))
    json.dump(out, open(BASE, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def report():
    import yfinance as yf, scipy.stats as sps
    lines = ["# ジャンル別の+30%狙い：予想の成績", "", f"更新：{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC。6か月以内に+30%に先に届けば勝ち、−20%に先に届けば負け。", ""]
    if not PICKS.exists():
        (HERE / "genre30_report.md").write_text("\n".join(lines + ["まだ予想がない。"]), encoding="utf-8"); return
    p = pd.read_csv(PICKS)
    b = json.load(open(BASE)) if BASE.exists() else {}
    px = yf.download(sorted(set(p.ticker) | {"SPY"}), start=pd.Timestamp(p.recorded_at_utc.min()[:10]) - pd.Timedelta(days=5),
                     auto_adjust=True, progress=False)
    O, C = px["Open"], px["Close"]
    rows = []
    for r in p.itertuples():
        days = O.index[O.index > pd.Timestamp(r.recorded_at_utc[:10])]
        if r.ticker not in C.columns or len(days) == 0:
            rows.append(dict(**r._asdict(), result="未開始", ret=np.nan, spy=np.nan)); continue
        d0 = days[0]
        s = pd.concat([pd.Series({d0: O.at[d0, r.ticker]}), C[r.ticker].loc[d0:].dropna()]).loc[lambda x: ~x.index.duplicated()]
        w, ret, dend = race(s, 0)
        sp = C["SPY"].loc[d0:]
        spr = (sp.loc[:dend].iat[-1] if dend is not None else sp.iat[-1]) / O.at[d0, "SPY"] - 1
        rows.append(dict(**r._asdict(), result={1: "勝ち", 0: "負け", None: "判定なし"}.get(w, "途中"), ret=ret, spy=spr))
    df = pd.DataFrame(rows)
    df.drop(columns=["Index"], errors="ignore").to_csv(HERE / "genre30_results.csv", index=False)
    lines += ["| ジャンル | 予想した人 | 予想数 | 決着 | 勝ち | 勝率 | 基準の勝率 | p値（基準より上か） |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (g, who), x in df.groupby(["genre", "picker"]):
        dec = x[x.result.isin(["勝ち", "負け", "判定なし"])]
        k = int((dec.result == "勝ち").sum())
        bw = b.get(g, {}).get("win", np.nan)
        pv = sps.binomtest(k, len(dec), bw, alternative="greater").pvalue if len(dec) and bw == bw else np.nan
        lines.append(f"| {g} | {who} | {len(x)} | {len(dec)} | {k} | {k / len(dec):.0%} | {bw:.0%} | {pv:.2f} |" if len(dec)
                     else f"| {g} | {who} | {len(x)} | 0 | 0 | ― | {bw:.0%} | ― |")
    lines += ["", "| 記録日 | ジャンル | 予想した人 | 銘柄 | 状態 | リターン | 同じ期間のS&P500 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r.recorded_at_utc[:10]} | {r.genre} | {r.picker} | {r.ticker} | {r.result} | {r.ret:+.1%} | {r.spy:+.1%} |" for r in df.itertuples() if r.ret == r.ret]
    # 大きな動き：記録後に、1日で±7%以上、または5営業日で±15%以上動いた日（S&P500の動きも並べる）。前後のSNSと情勢を調べる対象
    mv = []
    for t in sorted(set(df.ticker)):
        if t not in C.columns: continue
        st = pd.Timestamp(df[df.ticker == t].recorded_at_utc.min()[:10])
        c = C[t].loc[st:].dropna(); sp = C["SPY"].loc[st:]
        r1, r5 = c.pct_change(), c.pct_change(5)
        for d in c.index[(r1.abs() >= 0.07) | (r5.abs() >= 0.15)]:
            mv.append(dict(date=d.date(), ticker=t, d1=r1[d], d5=r5[d], spy1=sp.pct_change().get(d, np.nan)))
    mv = pd.DataFrame(mv, columns=["date", "ticker", "d1", "d5", "spy1"])
    mv.to_csv(HERE / "genre30_moves.csv", index=False)
    lines += ["", "## 大きな動き（1日±7%以上、または5営業日±15%以上）", ""]
    lines += ["まだない。"] if mv.empty else ["| 日付 | 銘柄 | 1日 | 5日 | S&P500（1日） |", "| --- | --- | --- | --- | --- |"] + \
             [f"| {r.date} | {r.ticker} | {r.d1:+.1%} | {r.d5:+.1%} | {r.spy1:+.1%} |" for r in mv.itertuples()]
    (HERE / "genre30_report.md").write_text("\n".join(lines), encoding="utf-8")


def rule(src):
    """ルール側の予想：月に1回、各ジャンルで6か月の勢い（直近1か月を除く）が強い上位3銘柄。その月にもう記録していれば何もしない"""
    now = datetime.now(timezone.utc)
    if PICKS.exists():
        p = pd.read_csv(PICKS)
        if ((p.picker == "ルール") & (p.recorded_at_utc.str[:7] == now.strftime("%Y-%m"))).any():
            print("今月のルールの予想は記録済み"); return
    C = pd.read_parquet(Path(src) / "Close.parquet").ffill()
    mom = C.iloc[-22] / C.iloc[-127] - 1
    rows = []
    for gname, mem in genres().items():
        for t in mom.reindex([x for x in mem if x in C.columns]).dropna().nlargest(3).index:
            rows.append(dict(recorded_at_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"), genre=gname, picker="ルール", ticker=t,
                             thesis=f"ジャンル内で6か月の勢いが上位（{mom[t]:+.0%}）", kill="−20%"))
    pd.DataFrame(rows).to_csv(PICKS, mode="a", header=not PICKS.exists(), index=False)
    print(pd.DataFrame(rows)[["genre", "ticker", "thesis"]].to_string(index=False))


if __name__ == "__main__":
    {"base": lambda: base(sys.argv[2]), "rule": lambda: rule(sys.argv[2]), "report": report}[sys.argv[1]]()
