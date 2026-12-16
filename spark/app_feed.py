#!/usr/bin/env python3
"""
アプリ用のデータ（docs/data/app.json）を作る。GitHub Pages の画面がこれを読む。
米国の取引時間中は15分ごと、それ以外は3時間ごとに更新（.github/workflows/live.yml と spark.yml）。
中身：各ルールの今の銘柄と、記録した日からのS&P500との差／ジャンル別+30%狙いの進み具合／大きな動き／監視銘柄のSNSの勢い／火種
"""
import csv, json, math, sys, datetime as dt
from pathlib import Path
import pandas as pd, yfinance as yf
ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "paper"
sys.path.insert(0, str(P))
import genre30 as G

def last(name):
    p = pd.read_csv(P / f"{name}_picks.csv")
    return p[p.recorded_at_utc == p.recorded_at_utc.max()]

def clean(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)): return None
    return round(x, 5) if isinstance(x, float) else x

def main():
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    sets = []
    a = last("accruals"); sets.append(("利益の質", a.recorded_at_utc.iat[0], {t: 1 / len(a) for t in a.ticker}))
    r = last("r1"); sets.append(("R1", r.recorded_at_utc.iat[0], r.groupby("ticker").weight.sum().to_dict()))
    l = last("loser"); sets.append(("12か月で最も弱い株", l.recorded_at_utc.iat[0], {t: 1 / len(l) for t in l.ticker}))
    th = last("theory")
    for s, x in th.groupby("set"):
        sets.append(("論理" + s, x.recorded_at_utc.iat[0], x.groupby("ticker").weight.sum().to_dict()))
    gold = pd.read_csv(P / "gold_decisions.csv").iloc[-1]
    gp = pd.read_csv(P / "genre30_picks.csv")
    tick = sorted(set().union(*[set(w) for _, _, w in sets]) | set(gp.ticker) | {"SPY", "GLD"})
    start = pd.Timestamp(min([s[1][:10] for s in sets] + [gp.recorded_at_utc.min()[:10]])) - pd.Timedelta(days=7)
    px = yf.download(tick, start=start, auto_adjust=True, progress=False)
    O, C = px["Open"].copy(), px["Close"].copy()
    # Yahoo の日足が直近の取引日だけ空（NaN）で返ることがある。その日は1時間足から始値と終値を作って埋める
    holes = [d for d in C.index[-5:] if C.loc[d].isna().mean() > 0.5]
    if holes:
        try:
            h = yf.download(tick, period="7d", interval="1h", auto_adjust=True, progress=False)
            hd = h.index.tz_convert("America/New_York").date if h.index.tz is not None else h.index.date
            for d in holes:
                m = hd == d.date()
                if m.any():
                    ho, hc = h["Open"][m], h["Close"][m]
                    O.loc[d] = O.loc[d].fillna(ho.bfill().iloc[0])
                    C.loc[d] = C.loc[d].fillna(hc.ffill().iloc[-1])
        except Exception as e:
            print("1時間足での穴埋めに失敗:", e)
    C = C.dropna(how="all").ffill()
    O = O.loc[C.index]
    lastp, prevp = C.iloc[-1], C.iloc[-2]

    def since(t, rec):
        d = O.index[O.index > pd.Timestamp(rec[:10])]
        if len(d) == 0 or t not in C.columns or pd.isna(O.at[d[0], t]): return None
        return float(lastp[t] / O.at[d[0], t] - 1)

    methods = []
    for name, rec, w in sets:
        tot = sum(w.values())
        rows = [dict(t=t, w=v / tot, ret=since(t, rec), today=float(lastp[t] / prevp[t] - 1) if t in C.columns else None) for t, v in w.items()]
        ok = [x for x in rows if x["ret"] is not None]
        ret = sum(x["w"] * x["ret"] for x in ok) / max(sum(x["w"] for x in ok), 1e-9) if ok else None
        spy = since("SPY", rec)
        # 日ごとの「S&P500との差」の推移（グラフ用）。記録日の次の取引日の始値から
        path = []
        d = O.index[O.index > pd.Timestamp(rec[:10])]
        if len(d):
            ws = pd.Series({t: v / tot for t, v in w.items() if t in C.columns})
            rel = C[ws.index].loc[d[0]:] / O.loc[d[0], ws.index] - 1
            port = (rel * ws).sum(axis=1) / ws[rel.columns].sum()
            sp = C["SPY"].loc[d[0]:] / O.at[d[0], "SPY"] - 1
            path = [dict(date=str(i.date()), diff=round(float(port[i] - sp[i]), 5)) for i in port.index]
        methods.append(dict(name=name, short=name.split(" ")[0], recorded=rec, ret=ret, spy=spy, diff=None if ret is None or spy is None else ret - spy,
                            path=path, picks=sorted(rows, key=lambda x: -x["w"])))
    gold_asset = str(gold["asset"])
    methods.append(dict(name="金と株の勢い", short="金と株の勢い", path=[], recorded=str(gold["decided_at"]), holding=gold_asset,
                        ret=since(gold_asset, str(gold["decided_at"])), spy=since("SPY", str(gold["decided_at"])), picks=[]))

    base = json.load(open(P / "genre30_base.json"))
    races = []
    for x in gp.itertuples():
        d = O.index[O.index > pd.Timestamp(x.recorded_at_utc[:10])]
        if x.ticker not in C.columns or len(d) == 0:
            races.append(dict(genre=x.genre, picker=x.picker, t=x.ticker, status="未開始", recorded=x.recorded_at_utc)); continue
        s = pd.concat([pd.Series({d[0]: O.at[d[0], x.ticker]}), C[x.ticker].loc[d[0]:].dropna()]).loc[lambda q: ~q.index.duplicated()]
        w, ret, dend = G.race(s, 0)
        races.append(dict(genre=x.genre, picker=x.picker, t=x.ticker, recorded=x.recorded_at_utc, thesis=x.thesis,
                          status={1: "勝ち", 0: "負け", None: "判定なし"}.get(w, "途中"), ret=float(ret),
                          hi=float(s.max() / s.iat[0] - 1), lo=float(s.min() / s.iat[0] - 1),
                          deadline=str((d[0] + pd.tseries.offsets.BDay(G.N)).date()),
                          path=[round(float(v / s.iat[0] - 1), 4) for v in s.values]))

    moves = pd.read_csv(P / "genre30_moves.csv").to_dict("records") if (P / "genre30_moves.csv").exists() else []
    sns = []
    wp = ROOT / "data" / "watch.csv"
    if wp.exists():
        wdf = pd.read_csv(wp)
        for t, x in wdf.groupby("ticker"):
            ts = pd.to_datetime(x.ts_utc, utc=True); cur = x.iloc[-1]
            avg = x.per_hour[(ts < ts.iloc[-1]) & (ts >= ts.iloc[-1] - pd.Timedelta(days=7))].mean()  # 直前7日の平均
            sns.append(dict(t=t, per_hour=cur.per_hour, avg7d=avg, ratio=cur.per_hour / avg if avg and avg > 0 else None,
                            bull=int(cur.bull), bear=int(cur.bear), watchers=cur.watchers, at=cur.ts_utc))
    sp = pd.read_csv(ROOT / "data" / "sparks.csv").tail(15).iloc[::-1].to_dict("records")

    out = dict(updated_at=now.isoformat(), price_time=str(C.index[-1].date()),
               spy=dict(price=float(lastp["SPY"]), today=float(lastp["SPY"] / prevp["SPY"] - 1)),
               methods=methods, genre_base={k: v["win"] for k, v in base.items()}, races=races, moves=moves, sns=sns, sparks=sp)
    txt = json.dumps(out, ensure_ascii=False, default=str)
    txt = txt.replace("NaN", "null").replace("Infinity", "null")
    (ROOT / "docs" / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "data" / "app.json").write_text(txt, encoding="utf-8")
    print("app.json", len(txt), "bytes", now.isoformat())

if __name__ == "__main__":
    main()
