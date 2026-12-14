#!/usr/bin/env python3
"""
監視銘柄のSNS記録係（2026-12-14追加）
ジャンル別+30%狙いの銘柄（paper/genre30_picks.csv）について、StockTwitsの投稿の勢いを3時間ごとに data/watch.csv に残す。
話題ランキングに入らない地味な銘柄でも、大きく動いた前後のSNSの変化をあとで見られるようにするため。
1回の取得で最新30件の投稿が返るので、30件にかかった時間から「1時間あたりの投稿数」を推定する。
"""
import csv, datetime as dt, sys, time
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "watch.csv"
UA = {"User-Agent": "Mozilla/5.0 (spark-tracker personal research)"}
HEAD = ["ts_utc", "ticker", "watchers", "n", "per_hour", "last24h", "bull", "bear", "newest_utc"]


def tickers():
    p = ROOT / "paper" / "genre30_picks.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return sorted({r["ticker"] for r in csv.DictReader(f)})


def main():
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    rows, err = [], 0
    for t in tickers():
        try:
            r = requests.get(f"https://api.stocktwits.com/api/2/streams/symbol/{t}.json", headers=UA, timeout=30)
            r.raise_for_status()
            js = r.json()
            ms = js.get("messages", [])
            ts = [dt.datetime.fromisoformat(m["created_at"].replace("Z", "+00:00")) for m in ms]
            span = (max(ts) - min(ts)).total_seconds() / 3600 if len(ts) > 1 else None
            sent = [((m.get("entities") or {}).get("sentiment") or {}).get("basic") for m in ms]
            rows.append([now.isoformat(), t, (js.get("symbol") or {}).get("watchlist_count", ""), len(ms),
                         round(len(ms) / span, 2) if span else "", sum(now - x < dt.timedelta(hours=24) for x in ts),
                         sent.count("Bullish"), sent.count("Bearish"), max(ts).isoformat() if ts else ""])
        except Exception as e:
            err += 1
            print("エラー:", t, e, file=sys.stderr)
        time.sleep(1)
    new = not OUT.exists()
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEAD)
        w.writerows(rows)
    print(f"{now.isoformat()} 監視{len(rows)}銘柄を記録（エラー{err}）")


if __name__ == "__main__":
    main()
