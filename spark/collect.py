#!/usr/bin/env python3
"""
SNSの「火種」記録係

数時間おきに実行し、まだ話題は小さいのに急に話題が増え始めた米国株を、
見つけた時刻つきで data/sparks.csv に記録する。AIは使わない。

データ元:
- ApeWisdom: Redditの株の掲示板での言及回数（今と24時間前）
- StockTwits: 投資家向けSNSで、いま投稿が急増している銘柄の一覧
"""
import csv
import datetime as dt
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SNAP = DATA / "snapshots.csv"
SPARKS = DATA / "sparks.csv"
UA = {"User-Agent": "Mozilla/5.0 (spark-tracker personal research)"}

# 「火種」の条件（v1、2026-12-14に固定。変えたらバージョンを上げる）
RULE_VERSION = "v1"
BASE_MAX = 20        # 24時間前の言及回数がこれ以下（まだ小さい話題）
GROWTH_MIN = 3.0     # 24時間で3倍以上に増えた
NOW_MIN = 15         # 今の言及回数がこれ以上（偶然の1〜2件を除く）
DEDUPE_DAYS = 7      # 同じ銘柄は7日に1回だけ記録
EXCLUDE = {"SPY", "QQQ", "IWM", "DIA", "VOO", "VTI", "TQQQ", "SQQQ", "UVXY", "VIX", "SPX",
           "GDP", "CEO", "IPO", "ETF", "USA", "AI", "DD", "YOLO", "FOMC", "CPI"}
TICKER_RE = re.compile(r"^[A-Z]{1,5}$")


def now_utc():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def fetch_apewisdom(pages=3):
    rows = []
    for p in range(1, pages + 1):
        r = requests.get(f"https://apewisdom.io/api/v1.0/filter/all-stocks/page/{p}", headers=UA, timeout=30)
        r.raise_for_status()
        js = r.json()
        rows += js.get("results", [])
        if p >= js.get("pages", 1):
            break
    return rows


def fetch_stocktwits():
    r = requests.get("https://api.stocktwits.com/api/2/trending/symbols.json", headers=UA, timeout=30)
    r.raise_for_status()
    return r.json().get("symbols", [])


def append_csv(path, header, rows):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


def recent_sparks(ts):
    seen = set()
    if SPARKS.exists():
        with SPARKS.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                t = dt.datetime.fromisoformat(r["detected_at_utc"])
                if ts - t < dt.timedelta(days=DEDUPE_DAYS):
                    seen.add(r["ticker"])
    return seen


def last_stocktwits_set():
    """前回の記録でStockTwitsの急上昇一覧に入っていた銘柄"""
    if not SNAP.exists():
        return None
    last_ts, tickers = None, set()
    with SNAP.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source"] != "stocktwits":
                continue
            if r["ts_utc"] != last_ts:
                last_ts, tickers = r["ts_utc"], set()
            tickers.add(r["ticker"])
    return tickers if last_ts else None


def main():
    DATA.mkdir(exist_ok=True)
    ts = now_utc()
    ts_s = ts.isoformat()
    snaps, sparks, errors = [], [], []
    seen = recent_sparks(ts)

    try:
        for r in fetch_apewisdom():
            tk = str(r.get("ticker", "")).upper()
            if not TICKER_RE.match(tk) or tk in EXCLUDE:
                continue
            now_m = int(r.get("mentions") or 0)
            base = int(r.get("mentions_24h_ago") or 0)
            snaps.append([ts_s, "apewisdom", tk, now_m, base, r.get("rank"), r.get("rank_24h_ago")])
            if (base <= BASE_MAX and now_m >= NOW_MIN and now_m >= GROWTH_MIN * max(base, 1)
                    and tk not in seen):
                sparks.append([ts_s, tk, "apewisdom", now_m, base, RULE_VERSION])
                seen.add(tk)
    except Exception as e:  # 片方が落ちても、もう片方は記録する
        errors.append(f"apewisdom: {e}")

    try:
        prev = last_stocktwits_set()
        for i, s in enumerate(fetch_stocktwits(), 1):
            tk = str(s.get("symbol", "")).upper()
            if not TICKER_RE.match(tk) or tk in EXCLUDE or s.get("region", "US") != "US":
                continue
            snaps.append([ts_s, "stocktwits", tk, "", "", i, ""])
            # 前回は一覧に無く、今回新しく急上昇に入った銘柄（初回実行時は記録しない）
            if prev is not None and tk not in prev and tk not in seen:
                sparks.append([ts_s, tk, "stocktwits_new", "", "", RULE_VERSION])
                seen.add(tk)
    except Exception as e:
        errors.append(f"stocktwits: {e}")

    append_csv(SNAP, ["ts_utc", "source", "ticker", "mentions", "mentions_24h_ago", "rank", "rank_24h_ago"], snaps)
    append_csv(SPARKS, ["detected_at_utc", "ticker", "source", "mentions", "mentions_24h_ago", "rule"], sparks)
    print(f"{ts_s} 取得{len(snaps)}件 / 新しい火種{len(sparks)}件: {[s[1] for s in sparks]}")
    for e in errors:
        print("エラー:", e, file=sys.stderr)
    return 1 if len(errors) == 2 else 0


if __name__ == "__main__":
    sys.exit(main())
