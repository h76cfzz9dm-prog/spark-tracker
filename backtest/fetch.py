"""S&P500の構成銘柄とウィキペディア記事名を取り、2016年以降の毎日の閲覧数を集める（礼儀正しく1件ずつ）"""
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote, unquote

import pandas as pd
import requests
from bs4 import BeautifulSoup

UA = {"User-Agent": "spark-tracker/1.0 (https://github.com/h76cfzz9dm-prog/spark-tracker; personal research) python-requests"}
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
S = requests.Session()
S.headers.update(UA)


def get(url, **kw):
    for i in range(5):
        r = S.get(url, timeout=60, **kw)
        if r.status_code == 429:
            time.sleep(5 * (i + 1))
            continue
        return r
    return r


def sp500():
    r = get("https://en.wikipedia.org/w/api.php",
            params=dict(action="parse", page="List of S&P 500 companies", prop="text", format="json", formatversion=2))
    soup = BeautifulSoup(r.json()["parse"]["text"], "html.parser")
    rows = []
    for tr in soup.find("table", {"id": "constituents"}).find_all("tr")[1:]:
        td = tr.find_all("td")
        if len(td) < 2:
            continue
        a = td[1].find("a")
        href = a.get("href", "") if a else ""
        rows.append((td[0].get_text(strip=True), td[1].get_text(strip=True),
                     unquote(href.split("/wiki/")[-1]) if href.startswith("/wiki/") else None))
    return pd.DataFrame(rows, columns=["symbol", "name", "wiki"])


def views(title):
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
           f"{quote(title, safe='')}/daily/20160101/20261213")
    r = get(url)
    if r.status_code != 200:
        return None
    return {it["timestamp"][:8]: it["views"] for it in r.json().get("items", [])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = sp500()
    df.to_csv(OUT / "sp500.csv", index=False)
    store = OUT / "views.json"
    data = json.loads(store.read_text()) if store.exists() else {}
    for i, r in df.iterrows():
        if r.symbol in data or not isinstance(r.wiki, str) or not r.wiki:
            continue
        v = views(r.wiki)
        if v:
            data[r.symbol] = v
        if i % 50 == 0:
            store.write_text(json.dumps(data))
            print(i, len(data), flush=True)
        time.sleep(0.25)
    store.write_text(json.dumps(data))
    print("done", len(df), len(data))


if __name__ == "__main__":
    main()
