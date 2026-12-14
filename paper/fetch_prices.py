#!/usr/bin/env python3
"""仮想運用用の株価をまとめて取る（過去検証と同じ形）。python fetch_prices.py <出力フォルダ>
Open/Close（配当・分割込みの調整後）、Volume、RawClose（実際の株価）、SplitAfter（その日より後の分割の倍率）"""
import sys, json
from pathlib import Path
import pandas as pd, yfinance as yf
from bs4 import BeautifulSoup
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parent.parent
h = json.load(open(ROOT / "approaches/data/sp500_page.json"))["parse"]["text"]
tk = [tr.find_all("td")[0].get_text(strip=True).replace(".", "-")
      for tr in BeautifulSoup(h, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:] if tr.find_all("td")]
d = yf.download(sorted(set(tk)) + ["SPY"], start="2015-01-01", auto_adjust=False, actions=True, progress=False, threads=True)
f = d["Adj Close"] / d["Close"]
(d["Open"] * f).to_parquet(out / "Open.parquet")
d["Adj Close"].to_parquet(out / "Close.parquet")
d["Volume"].to_parquet(out / "Volume.parquet")
sp = d["Stock Splits"].replace(0, 1).fillna(1)
after = sp[::-1].cumprod()[::-1].shift(-1).fillna(1)
after.drop(columns="SPY", errors="ignore").to_parquet(out / "SplitAfter.parquet")
(d["Close"] * after).drop(columns="SPY", errors="ignore").to_parquet(out / "RawClose.parquet")
print(d["Close"].shape, d.index[-1].date())
