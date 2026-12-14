#!/usr/bin/env python3
"""SEC EDGARから、S&P500の現在の構成銘柄の決算データ（XBRL）を取ってきて、必要な項目だけ保存する。
提出日（filed）を残すので「その時点で知り得た情報」だけで検証できる。"""
import gzip, json, time
from pathlib import Path
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
UA = {"User-Agent": "spark-tracker personal research h76cfzz9dm-prog@users.noreply.github.com"}
CONCEPTS = {
    "us-gaap": ["Assets", "Liabilities", "StockholdersEquity",
                "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                "NetIncomeLoss", "ProfitLoss", "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet", "CostOfRevenue", "CostOfGoodsAndServicesSold", "GrossProfit",
                "NetCashProvidedByUsedInOperatingActivities", "EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "dei": ["EntityCommonStockSharesOutstanding"],
}
h = json.load(open(ROOT / "approaches/data/sp500_page.json"))["parse"]["text"]
cik = {}
for tr in BeautifulSoup(h, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:]:
    td = [c.get_text(strip=True) for c in tr.find_all("td")]
    if len(td) >= 7 and td[6].isdigit():
        cik[td[0].replace(".", "-")] = int(td[6])
tickers = list(cik)
rows, miss = [], []
for t in tickers:
    if t not in cik:
        miss.append(t); continue
    for k in range(3):
        r = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik[t]:010d}.json", headers=UA, timeout=60)
        if r.status_code == 200: break
        time.sleep(2)
    time.sleep(0.15)
    if r.status_code != 200:
        miss.append(t)
        if len(miss) == 5 and not rows:
            raise SystemExit(f"SECに接続できません: {r.status_code} {r.text[:200]}")
        continue
    facts = r.json().get("facts", {})
    for tax, names in CONCEPTS.items():
        for n in names:
            for unit, lst in facts.get(tax, {}).get(n, {}).get("units", {}).items():
                for f in lst:
                    if f.get("form", "").startswith(("10-K", "10-Q")) and f.get("end", "") >= "2012":
                        rows.append((t, n, unit, f["val"], f.get("start"), f["end"], f["filed"], f["form"], f.get("fp")))
df = pd.DataFrame(rows, columns=["ticker", "concept", "unit", "val", "start", "end", "filed", "form", "fp"])
out = ROOT / "approaches/data/sec_facts.csv.gz"
df.to_csv(out, index=False, compression="gzip")
print(len(df), "rows,", df.ticker.nunique(), "tickers; missing:", miss)
