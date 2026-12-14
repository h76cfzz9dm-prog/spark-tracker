#!/usr/bin/env python3
"""決算データの入手（SECは自動取得を拒否したため、SECの companyfacts を写した公開データを使う）
出典：Hugging Face DenyTranDFW/edgar_xbrl_companyfacts（GPL、2026年10月までの提出分）
Facts_UsGaap.parquet と EntityCommonStockSharesOutstanding.parquet を <フォルダ> に置いて実行：
python fetch_sec_hf.py <フォルダ>  →  approaches/data/sec_facts.csv.gz（S&P500の現在の構成銘柄・必要な項目だけ）"""
import json, sys
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.dataset as ds, pyarrow.compute as pc
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
h = json.load(open(ROOT / "approaches/data/sp500_page.json"))["parse"]["text"]
cik = {}
for tr in BeautifulSoup(h, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:]:
    td = [c.get_text(strip=True) for c in tr.find_all("td")]
    if len(td) >= 7 and td[6].isdigit():
        cik.setdefault(td[6].zfill(10), []).append(td[0].replace(".", "-"))
keys = pa.array(list(cik))
C = ["Assets", "Liabilities", "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
     "NetIncomeLoss", "ProfitLoss", "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
     "CostOfRevenue", "CostOfGoodsAndServicesSold", "GrossProfit", "NetCashProvidedByUsedInOperatingActivities",
     "EarningsPerShareDiluted", "EarningsPerShareBasic"]
out = []
for f, itemcol, unitcol in [("Facts_UsGaap", "item", "unit_type"), ("EntityCommonStockSharesOutstanding", None, "unit")]:
    d = ds.dataset(Path(sys.argv[1]) / f"{f}.parquet")
    flt = pc.starts_with(pc.field("form"), "10-") & (pc.field("end") >= "2012")
    if itemcol:
        flt = flt & pc.field(itemcol).isin(C)
    cols = [c for c in ["source_folder", itemcol, "val_dec", "start" if itemcol else None, "end", "filed", "form"] if c]
    for b in d.scanner(columns=cols, filter=flt, batch_size=200_000).to_batches():
        b = b.filter(pc.is_in(pc.utf8_slice_codeunits(b.column("source_folder"), 3, 13), value_set=keys))
        if b.num_rows == 0:
            continue
        t = b.to_pandas()
        t["concept"] = t[itemcol] if itemcol else "EntityCommonStockSharesOutstanding"
        if not itemcol:
            t["start"] = None
        t["val"] = t.val_dec.astype(float)
        t["ticker"] = t.source_folder.str[3:13].map(cik)
        out.append(t.explode("ticker")[["ticker", "concept", "val", "start", "end", "filed", "form"]])
pd.concat(out).to_csv(ROOT / "approaches/data/sec_facts.csv.gz", index=False, compression="gzip")
