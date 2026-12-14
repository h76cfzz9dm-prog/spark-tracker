#!/usr/bin/env python3
"""SECの決算データ（Hugging Faceの写し）から、検証で使う3つの表をまとめて作り直す。
python fetch_sec_hf_all.py <parquetのフォルダ>  → approaches/data/sec_facts.csv.gz, sec_facts2.csv.gz, sec_facts3.csv.gz"""
import json, sys
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.dataset as ds, pyarrow.compute as pc
from bs4 import BeautifulSoup
ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1])
h = json.load(open(ROOT / "approaches/data/sp500_page.json"))["parse"]["text"]
cik = {}
for tr in BeautifulSoup(h, "html.parser").find("table", {"id": "constituents"}).find_all("tr")[1:]:
    td = [c.get_text(strip=True) for c in tr.find_all("td")]
    if len(td) >= 7 and td[6].isdigit():
        cik.setdefault(td[6].zfill(10), []).append(td[0].replace(".", "-"))
keys = pa.array(list(cik))
SETS = {
    "sec_facts.csv.gz": ["Assets", "Liabilities", "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                         "NetIncomeLoss", "ProfitLoss", "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                         "CostOfRevenue", "CostOfGoodsAndServicesSold", "GrossProfit", "NetCashProvidedByUsedInOperatingActivities",
                         "EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "sec_facts2.csv.gz": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock", "PaymentsForRepurchaseOfCommonStock", "ResearchAndDevelopmentExpense",
                          "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost", "InventoryNet", "AccountsReceivableNetCurrent", "Revenues",
                          "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "sec_facts3.csv.gz": ["AssetsCurrent", "LiabilitiesCurrent", "CashAndCashEquivalentsAtCarryingValue", "PaymentsToAcquirePropertyPlantAndEquipment", "Goodwill"],
}


def scan(file, items, itemcol):
    out = []
    d = ds.dataset(SRC / file)
    flt = pc.starts_with(pc.field("form"), "10-") & (pc.field("end") >= "2012")
    if items:
        flt = flt & pc.field(itemcol).isin(items)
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
    return pd.concat(out)


for fname, items in SETS.items():
    parts = [scan("Facts_UsGaap.parquet", items, "item")]
    if fname == "sec_facts.csv.gz":
        parts.append(scan("EntityCommonStockSharesOutstanding.parquet", None, None))
    df = pd.concat(parts)
    df.to_csv(ROOT / "approaches/data" / fname, index=False, compression="gzip")
    print(fname, len(df), "最新の提出日:", df.filed.max())
