#!/usr/bin/env python3
"""入れ替えを減らす新しい論理（結果を見る前に決めた手順）
対象：2016〜2021年で「コスト前のアルファ>0」かつ「毎週の入れ替え5%以上」の方法38個（裏・機械学習は除く）
H版（ヒステリシス）：上位10位で買い、30位より下に落ちるまで持つ / M版：4週に1回だけ入れ替える
選び方：S&P500との差>0、アルファ>0、コロナ除外でもアルファ>0、3期間中2つ以上でアルファ>0 のうち t値の上位3つを2022年以降で確認（ホルム法）
python batch6_hyst.py <価格フォルダ> explore|confirm
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
SRC, MODE = sys.argv[1], sys.argv[2]


def load(script):
    sys.argv = [str(HERE / script), SRC, "lib"]
    ns = {"__file__": str(HERE / script), "__name__": "lib"}
    try:
        exec((HERE / script).read_text(encoding="utf-8"), ns)
    except SystemExit:
        pass
    return ns


B3 = load("batch3_stocks.py")
B4 = load("batch4_psych.py")
g = B3["g"]
POOL = {"株価": g["PRICE_CANDS"], "決算": g["CANDS"], "後半50": B3["B"]["CANDS"], "3回目": B3["CANDS"], "心理": B4["CANDS"]}
D = pd.read_csv(HERE / "results" / "meta_methods.csv")
T = D[(D.gross_alpha > 0) & (D.turnover >= 0.05) & (D.group != "裏")]
BASE = {f"{r.group}:{r.name}": POOL[r.group][r.name] for r in T.itertuples()}
SIG, WR, SPYW, elig, evaluate = g["SIG"], g["WR"], g["SPYW"], g["eligible"], g["evaluate"]
OUT = HERE / "results" / "batch6"
OUT.mkdir(parents=True, exist_ok=True)


def run2(fn, asc, wks, mode):
    held, rows = [], []
    for k, w in enumerate(wks):
        s = SIG[w]
        v = fn(s)
        v = v[v.index.isin(elig(s))].dropna()
        if len(v) < 10:
            continue
        order = list((v.sort_values(ascending=asc)).index)
        if mode == "H":
            top30 = set(order[:30])
            new = [h for h in held if h in top30]
            for t in order:
                if len(new) >= 10:
                    break
                if t not in new:
                    new.append(t)
        else:
            new = order[:10] if (k % 4 == 0 or not held) else held
        turn = 1 - len(set(held) & set(new)) / 10 if held else 1.0
        held = new
        rows.append(dict(week=w, port=WR.loc[w, held].mean() - 0.002 * turn, spy=SPYW[w], turnover=turn))
    return pd.DataFrame(rows).set_index("week")


CANDS = {f"{m}版 {n}": (fn, asc, m) for n, (fn, asc) in BASE.items() for m in ["H", "M"]}
EXEND = pd.Timestamp("2022-01-01")
pd.set_option("display.width", 260)
if MODE == "explore":
    wks = [w for w in WR.index if w < EXEND]
    rows = []
    for n, (fn, asc, m) in CANDS.items():
        d = run2(fn, asc, wks, m)
        e = evaluate(d)
        nc = d[(d.index < pd.Timestamp("2020-02-15")) | (d.index > pd.Timestamp("2020-04-30"))]
        e["alpha_nocovid"] = evaluate(nc)["alpha_year"]
        e["blocks"] = sum(len(x) >= 20 and evaluate(x)["alpha_year"] > 0 for x in
                          (d[(d.index >= pd.Timestamp(a)) & (d.index < pd.Timestamp(b))] for a, b in [("2016-01-01", "2018-01-01"), ("2018-01-01", "2020-01-01"), ("2020-01-01", "2022-01-01")]))
        rows.append(dict(name=n, **e))
    df = pd.DataFrame(rows).sort_values("t_alpha", ascending=False)
    ok = df[(df.ex_year > 0) & (df.alpha_year > 0) & (df.alpha_nocovid > 0) & (df.blocks >= 2)]
    sel = ok.head(3).name.tolist()
    json.dump({"selected": sel, "n_candidates": len(df)}, open(OUT / "selection.json", "w"), ensure_ascii=False)
    df.to_csv(OUT / "explore_summary.csv", index=False, encoding="utf-8-sig")
    print("候補:", len(df), " 基準を満たした:", len(ok))
    print(df.head(15)[["name", "turnover", "ex_year", "beta", "alpha_year", "t_alpha", "alpha_nocovid", "blocks"]].round(3).to_string(index=False))
    print("選んだ:", sel)
else:
    sel = json.load(open(OUT / "selection.json"))["selected"]
    wks = [w for w in WR.index if w >= EXEND]
    rows = [dict(name=n, **evaluate(run2(*CANDS[n][:2], wks, CANDS[n][2]))) for n in sel]
    df = pd.DataFrame(rows)
    o = df.p_alpha.sort_values().index
    run_, adj = 0.0, {}
    for k, i in enumerate(o):
        run_ = max(run_, min(1, (len(o) - k) * df.p_alpha[i])); adj[i] = run_
    df["p_holm"] = pd.Series(adj)
    df.to_csv(OUT / "confirm_summary.csv", index=False, encoding="utf-8-sig")
    print(df[["name", "turnover", "ex_year", "beta", "alpha_year", "t_alpha", "p_alpha", "p_holm"]].round(3).to_string(index=False))
