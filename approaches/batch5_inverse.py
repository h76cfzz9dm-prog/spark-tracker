#!/usr/bin/env python3
"""「裏」を試す：2021年までにはっきり負けた（t値≦−1.5）株の方法の、選ぶ順番を逆にしたもの（結果を見る前に決めた手順）
裏が作れない「決算発表を控えた株」は外した。仕組み・選び方は今までと同じ（上位3つを2022年以降で確認）
python batch5_inverse.py <価格フォルダ> explore|confirm
"""
import sys
from pathlib import Path
import pandas as pd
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
g = B3["g"]
B4 = load("batch4_psych.py")
for k in ["quiet_good", "ath"]:
    g["F"][k] = B4["g"]["F"][k]
fa, rr = g["feat_at"], g["rank_rule"]
OUT = HERE / "results" / "batch5"
OUT.mkdir(parents=True, exist_ok=True)
within = lambda filt, key, asc: (lambda s: filt(s).pipe(lambda idx: fa(key, s)[idx]), asc)
CANDS = {
    "裏01 夜間に上がらない株（夜間に上がる株の裏）": rr("overnight_1m", True),
    "裏02 注目されていない株の中で勢いが弱い株": (lambda s: (lambda v, m: m[v[v < v.median()].index])(fa("volu_ratio", s).dropna(), fa("mom_12m", s)), True),
    "裏03 52週高値から遠い株": rr("near_52wh", True),
    "裏04 12か月で最も弱い株": rr("mom_12m", True),
    "裏05 勢いのある株の中で直近1週間に最も上げた株": (lambda s: (lambda m, r: r[m.nlargest(50).index])(fa("mom_12m", s).dropna(), fa("ret_5d", s)), False),
    "裏06 出来高が減っている株": rr("volu_ratio", True),
    "裏07 勢いのある株の中で、上がった日が少ない株": (lambda s: (lambda m, p: p[m.nlargest(50).index])(fa("mom_12m", s).dropna(), fa("pos_days", s)), True),
    "裏08 業種内で弱い株": rr("ind_mom", True),
    "裏09 1週間で最も下げた株": rr("ret_1w", True),
    "裏10 ブレで割った12か月の勢いが弱い株": rr("mom_vadj", True),
    "裏11 好決算の中で注目されている株": rr("quiet_good", True),
    "裏12 最高値を更新した株の中で勢いが弱い株": rr("ath", True),
}
g["CANDS"], g["OUT"], g["MODE"] = CANDS, OUT, MODE
src = (HERE / "discovery.py").read_text(encoding="utf-8").split("names = list(CANDS)")[1]
src = src.replace(' + ["新3 機械学習"]', '', 1)
src = src.replace("ok = df[(df.alpha_year > 0)", "ok = df[(df.ex_year > 0) & (df.alpha_year > 0)").replace("ok.head(2)", "ok.head(3)")
exec("names = list(CANDS)" + src, g)
