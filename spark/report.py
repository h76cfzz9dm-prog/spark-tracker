#!/usr/bin/env python3
"""
火種の成績レポート（QC七つ道具＋トレード用の2つの図）

results/scored.csv と data/sparks.csv から、results/report.md と results/img/*.png を作る。
AIは使わない。主な評価軸は「5日後のS&P500との差」。

| 図・表 | QCでの名前 | 何を見るか |
|---|---|---|
| 成績の表 | （基本統計） | 件数・勝率・平均・中央値・ばらつき・t値・95%信頼区間 |
| 層別の表 | 層別 | データ元・話題の増え方・曜日で差があるか |
| ヒストグラム | ヒストグラム | 分布の形。少数の大勝ち・大負けに引っぱられていないか |
| p管理図 | 管理図 | 勝率が日によって管理限界を外れていないか（効き方が変わった兆候） |
| I-MR管理図 | 管理図 | 日ごとの平均成績の変化と、日々の振れ幅 |
| パレート図 | パレート図 | 損失の大半がどの銘柄から来ているか |
| 散布図 | 散布図 | 話題の増え方が大きいほど、その後の成績も良いか |
| 累積損益とドローダウン | （トレード用） | 1件1万円で続けた場合の損益の推移と、最大の落ち込み |
"""
import datetime as dt
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sps

ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("REPORT_DIR", ROOT / "results"))
SPARKS_PATH = Path(os.environ.get("SPARKS_PATH", ROOT / "data" / "sparks.csv"))
PERIOD = os.environ.get("PERIOD", "D")  # D=日ごと、M=月ごと（長期の検証用）
UNIT = "月" if PERIOD == "M" else "日"
TITLE = os.environ.get("REPORT_TITLE", "火種の成績レポート")
IMG = RES / "img"
MAIN = "vsSPY_5日"
STAKE = 10_000  # 1件あたりの仮の金額（円）
MIN_N = 100     # 判断に必要な件数の目安

for f in ["Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Hiragino Sans"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False


def pct(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.2%}"


def stats(x):
    x = pd.Series(x).dropna()
    n = len(x)
    if n == 0:
        return dict(n=0)
    sd = x.std(ddof=1) if n > 1 else float("nan")
    t = x.mean() / sd * math.sqrt(n) if n > 1 and sd > 0 else float("nan")
    lo = hi = float("nan")
    if n >= 5:  # ブートストラップで平均の95%信頼区間
        rng = np.random.default_rng(0)
        means = rng.choice(x.values, (2000, n), replace=True).mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
    p = float(sps.ttest_1samp(x, 0).pvalue) if n > 1 and sd > 0 else float("nan")
    # この平均の差が本物なら、t値2（おおよそ5%水準）に届くのに必要な件数
    need = math.ceil((2 * sd / abs(x.mean())) ** 2) if n > 1 and x.mean() != 0 and sd > 0 else None
    return dict(n=n, win=(x > 0).mean(), mean=x.mean(), median=x.median(), sd=sd, t=t, lo=lo, hi=hi, p=p, need=need)


def holm(ps):
    """ホルム法：たくさん比べたときに、偶然の「当たり」を割り引いたp値"""
    idx = [i for i, p in enumerate(ps) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: ps[i])
    adj, run = [float("nan")] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * ps[i]))
        adj[i] = run
    return adj


def stats_row(label, s, adj=None):
    if s["n"] == 0:
        return f"| {label} | 0 | — | — | — | — | — | — | — | — |"
    ci = "—" if math.isnan(s["lo"]) else f"{s['lo']:+.2%}〜{s['hi']:+.2%}"
    sd = "—" if math.isnan(s["sd"]) else f"{s['sd']:.2%}"
    t = "—" if math.isnan(s["t"]) else f"{s['t']:+.2f}"
    p = "—" if math.isnan(s["p"]) else f"{s['p']:.3f}"
    a = "—" if adj is None or math.isnan(adj) else (f"{adj:.3f}" + (" ★" if adj < 0.05 else ""))
    return (f"| {label} | {s['n']} | {s['win']:.0%} | {pct(s['mean'])} | {pct(s['median'])} | {sd} | {t} | {ci}"
            f" | {p} | {a} |")


HEAD = ["| 区分 | 件数 | S&P500に勝った割合 | 平均 | 中央値 | ばらつき(標準偏差) | t値 | 平均の95%信頼区間"
        " | p値 | 多重比較を補正したp値 |",
        "|---|---|---|---|---|---|---|---|---|---|"]


def save(fig, name):
    IMG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(IMG / name, dpi=110)
    plt.close(fig)
    return f"![{name}](img/{name})"


def histogram(x):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(x * 100, bins=min(30, max(5, len(x) // 3)), color="#4C78A8", edgecolor="white")
    ax.axvline(0, color="black", lw=1)
    ax.axvline(x.mean() * 100, color="#E45756", ls="--", label=f"平均 {x.mean():+.2%}")
    ax.axvline(x.median() * 100, color="#54A24B", ls=":", label=f"中央値 {x.median():+.2%}")
    ax.set_xlabel("5日後のS&P500との差（%）")
    ax.set_ylabel("件数")
    ax.set_title("ヒストグラム")
    ax.legend()
    return save(fig, "hist.png")


def p_chart(df):
    g = df.groupby("day")[MAIN].agg(n="count", win=lambda s: (s > 0).sum())
    g = g[g.n > 0]
    p = g.win.sum() / g.n.sum()
    g["p"] = g.win / g.n
    g["ucl"] = (p + 3 * np.sqrt(p * (1 - p) / g.n)).clip(upper=1)
    g["lcl"] = (p - 3 * np.sqrt(p * (1 - p) / g.n)).clip(lower=0)
    out = g[(g.p > g.ucl) | (g.p < g.lcl)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(g.index, g.p, "o-", color="#4C78A8", label=f"その{UNIT}の勝率")
    ax.step(g.index, g.ucl, where="mid", color="#E45756", ls="--", label="管理限界")
    ax.step(g.index, g.lcl, where="mid", color="#E45756", ls="--")
    ax.axhline(p, color="black", lw=1, label=f"全体の勝率 {p:.0%}")
    ax.scatter(out.index, out.p, s=120, facecolors="none", edgecolors="red", zorder=5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"p管理図（見つけた{UNIT}ごとの、5日後にS&P500に勝った割合）")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    return save(fig, "p_chart.png"), len(out)


def imr_chart(df):
    s = df.groupby("day")[MAIN].mean() * 100
    mr = s.diff().abs()
    xbar, mrbar = s.mean(), mr.mean()
    ucl, lcl = xbar + 2.66 * mrbar, xbar - 2.66 * mrbar
    out = s[(s > ucl) | (s < lcl)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    a1.plot(s.index, s, "o-", color="#4C78A8")
    for y, c in [(xbar, "black"), (ucl, "#E45756"), (lcl, "#E45756")]:
        a1.axhline(y, color=c, ls="-" if c == "black" else "--", lw=1)
    a1.scatter(out.index, out, s=120, facecolors="none", edgecolors="red", zorder=5)
    a1.set_ylabel("平均の差（%）")
    a1.set_title(f"I-MR管理図（上：{UNIT}ごとの平均、下：前{UNIT}との差）")
    a2.plot(mr.index, mr, "o-", color="#72B7B2")
    a2.axhline(mrbar, color="black", lw=1)
    a2.axhline(3.267 * mrbar, color="#E45756", ls="--", lw=1)
    a2.set_ylabel("移動範囲（%）")
    fig.autofmt_xdate()
    return save(fig, "imr_chart.png"), len(out)


def pareto(df):
    loss = df.groupby("ticker")[MAIN].sum()
    loss = (-loss[loss < 0]).sort_values(ascending=False) * STAKE
    if loss.empty:
        return None, None
    top = loss.head(15)
    cum = top.cumsum() / loss.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(top.index, top.values, color="#E45756")
    ax.set_ylabel("損失（円、1件1万円換算）")
    ax2 = ax.twinx()
    ax2.plot(top.index, cum.values, "o-", color="black")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("累積比率（%）")
    ax.set_title("パレート図（S&P500に負けた分の大きい銘柄順）")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    k = int((cum.values < 80).sum()) + 1
    return save(fig, "pareto.png"), (min(k, len(top)), len(loss))


def scatter(df):
    d = df[(df.source == "apewisdom") & df.mentions.notna()].dropna(subset=[MAIN]).copy()
    if len(d) < 5:
        return None, None
    d["growth"] = d.mentions / d.mentions_24h_ago.clip(lower=1)
    r = np.corrcoef(np.log(d.growth), d[MAIN])[0, 1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(d.growth, d[MAIN] * 100, color="#4C78A8", alpha=0.7)
    ax.set_xscale("log")
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("話題の増え方（今の言及回数 ÷ 24時間前、対数目盛）")
    ax.set_ylabel("5日後のS&P500との差（%）")
    ax.set_title(f"散布図（相関係数 r = {r:+.2f}）")
    return save(fig, "scatter.png"), r


def equity(df):
    d = df.dropna(subset=[MAIN]).sort_values("detected_at_utc")
    pnl = (d[MAIN] * STAKE).cumsum().values
    peak = np.maximum.accumulate(np.r_[0, pnl])[1:]
    dd = pnl - peak
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
    a1.plot(range(1, len(pnl) + 1), pnl, color="#4C78A8")
    a1.axhline(0, color="black", lw=1)
    a1.set_ylabel("累積（円）")
    a1.set_title("累積損益（1件1万円、S&P500との差）とドローダウン（最高値からの落ち込み）")
    a2.fill_between(range(1, len(dd) + 1), dd, 0, color="#E45756", alpha=0.5)
    a2.set_ylabel("落ち込み（円）")
    a2.set_xlabel("火種の件数（古い順）")
    return save(fig, "equity.png"), pnl[-1], dd.min()


def bucket(g):
    if pd.isna(g):
        return "StockTwits急上昇入り"
    return "3〜5倍" if g < 5 else ("5〜10倍" if g < 10 else "10倍以上")


def main():
    RES.mkdir(exist_ok=True)
    sc_path, sp_path = RES / "scored.csv", SPARKS_PATH
    now = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=9)
    lines = [f"# {TITLE}（{now:%Y-%m-%d %H:%M} JST 更新）", ""]
    if not sc_path.exists() or not sp_path.exists():
        (RES / "report.md").write_text("\n".join(lines + ["まだデータがありません。"]) + "\n", encoding="utf-8")
        return
    sc = pd.read_csv(sc_path)
    sp = pd.read_csv(sp_path)
    df = sc.merge(sp[["detected_at_utc", "ticker", "mentions", "mentions_24h_ago"]],
                  on=["detected_at_utc", "ticker"], how="left")
    df["day"] = pd.to_datetime(df.detected_at_utc, utc=True).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None).dt.normalize()
    if PERIOD == "M":
        df["day"] = df["day"].dt.to_period("M").dt.to_timestamp()
    done = df.dropna(subset=[MAIN])
    n_all, n_done = len(df), len(done)

    s = stats(done[MAIN])
    verdict = (f"判断はまだしません（確定{n_done}件。目安は{MIN_N}件）。" if n_done < MIN_N else
               ("S&P500より良い可能性が高い（95%信頼区間が0より上、p値0.05未満）。" if s["lo"] > 0 and s["p"] < 0.05 else
                ("S&P500より悪い可能性が高い（95%信頼区間が0より下、p値0.05未満）。" if s["hi"] < 0 and s["p"] < 0.05 else
                 "S&P500との差は偶然の範囲と区別できない（信頼区間かp値のどちらかが基準を満たさない）。")))
    lines += ["## 結論", "", f"- 記録した火種 {n_all}件、5日後まで確定 {n_done}件", f"- {verdict}"]
    if s.get("need"):
        lines.append(f"- 今の平均の差（{pct(s['mean'])}）が本物だと言えるには、確定がおよそ{s['need']:,}件必要"
                     f"（今{n_done}件）。")
    lines.append("")

    lines += ["## 成績（基本統計）", "", *HEAD]
    lines.append(stats_row("5日後（主な指標）", s))
    lines.append(stats_row("1日後", stats(df["vsSPY_1日"])))
    lines += ["", "- 「S&P500との差」は、同じタイミングでS&P500を持った場合より何%良かったか（往復コスト0.2%込み）。",
              "- t値・p値は、平均が0から偶然ずれただけかを見る目安。p値0.05未満なら「偶然では起きにくい」。", ""]

    done = done.assign(growth=done.mentions / done.mentions_24h_ago.clip(lower=1))
    done = done.assign(bucket=[("StockTwits急上昇入り" if str(src).startswith("stocktwits") else None) if pd.isna(g)
                               else bucket(g) for g, src in zip(done.growth, done.source)],
                       wd=pd.to_datetime(done.detected_at_utc, utc=True).dt.tz_convert("Asia/Tokyo").dt.dayofweek)
    wdn = "月火水木金土日"
    strata = ([(f"データ元：{k}", g) for k, g in done.groupby("source")]
              + [(f"増え方：{k}", g) for k, g in done.dropna(subset=["bucket"]).groupby("bucket")]
              + [(f"見つけた曜日：{wdn[k]}", g) for k, g in done.groupby("wd")])
    yrs = pd.to_datetime(done.detected_at_utc, utc=True).dt.year
    if yrs.nunique() > 1:
        strata += [(f"年：{k}", g) for k, g in done.groupby(yrs)]
    st = [stats(g[MAIN]) for _, g in strata]
    adj = holm([x.get("p", float("nan")) if x["n"] else float("nan") for x in st])
    lines += ["## 層別（どこで差が出ているか）", "", *HEAD]
    lines += [stats_row(lab, x, a) for (lab, _), x, a in zip(strata, st, adj)]
    lines += ["", f"- 層別では{len(strata)}通りを比べている。たくさん比べると、偶然1つくらいは差があるように見える"
                  "（多重検定の問題）。そのため、ホルム法で補正したp値が0.05未満（★）のものだけを「差がありそう」とみなす。", ""]
    sig = [lab for (lab, _), a in zip(strata, adj) if not math.isnan(a) and a < 0.05]

    issues = []
    if n_done >= 2:
        lines += ["## 図", "", "### 累積損益とドローダウン", equity(done)[0], ""]
        lines += ["### ヒストグラム", histogram(done[MAIN]), ""]
        if (s["mean"] - s["median"]) * (1 if s["mean"] > 0 else -1) > 0.01:
            issues.append("平均と中央値の差が1%以上：少数の大勝ち・大負けに引っぱられている。中央値で判断する。")
    if done.day.nunique() >= 3:
        img, k = p_chart(done)
        lines += ["### p管理図", img, ""]
        if k:
            issues.append(f"p管理図で管理限界を外れた{UNIT}が{k}回：その時期の火種を個別に確認する。")
        img, k = imr_chart(done)
        lines += ["### I-MR管理図", img, ""]
        if k:
            issues.append(f"I-MR管理図で管理限界を外れた{UNIT}が{k}回：相場全体の急変か、ルールの効き方が変わった兆候。")
    img, pr = pareto(done)
    if img:
        lines += ["### パレート図", img, ""]
        issues.append(f"損失の約8割は上位{pr[0]}銘柄（負けた{pr[1]}銘柄中）から：その銘柄の共通点を探す。")
    img, r = scatter(done)
    if img:
        lines += ["### 散布図", img, ""]
        if abs(r) >= 0.3:
            issues.append(f"話題の増え方と成績に相関あり（r={r:+.2f}）：火種の条件（3倍以上）を見直す候補。")
    if sig:
        issues.append("補正後も差がありそうな区分：" + "、".join(sig) + "。条件の見直し候補（ただし変えるならv2として新しく記録）。")
    lines += ["## 見つかった課題", ""] + ([f"- {i}" for i in issues] or ["- 今のところ特になし（またはデータ不足）。"])
    lines += ["", "---", "実際の売買はしていません。投資の勧めではありません。"]
    (RES / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
