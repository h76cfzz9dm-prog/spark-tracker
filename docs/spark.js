"use strict";
const $ = (s) => document.querySelector(s),
  main = $("main"),
  dash = "―";
const esc = (v) =>
  String(v ?? dash)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
const num = Number.isFinite,
  fixed = (v) => (num(v) ? v.toFixed(2) : dash);
const pct = (v, signed = true) =>
  num(v) ? (signed && v > 0 ? "+" : "") + fixed(v * 100) + "%" : dash;
const color = (v) => (v > 0 ? "u" : v < 0 ? "d" : "");
const val = (v) => `<span class="v ${color(v)}">${pct(v)}</span>`;
const stamp = (v) =>
  v && num(Date.parse(v))
    ? new Date(v).toLocaleString("ja-JP", {
        timeZone: "Asia/Tokyo",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
      })
    : dash;
const sec = (title, sub = "") =>
  `<div class="sec"><h2>${title}</h2><span>${sub}</span></div>`;
const card = (html) =>
  `<div class="card">${html || '<p class="note">該当なし</p>'}</div>`;
let data,
  page = 0,
  genre = "",
  who = "",
  sort = "w",
  dir = -1,
  busy = false,
  error = "",
  seen = new Set();
try {
  seen = new Set(JSON.parse(localStorage.getItem("sparkSeen") || "[]"));
} catch {}
const moveKey = (m) => JSON.stringify([m.date, m.ticker]);
function home({ methods, spy, moves, price_time, updated_at }) {
  const scale = Math.max(
    0.000001,
    ...methods.map((m) => Math.abs(m.diff || 0)),
  );
  const fresh = moves.filter((x) => !seen.has(moveKey(x))).length;
  return `<section class="hero"><div class="lbl">S&P500（SPY） · ${esc(price_time)}</div>
 <div class="big">${fixed(spy?.price)}</div><span class="pill ${spy?.today > 0 ? "up" : spy?.today < 0 ? "dn" : ""}">今日 ${pct(spy?.today)}</span>
 <div class="best">最終更新 <time>${stamp(updated_at)} JST</time></div></section>
 <button class="alert" data-page="3"><span class="ic">⚡</span>大きな動き　新着 ${fresh} 件　›</button>
 ${sec("S&P500との差", "記録日から ／ タップで詳細")}
 ${card(
   methods
     .map(
       (
         m,
         i,
       ) => `<button class="m" data-method="${i}"><span class="n">${esc(m.name)}<small>${m.holding ? esc(m.holding) : esc(m.picks?.length) + " 銘柄"}</small></span>
 <span class="bar"><i class="${color(m.diff)}" style="width:${(50 * Math.abs(m.diff || 0)) / scale}%"></i></span>${val(m.diff)}</button>`,
     )
     .join(""),
 )}
 ${methods.some((m) => !num(m.diff)) ? '<p class="note">― は成績データ待ちです。</p>' : ""}`;
}
function rules({ methods }) {
  const cols = { t: "銘柄", w: "重み", ret: "記録から", today: "今日" };
  return (
    '<h1>ルール</h1><p class="note">ルールを開き、列名を押すと並び替えられます。</p>' +
    methods
      .map((m, i) => {
        const rows = [...(m.picks || [])].sort((a, b) =>
          a[sort] == null
            ? Number(b[sort] != null)
            : b[sort] == null
              ? -1
              : dir *
                (sort === "t" ? a.t.localeCompare(b.t) : a[sort] - b[sort]),
        );
        return `<details id="rule${i}" class="card"><summary>${esc(m.name)}${val(m.ret)}</summary>
 <div class="note">記録 ${stamp(m.recorded)} JST　S&P500 ${val(m.spy)}<br>指数との差 ${val(m.diff)}　${m.holding ? "保有 " + esc(m.holding) : rows.length + " 銘柄"}</div>
 ${
   rows.length
     ? `<table><thead><tr>${Object.entries(cols)
         .map(
           ([k, label]) =>
             `<th><button data-sort="${k}">${label}${k === sort ? (dir === 1 ? "↑" : "↓") : ""}</button></th>`,
         )
         .join("")}</tr></thead>
 <tbody>${rows.map((p) => `<tr><td>${esc(p.t)}</td><td>${pct(p.w, false)}</td><td>${val(p.ret)}</td><td>${val(p.today)}</td></tr>`).join("")}</tbody></table>`
     : ""
 }</details>`;
      })
      .join("")
  );
}
const people = ["あなた", "ルール", "AI"],
  tones = ["you", "rule", "ai"];
const owner = (r) => people.find((p) => r.picker?.startsWith(p)) || r.picker;
function chart(path = []) {
  const values = (path || []).filter(num);
  if (!values.length) return "<p>値動き　―</p>";
  const lo = Math.min(0, ...values),
    hi = Math.max(0, ...values);
  const y = (v) => 10 + (80 * (hi - v)) / (hi - lo || 1);
  const points = path
    .map((v, i) =>
      num(v)
        ? (num(path[i - 1]) ? "L" : "M") +
          (6 + (288 * i) / Math.max(1, path.length - 1)) +
          " " +
          y(v) +
          "h0.1"
        : "",
    )
    .join(" ");
  return `<svg viewBox="0 0 300 100" width="100%" role="img" aria-label="記録日からのリターン"><path d="M0 ${y(0)}H300" stroke="#546075" stroke-dasharray="3 4"/><path d="${points}" fill="none" stroke="#5ad8ff" stroke-linecap="round" stroke-width="2.5"/></svg>`;
}
function races({ races: all, genre_base: base }) {
  const genres = [
    ...new Set([...Object.keys(base || {}), ...all.map((r) => r.genre)]),
  ];
  const list = all.filter((r) => !genre || r.genre === genre);
  const score = (p) => {
    const done = list.filter(
      (r) => owner(r) === p && ["勝ち", "負け"].includes(r.status),
    );
    const wins = done.filter((r) => r.status === "勝ち").length;
    return `<div class="wr">${pct(wins / done.length, false)}</div><div class="base">${wins}勝 ${done.length - wins}敗</div>`;
  };
  return `<h1>+30%狙い</h1><div class="line">ジャンル<select aria-label="ジャンル"><option value="">すべて</option>${genres.map((g) => `<option ${genre === g ? "selected" : ""}>${esc(g)}</option>`).join("")}</select></div>
 <div class="score">${people.map((p, i) => `<button class="sc" data-who="${p}" aria-pressed="${p === who}"><span class="who ${tones[i]}">${p}</span>${score(p)}</button>`).join("")}</div>
 ${card(
   sec("ジャンル全体の勝率", "過去検証") +
     genres
       .filter((g) => !genre || genre === g)
       .map(
         (g) =>
           `<div class="meta">${esc(g)}<b>${pct(base?.[g], false)}</b></div>`,
       )
       .join(""),
 )}
 ${sec(who || "全員の予想", "上のカードで絞り込み・再タップで解除")}
 ${
   all
     .map((r, i) => {
       if (!list.includes(r) || (who && owner(r) !== who)) return "";
       return `<details id="race${i}" class="race"><summary><div class="h"><span class="tk">${esc(r.t)}<small>${esc(r.genre)}</small></span>${val(r.ret)}</div>
 <div class="meta"><span class="who ${tones[people.indexOf(owner(r))]}">${esc(r.picker)}</span>${esc(r.status)}</div>
 <div class="track"><div class="ln"></div><div class="z"></div>${num(r.ret) ? `<div class="me ${color(r.ret)}" style="left:${Math.min(100, Math.max(0, 40 + 200 * r.ret))}%"></div>` : ""}</div>
 <div class="ends"><span class="l">−20%</span><span style="margin-right:20%">0%</span><span class="r">+30%</span></div>
 <div class="meta">期限 ${esc(r.deadline)}<b>推移・理由 ⌄</b></div></summary>
 ${chart(r.path)}<div class="meta">最高 ${val(r.hi)} 最低 ${val(r.lo)}</div><p>${esc(r.thesis)}</p></details>`;
     })
     .join("") || card("")
 }`;
}
function social({ moves, sns, sparks }) {
  return (
    "<h1>SNS・動き</h1>" +
    sec("大きな動き", moves.length + " 件") +
    card(
      moves.length
        ? `<table><tr><th>銘柄</th><th>1日</th><th>5日</th><th>SPY 1日</th></tr>${[
            ...moves,
          ]
            .sort((a, b) => String(b.date).localeCompare(a.date))
            .map(
              (m) =>
                `<tr><td>${esc(m.ticker)}<br><small>${esc(m.date)}</small></td><td>${val(m.d1)}</td><td>${val(m.d5)}</td><td>${val(m.spy1)}</td></tr>`,
            )
            .join("")}</table>`
        : "",
    ) +
    sec("SNSの勢い", "普段の投稿数との比較") +
    card(
      [...sns]
        .sort((a, b) => (b.ratio ?? -1) - (a.ratio ?? -1))
        .map((s) => {
          const share =
            num(s.bull) && num(s.bear)
              ? (100 * s.bull) / (s.bull + s.bear)
              : NaN;
          return `<div class="heat"><div class="hn">${esc(s.t)}</div><div><span class="x ${s.ratio >= 3 ? "hot" : "warm"}">${num(s.ratio) ? fixed(s.ratio) + "×" : dash}</span>
 <div class="bb">${num(share) ? `<i class="b1" style="width:${share}%"></i><i class="b2" style="flex:1"></i>` : ""}</div>
 <div class="meta"><span class="u">強気 ${esc(s.bull)}</span><span class="d">弱気 ${esc(s.bear)}</span></div></div><span class="ph">${fixed(s.per_hour)}/h</span></div>`;
        })
        .join(""),
    ) +
    sec("最近の火種", "JST") +
    `<div class="tl">${sparks.map((s) => `<div class="ev"><div class="d">${stamp(s.detected_at_utc)}</div><div class="w"><b class="hn">${esc(s.ticker)}</b>${esc(s.mentions)} 件</div><p>${esc(s.source)}</p></div>`).join("") || dash}</div>`
  );
}
function draw(keep = true) {
  const opened = keep
    ? [...main.querySelectorAll("details[open]")].map((d) => d.id)
    : [];
  if (data) main.innerHTML = [home, rules, races, social][page](data);
  for (const id of opened)
    document.getElementById(id)?.setAttribute("open", "");
  document.querySelectorAll("nav button").forEach((b, i) => {
    b.classList.toggle("on", i === page);
    b.setAttribute("aria-current", i === page ? "page" : "false");
  });
  if (page === 3 && data) {
    seen = new Set(data.moves.map(moveKey));
    try {
      localStorage.setItem("sparkSeen", JSON.stringify([...seen]));
    } catch {}
  }
}
function status() {
  const age = Date.now() - Date.parse(data?.updated_at),
    stale = age >= 21600000;
  $("#notice").textContent = [
    error,
    stale ? "更新が止まっている" : data && !num(age) ? "更新時刻 ―" : "",
  ]
    .filter(Boolean)
    .join(" ／ ");
  $("#refresh").innerHTML = busy
    ? "更新中…"
    : error
      ? "再試行 ↻"
      : stale || !num(age)
        ? "更新 ↻"
        : '<span class="dot"></span>LIVE · ' +
          Math.max(0, Math.floor(age / 60000)) +
          "分前 ↻";
}
async function refresh() {
  if (busy) return;
  busy = true;
  status();
  const controller = new AbortController(),
    timer = setTimeout(() => controller.abort(), 15000);
  try {
    const res = await fetch("data/app.json?t=" + Date.now(), {
      signal: controller.signal,
      cache: "no-store",
    });
    if (!res.ok) throw Error();
    const next = await res.json();
    for (const key of ["methods", "moves", "races", "sns", "sparks"])
      next[key] ??= [];
    const changed = data && data.updated_at !== next.updated_at;
    data = next;
    error = "";
    draw();
    if (changed)
      main
        .querySelectorAll(".big,.v,.x,.wr")
        .forEach((el) => el.classList.add("flash"));
  } catch {
    error = "取得に失敗しました";
    if (!data) main.textContent = "上の「再試行」を押してください。";
  } finally {
    clearTimeout(timer);
    busy = false;
    status();
  }
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const a = b.dataset;
  if (b.id === "refresh") return refresh();
  if (a.page != null || a.method != null) {
    page = Number(a.page ?? 1);
    draw(false);
    window.scrollTo(0, 0);
    if (a.method != null) {
      const item = $("#rule" + a.method);
      item.open = true;
      item.scrollIntoView();
    }
  } else if (a.sort) {
    dir = sort === a.sort ? -dir : a.sort === "t" ? 1 : -1;
    sort = a.sort;
    draw();
  } else if (a.who) {
    who = who === a.who ? "" : a.who;
    draw();
  }
});
main.onchange = (e) => {
  genre = e.target.value;
  draw();
};
let start = null,
  pull = false;
addEventListener(
  "touchstart",
  (e) => {
    start = scrollY <= 0 ? e.touches[0].clientY : null;
  },
  { passive: true },
);
addEventListener(
  "touchmove",
  (e) => {
    if (start == null || scrollY > 0) return;
    pull = e.touches[0].clientY - start > 75;
    if (pull) $("#notice").textContent = "離して更新";
    else status();
  },
  { passive: true },
);
addEventListener("touchend", () => {
  if (pull) refresh();
  start = null;
  pull = false;
});
addEventListener("touchcancel", () => {
  start = null;
  pull = false;
  status();
});
document.onvisibilitychange = () => {
  if (!document.hidden) refresh();
};
setInterval(() => {
  if (!document.hidden) refresh();
}, 300000);
setInterval(status, 15000);
refresh();
