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
  !num(v)
    ? dash
    : Math.abs(v * 100) < 0.05
      ? "±0%"
      : (v < 0 ? "−" : signed ? "+" : "") + Math.abs(v * 100).toFixed(1) + "%";
const color = (v) => (v > 0 ? "u" : v < 0 ? "d" : "");
const val = (v) => `<span class="v ${color(v)}">${count(v)}</span>`;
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
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const fmt = (v, kind) =>
  kind === "price"
    ? fixed(v)
    : kind === "int"
      ? String(Math.round(v))
      : kind === "ratio"
        ? fixed(v) + "×"
        : pct(v, kind !== "weight");
function count(v, kind = "pct", key = "") {
  if (!num(v)) return dash;
  return `<span class="count" data-kind="${kind}" data-n="${v}" data-key="${esc(key).replaceAll('"', "&quot;")}">${fmt(v, kind)}</span>`;
}
function animateNumbers(old, play) {
  const seq = new Map(),
    queue = [];
  for (const el of main.querySelectorAll(".count")) {
    const { kind, n, key } = el.dataset;
    const group = el.closest("[id],tr,.heat,.ev,.m") || main;
    const id =
      key ||
      [
        page,
        group.id,
        group.querySelector("td,.hn")?.textContent,
        group.closest("details")?.id,
        kind,
      ].join("/");
    const i = seq.get(id) || 0;
    seq.set(id, i + 1);
    el.dataset.id = id + ":" + i;
    const changed = old && old.get(el.dataset.id) !== fmt(+n, kind);
    if (
      !play ||
      reduced.matches ||
      !el.getClientRects().length ||
      el.getBoundingClientRect().top > innerHeight + 80
    )
      continue;
    queue.push({ el, kind, n, changed });
  }
  for (const { el, kind, n, changed } of queue) {
    if (changed) {
      el.dataset.white = el.textContent;
      el.classList.add("blink");
    }
    if (+n === 0) continue;
    const strip = document.createElement("span");
    strip.className = "strip";
    strip.ariaHidden = "true";
    strip.textContent = Array.from({ length: 19 }, (_, i) =>
      fmt((n * i) / 18, kind),
    ).join("\n");
    const face = document.createElement("span");
    face.textContent = el.textContent;
    face.className = "face";
    el.replaceChildren(face, strip);
    strip.onanimationend = () => {
      el.textContent = fmt(+n, kind);
    };
  }
}
let paused = false;
function tape() {
  const quotes = new Map();
  for (const m of data.methods)
    for (const p of m.picks) if (p.t && num(p.today)) quotes.set(p.t, p.today);
  const items = [...quotes];
  const html = items
    .map(
      ([t, v]) => `<span>${esc(t)} <b class="${color(v)}">${pct(v)}</b></span>`,
    )
    .join("");
  const bar = $("#tape");
  bar.hidden = !html;
  if (bar.dataset.last === html) return;
  bar.dataset.last = html;
  bar.innerHTML = `<span class="belt" style="--time:${Math.max(10, items.length * 2.6)}s"><span>${html}</span><span aria-hidden="true">${html}</span></span>`;
}
function daily(m, spy) {
  if (!num(m.diff) || !num(spy?.today)) return null;
  if (m.holding === "SPY") return 0;
  if (!m.picks.length || m.picks.some((p) => !num(p.w) || !num(p.today)))
    return null;
  const w = m.picks.reduce((s, p) => s + p.w, 0);
  return w
    ? m.picks.reduce((s, p) => s + p.w * p.today, 0) / w - spy.today
    : null;
}
function home({ methods, spy, moves, price_time, updated_at }) {
  const rows = methods.map((m, i) => ({ ...m, i })),
    ready = rows.filter((m) => num(m.diff)).sort((a, b) => b.diff - a.diff),
    waiting = rows.filter((m) => !num(m.diff));
  const today = rows.map((m) => daily(m, spy)).filter(num);
  const wins = today.filter((v) => v > 1e-10).length;
  const scale = Math.max(0.000001, ...ready.map((m) => Math.abs(m.diff)));
  const fresh = moves.filter((x) => !seen.has(moveKey(x))).length;
  const label = (m) => esc(m.short || m.name);
  const ticks = Array.from(
    { length: 40 },
    (_, i) =>
      `<i style="transform:rotate(${-125 + (i * 250) / 39}deg)" class="${i < (40 * wins) / today.length ? "lit" : ""}"></i>`,
  ).join("");
  return `<section class="hero">
 <div class="headline"><div><div class="eyebrow">今日の勝ち負け</div>
 ${today.length ? `<div class="win">${count(wins, "int", "wins")}<small> / ${today.length} 勝ち</small></div>` : '<div class="waiting">計測待ち</div>'}
 <div class="note">${today.length ? "S&P500を上回った方法" : ready.length ? "当日のデータを待っています" : "今夜の米国市場から計測開始"}</div></div>
 <div class="dial" aria-hidden="true">${ticks}<b>${today.length ? count(wins / today.length, "weight", "winrate") : "⚡"}</b><small>WIN RATE</small></div></div>
 <div class="benchmark"><span>S&P500 <small>SPY</small></span><strong>${count(spy?.price, "price")}</strong>${val(spy?.today)}</div></section>
 <div class="asof">株価 ${esc(price_time)}<span>更新 ${stamp(updated_at)} JST</span></div>
 ${ready.length ? sec("S&P500との差", "記録日から") + card(ready.map((m, j) => `<button class="m" data-method="${m.i}"><span class="n">${label(m)}</span><span class="rail"><i class="${color(m.diff)}" style="width:${(Math.abs(m.diff) * 100) / scale}%;animation-delay:${j * 55}ms"></i></span><span class="v ${color(m.diff)}">${count(m.diff, "pct", "diff" + m.i)}</span></button>`).join("")) : ""}
 ${waiting.length ? sec("計測待ち", waiting.length + " 方法") + `<div class="pending">${waiting.map((m) => `<button data-method="${m.i}">${label(m)}</button>`).join("")}</div>` : ""}
 <button class="alert ${fresh ? "new" : ""}" data-page="3"><span class="ic">↗</span>大きな動き <strong>新着 ${count(fresh, "int", "fresh")} 件　›</strong></button>`;
}
function chart(path = [], title = "記録日からの推移") {
  const vs = (path || []).filter(num);
  if (!vs.length) return '<p class="note">' + title + "　計測待ち</p>";
  const lo = Math.min(0, ...vs),
    hi = Math.max(0, ...vs);
  const y = (v) => (hi === lo ? 50 : 10 + (80 * (hi - v)) / (hi - lo));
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
  return `<div class="meta">${title}<b>${pct(lo)} 〜 ${pct(hi)}</b></div><div class="plot"><svg viewBox="0 0 300 100" width="100%" role="img" aria-label="${title}"><path d="M0 ${y(0)}H300" stroke="#718299" stroke-dasharray="3 4"/><path d="${points}" fill="none" stroke="#5ad8ff" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5"/></svg></div>`;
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
 <div class="note">記録 ${stamp(m.recorded)} JST　S&P500 ${val(m.spy)}<br>指数との差 ${val(m.diff)}　${m.holding ? "保有 " + esc(m.holding) : rows.length + " 銘柄"}</div>${chart(
   m.path?.map((p) => p?.diff),
   "S&P500との差",
 )}
 ${
   rows.length
     ? `<table><thead><tr>${Object.entries(cols)
         .map(
           ([k, label]) =>
             `<th><button data-sort="${k}">${label}${k === sort ? (dir === 1 ? "↑" : "↓") : ""}</button></th>`,
         )
         .join("")}</tr></thead>
 <tbody>${rows.map((p) => `<tr><td>${esc(p.t)}</td><td>${count(p.w, "weight")}</td><td>${val(p.ret)}</td><td>${val(p.today)}</td></tr>`).join("")}</tbody></table>`
     : ""
 }</details>`;
      })
      .join("")
  );
}
const people = ["あなた", "ルール", "AI"],
  tones = ["you", "rule", "ai"];
const owner = (r) => people.find((p) => r.picker?.startsWith(p)) || r.picker;
function races({ races: all, genre_base: base }) {
  const genres = [
    ...new Set([
      ...Object.keys(base || {}),
      ...all.map((r) => r.genre).filter(Boolean),
    ]),
  ];
  const list = all.filter((r) => !genre || r.genre === genre);
  const score = (p) => {
    const done = list.filter(
      (r) => owner(r) === p && ["勝ち", "負け"].includes(r.status),
    );
    const wins = done.filter((r) => r.status === "勝ち").length;
    return `<div class="wr">${count(wins / done.length, "weight", "score" + p)}</div><div class="base">${wins}勝 ${done.length - wins}敗</div>`;
  };
  return `<h1>+30%狙い</h1><div class="line">ジャンル<select aria-label="ジャンル"><option value="">すべて</option>${genres.map((g) => `<option ${genre === g ? "selected" : ""}>${esc(g)}</option>`).join("")}</select></div>
 <div class="score">${people.map((p, i) => `<button class="sc" data-who="${p}" aria-pressed="${p === who}"><span class="who ${tones[i]}">${p}</span>${score(p)}</button>`).join("")}</div>
 ${card(
   sec("ジャンル全体の勝率", "過去検証") +
     genres
       .filter((g) => !genre || genre === g)
       .map(
         (g) =>
           `<div class="meta">${esc(g)}<b>${count(base?.[g], "weight", "base" + g)}</b></div>`,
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
 <div class="track"><div class="ln"></div><div class="z"></div>${num(r.ret) ? `<div class="slider" style="--travel:${Math.min(60, Math.max(-40, 200 * r.ret))}%;--power:${Math.min(1, Math.abs(r.ret) / (r.ret < 0 ? 0.2 : 0.3))}"><div class="me ${color(r.ret)}"></div></div>` : ""}</div>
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
          return `<div class="heat"><div class="hn">${esc(s.t)}</div><div><span class="x ${s.ratio >= 3 ? "hot" : "warm"}">${num(s.ratio) ? count(s.ratio, "ratio") : dash}</span>
 <div class="bb">${num(share) ? `<i class="b1" style="width:${share}%"></i><i class="b2" style="flex:1"></i>` : ""}</div>
 <div class="meta"><span class="u">強気 ${count(s.bull, "int")}</span><span class="d">弱気 ${count(s.bear, "int")}</span></div></div><span class="ph">${count(s.per_hour, "price")}/h</span></div>`;
        })
        .join(""),
    ) +
    sec("最近の火種", "JST") +
    `<div class="tl">${sparks.map((s) => `<div class="ev"><div class="d">${stamp(s.detected_at_utc)}</div><div class="w"><b class="hn">${esc(s.ticker)}</b>${esc(s.mentions)} 件</div><p>${esc(s.source)}</p></div>`).join("") || dash}</div>`
  );
}
function draw(keep = true, play = false, old = null) {
  const opened = keep
    ? [...main.querySelectorAll("details[open]")].map((d) => d.id)
    : [];
  if (data) main.innerHTML = [home, rules, races, social][page](data);
  for (const id of opened)
    document.getElementById(id)?.setAttribute("open", "");
  animateNumbers(old, play);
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
      next[key] = (next[key] || []).filter(Boolean);
    for (const m of next.methods) m.picks = (m.picks || []).filter(Boolean);
    main.classList.toggle("initial", !data);
    const old = data
      ? new Map(
          [...main.querySelectorAll(".count")].map((el) => [
            el.dataset.id,
            fmt(+el.dataset.n, el.dataset.kind),
          ]),
        )
      : null;
    data = next;
    error = "";
    tape();
    draw(true, true, old);
  } catch {
    error = "取得に失敗しました";
    if (!data) main.textContent = "上の「再試行」を押してください。";
  } finally {
    clearTimeout(timer);
    busy = false;
    $("#pull").className = "";
    status();
  }
}
function go(next, method) {
  if (next < 0 || next > 3 || !data) return;
  main.style.setProperty("--slide", next > page ? "35px" : "-35px");
  main.classList.remove("initial");
  page = next;
  draw(false, true);
  main.classList.remove("enter");
  void main.offsetWidth;
  main.classList.add("enter");
  window.scrollTo(0, 0);
  if (method != null) {
    const item = $("#rule" + method);
    item.open = true;
    item.scrollIntoView();
  }
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const a = b.dataset;
  if (b.id === "tape") {
    paused = !paused;
    b.setAttribute("aria-pressed", paused);
    return;
  }
  if (b.id === "refresh") return refresh();
  if (a.page != null || a.method != null) go(Number(a.page ?? 1), a.method);
  else if (a.sort) {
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
main.addEventListener(
  "toggle",
  (e) => {
    if (e.target.open) animateDetail(e.target);
  },
  true,
);
function animateDetail(el) {
  const plot = el.querySelector(".plot");
  if (plot) {
    plot.classList.remove("trace");
    void plot.offsetWidth;
    plot.classList.add("trace");
  }
}
let start = null;
const pull = $("#pull");
addEventListener(
  "touchstart",
  (e) => {
    const t = e.touches[0];
    start =
      e.touches.length === 1 && !e.target.closest("select,nav,#tape")
        ? { x: t.clientX, y: t.clientY, top: scrollY <= 0 }
        : null;
  },
  { passive: true },
);
addEventListener(
  "touchmove",
  (e) => {
    if (!start || busy || !start.top || scrollY > 0) return;
    const t = e.touches[0],
      dy = t.clientY - start.y;
    pull.className =
      dy > 24 && dy > Math.abs(t.clientX - start.x) ? "show" : "";
  },
  { passive: true },
);
addEventListener("touchend", (e) => {
  if (!start) return;
  const t = e.changedTouches[0],
    dx = t.clientX - start.x,
    dy = t.clientY - start.y;
  if (!busy && pull.className === "show" && dy > 75) {
    pull.className = "show spin";
    refresh();
  } else if (!busy) pull.className = "";
  if (Math.abs(dx) > 65 && Math.abs(dx) > Math.abs(dy) * 1.6)
    go(page - Math.sign(dx));
  start = null;
});
addEventListener("touchcancel", () => {
  start = null;
  if (!busy) pull.className = "";
});
reduced.onchange = () => {
  if (data) draw();
};
document.onvisibilitychange = () => {
  if (!document.hidden) refresh();
};
setInterval(() => {
  if (!document.hidden) refresh();
}, 300000);
setInterval(status, 15000);
refresh();
