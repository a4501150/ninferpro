// Adapted from Basalt's status page (https://github.com/jesdga95/basalt, serve/web/app.js),
// Copyright (c) 2026 Jesús Gulfo, MIT License; see tools/monitor/LICENSE.basalt.
"use strict";
const $ = s => document.querySelector(s);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const num = v => typeof v === "number" && Number.isFinite(v);
const fmt = (v, d = 0) => num(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "-";
const p2 = n => String(n).padStart(2, "0");
const clock = ms => { const d = new Date(ms); return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`; };
const gib = n => num(n) ? (n / 1024 ** 3).toFixed(1) : "-";
const pct = (f, d = 0) => num(f) ? `${(f * 100).toFixed(d)}%` : "-";
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
const drawn = new WeakMap();
const html = (el, h) => { if (drawn.get(el) !== h) { el.innerHTML = h; drawn.set(el, h); } };   // skip unchanged redraws
const text = (el, v) => { if (el.textContent !== v) el.textContent = v; };
const HIST = 60;
const kt = n => !num(n) ? "-" : n >= 10000000 ? `${(n / 1000000).toFixed(1)}M`
  : n >= 1000000 ? `${(n / 1000000).toFixed(2).replace(/\.00$/, "")}M`
  : n >= 100000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(Math.round(n));
const fmtX = v => num(v) ? `${v.toFixed(1).replace(/\.0$/, "")}×` : "-";
const fmtMib = m => !num(m) ? "-" : m === 0 ? "off"
  : m >= 1024 ? `${(m / 1024).toFixed(1).replace(/\.0$/, "")} GiB` : `${fmt(m)} MiB`;
const laneWord = n => `${fmt(n)} lane${n === 1 ? "" : "s"}`;
function kvMeta(mode, capTokens, ctx, lanes) {
  const hasGeom = num(ctx) && ctx > 0 && num(lanes) && lanes > 0;
  const logical = hasGeom ? ctx * lanes : null;
  const ctxLines = num(capTokens) && num(ctx) && ctx > 0 ? capTokens / ctx : null;
  const over = num(capTokens) && capTokens > 0 && logical != null ? logical / capTokens : null;
  if (mode === "shared") {
    return {
      label: "Shared",
      side: hasGeom && ctxLines != null ? `Shared · ${fmtX(ctxLines)} ctx / ${laneWord(lanes)} (${fmtX(over)} over)` : "Shared · fixed upfront",
      detail: hasGeom && ctxLines != null ? `${fmtX(ctxLines)} ctx / ${laneWord(lanes)} · ${fmtX(over)} over` : "fixed upfront · oversubscribed",
      profileDetail: hasGeom && over != null ? `upfront · ${fmtX(over)} over` : "upfront · oversubscribed"
    };
  }
  if (mode === "full_fit") {
    return {
      label: "Full-fit",
      side: hasGeom && ctxLines != null ? `Full-fit · ${fmtX(ctxLines)} ctx (${laneWord(lanes)})` : "Full-fit · all lanes fit",
      detail: hasGeom && ctxLines != null ? `${fmtX(ctxLines)} ctx · all ${laneWord(lanes)} fit` : "all lanes fit in pool",
      profileDetail: hasGeom ? `upfront · all ${laneWord(lanes)} fit` : "all lanes fit in pool"
    };
  }
  if (mode === "fixed") {
    return { label: "Fixed", side: "Fixed upfront", detail: "fixed upfront pool", profileDetail: "fixed upfront pool" };
  }
  return { label: "-", side: "", detail: "", profileDetail: "" };
}
const tick = n => n >= 1000 ? `${+(n / 1000).toFixed(1)}k` : String(Math.round(n));
const shortGpu = s => String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
const shortCpu = s => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$/i, "")
  .replace(/\s+CPU\s+@.*$/i, "").replace(/\s+Processor$/i, "").replace(/\s+/g, " ").trim();
const dur = s => !num(s) ? "-" : s >= 86400 ? `${Math.floor(s / 86400)}d ${Math.floor(s % 86400 / 3600)}h`
  : s >= 3600 ? `${Math.floor(s / 3600)}h ${Math.floor(s % 3600 / 60)}m` : `${Math.floor(s / 60)}m ${p2(Math.floor(s % 60))}s`;

let M = null;          // the last /api/state reading

async function get(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
// a change to the server; the error carries the monitor's or the engine's message
async function post(path, body) {
  const r = await fetch(path, { method: "POST", cache: "no-store", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  let j = {};
  try { j = await r.json(); } catch (e) { /* no body */ }
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}

/* ---- series and charts ---- */
const tail = a => { const v = (a || []).slice(-HIST).map(x => num(x) ? x : null); while (v.length < HIST) v.unshift(null); return v; };
const stats = a => {
  const v = a.filter(num);
  return v.length ? { min: Math.min(...v), max: Math.max(...v), avg: v.reduce((t, x) => t + x, 0) / v.length, last: v[v.length - 1] } : null;
};
const STEPS = [10, 20, 50, 100, 120, 150, 160, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 3000, 4000, 5000,
  8000, 10000, 16000, 20000, 32000, 50000];
const nice = v => STEPS.find(s => s >= v * 1.15) || Math.ceil(v * 1.15 / 10000) * 10000;
function lines(a, y, W = 100) {
  const out = []; let cur = [];
  a.forEach((v, i) => {
    if (v == null) { if (cur.length) out.push(cur); cur = []; return; }
    cur.push(`${(i / (a.length - 1) * W).toFixed(2)},${y(v).toFixed(2)}`);
  });
  if (cur.length) out.push(cur);
  return out.map(c => c.length === 1 ? [c[0], c[0].replace(/^[\d.]+/, x => String(+x + .01))] : c);
}
const poly = (pts, attrs) => `<polyline points="${pts.join(" ")}" fill="none" vector-effect="non-scaling-stroke" stroke-linejoin="round" ${attrs}/>`;
const area = (pts, fill) => `<polygon points="${pts[0].split(",")[0]},100 ${pts.join(" ")} ${pts[pts.length - 1].split(",")[0]},100" fill="${fill}"/>`;
const baseLine = `<line x1="0" y1="100" x2="100" y2="100" stroke="var(--line)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
let gid = 0;
function sbChart(a, lo, hi, accent, limit) {
  const id = `sbg${++gid}`, tint = accent ? "255,122,61" : "154,164,173";
  const segs = lines(a, v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99));
  return `<div class="sb-ch"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">`
    + `<stop offset="0" stop-color="rgba(${tint},.13)"/><stop offset="1" stop-color="rgba(${tint},.02)"/></linearGradient></defs>${baseLine}`
    + (limit ? `<line x1="0" y1="1" x2="100" y2="1" stroke="var(--basalt-500)" stroke-width="1" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : "")
    + segs.map(p => area(p, `url(#${id})`) + poly(p, `stroke="${accent ? "var(--accent)" : "var(--fg-2)"}" stroke-width="1.5"`)).join("")
    + `</svg></div>`;
}
const gy = t => t ? 100 - t * 92 - 4 : 4;
const grid = fr => fr.map(t => `<line x1="0" x2="100" y1="${gy(t)}" y2="${gy(t)}" stroke="var(--line-soft)" vector-effect="non-scaling-stroke"/>`).join("");
const ticks = max => [[4, max], [50, max / 2]].map(t => `<span class="tk" style="top:${t[0]}%">${tick(t[1])}</span>`).join("");

/* ---- top bar & profile selection ---- */
function setState(s, label) { $("#state").dataset.s = s; text($("#state"), label); }

let selectedProfile = "";
let userPickedProfile = false;
let lastProfilesKey = "";

function profilesList() { return (M && Array.isArray(M.profiles)) ? M.profiles : []; }
function findProfile(name) { return profilesList().find(p => p.name === name) || null; }

function syncProfileSelect() {
  const sel = $("#ctl-model");
  const list = profilesList();
  const ctl = (M && M.control) || {};
  const active = ctl.active_profile || "";
  const def = (M && M.default_profile) || (list[0] ? list[0].name : "");

  const key = list.map(p => `${p.name}:${p.artifact_exists ? 1 : 0}`).join("|");
  if (key !== lastProfilesKey) {
    lastProfilesKey = key;
    sel.replaceChildren(...list.map(p => {
      const opt = document.createElement("option");
      opt.value = p.name;
      opt.textContent = p.artifact_exists ? p.name : `${p.name} (missing)`;
      opt.disabled = !p.artifact_exists;
      return opt;
    }));
  }

  if (!userPickedProfile) {
    selectedProfile = active || def || (list[0] ? list[0].name : "");
  } else if (selectedProfile && !findProfile(selectedProfile)) {
    userPickedProfile = false;
    selectedProfile = active || def || "";
  }
  if (selectedProfile && sel.value !== selectedProfile) { sel.value = selectedProfile; }
}

$("#ctl-model").addEventListener("change", () => {
  selectedProfile = $("#ctl-model").value;
  userPickedProfile = true;
  if (!placementLive() && !P.dirty) { applyProfileDefaultShares(); }
  draw();
});

/* ---- sidebar ---- */
const sbRow = (k, v, u, st) => `<div class="sb-row"><span class="k">${k}</span>${st ? `<span class="st">${st}</span>` : ""}<span class="num">${v}${u ? `<span class="u">${u}</span>` : ""}</span></div>`;
const bar = f => `<div class="bar4"><i style="width:${(clamp(f || 0, 0, 1) * 100).toFixed(1)}%"></i></div>`;
const r0 = v => num(v) ? String(Math.round(v)) : "-";
function sbLoad(h, now, label = "Load") {
  const s = stats(h);
  return `<div class="sb-met grow">${sbRow(label, num(now) ? `${Math.round(now)}%` : "-", "", s ? `Min ${Math.round(s.min)} · Avg ${Math.round(s.avg)}%` : "")}${sbChart(h, 0, 100, true)}</div>`;
}
function sbPower(h, now, lim) {
  const s = stats(h), top = num(lim) && lim > 0 ? lim : Math.max(1, s ? s.max : 1);
  return `<div class="sb-met grow">${sbRow("Power", `${r0(now)}${num(lim) ? ` / ${Math.round(lim)}` : ""}`, "W", s ? `Avg ${Math.round(s.avg)} W` : "")}${sbChart(h, 0, top, false, num(lim))}</div>`;
}
function sbTemp(h, now) {
  const s = stats(h), lo = Math.min(40, s ? Math.floor(s.min) - 5 : 40), hi = Math.max(85, s ? Math.ceil(s.max) + 5 : 85);
  return `<div class="sb-met grow">${sbRow("Temp", r0(now), "°C", s ? `Min ${Math.round(s.min)} · Max ${Math.round(s.max)} °C` : "")}${sbChart(h, lo, hi, false)}</div>`;
}
const link = g => num(g.pcie_gen) ? `Gen${g.pcie_gen}${num(g.pcie_width) ? ` x${g.pcie_width}` : ""}` : "";
const vramRow = g => `<div class="sb-met">${sbRow("VRAM", num(g.mem_used) ? `${gib(g.mem_used)} / ${gib(g.mem_total)}` : "-", "GiB")}${bar(num(g.mem_total) ? g.mem_used / g.mem_total : 0)}</div>`;
function sbGpu(g, h, name, alone) {
  const right = alone ? `<span class="num">${esc(link(g))}</span>`
    : `<span class="num">${num(g.temp) ? `<b>${Math.round(g.temp)}</b><span class="u">°C</span>` : ""}${num(g.temp) && link(g) ? " · " : ""}${esc(link(g))}</span>`;
  return `<div class="sb-gpu"><div class="sb-gt"><span>${esc(name)}</span>${right}</div>${vramRow(g)}`
    + sbLoad(tail(h.util), g.util) + sbPower(tail(h.power), g.power, g.power_limit) + (alone ? sbTemp(tail(h.temp), g.temp) : "") + `</div>`;
}
function sbKvBlock(live, kvBytes) {
  const cap = live && num(live.kv_capacity_tokens) && live.kv_capacity_tokens > 0 ? live.kv_capacity_tokens : null;
  if (cap != null) {
    const used = num(live.kv_used_tokens) ? live.kv_used_tokens : 0;
    const meta = kvMeta(live.kv_mode, cap, live.max_context, live.max_concurrency);
    const tip = `${fmt(used)} / ${fmt(cap)} tokens (${fmt(live.kv_used_pages)} / ${fmt(live.kv_capacity_pages)} pages · 64 tok/page)`
      + (num(kvBytes) ? ` · ${gib(kvBytes)} GiB` : "") + (meta.detail ? ` — ${meta.detail}` : "");
    const head = num(kvBytes)
      ? sbRow("KV pool", gib(kvBytes), "GiB", `${kt(used)} / ${kt(cap)}`)
      : sbRow("KV pool", `${kt(used)} / ${kt(cap)}`, "tok");
    return `<div class="sb-met" title="${esc(tip)}">${head}${bar(used / cap)}`
      + (meta.side ? `<div class="sb-foot sb-kv-mode">${esc(meta.side)}</div>` : "") + `</div>`;
  }
  return num(kvBytes) ? sbRow("KV cache", gib(kvBytes), "GiB") : "";
}
function drawSide(hw, st, hist, pl, eng, live) {
  gid = 0;
  const G = hw.gpus || [], H = Object.fromEntries((hist.gpus || []).map(x => [x.index, x]));
  const named = Object.fromEntries((st.gpus || []).map(g => [g.index, shortGpu(g.name)]));
  const title = g => `GPU ${g.index} · ${named[g.index] || "GPU"}`;
  html($("#gpus"), !G.length ? `<div class="sb-none">No GPU readings (NVML unavailable).</div>`
    : G.map(g => sbGpu(g, H[g.index] || {}, G.length === 1 ? named[g.index] || title(g) : title(g), G.length === 1)).join(""));

  const cpu = shortCpu(st.cpu_name);
  text($("#cpu-name"), cpu); $("#cpu-name").title = st.cpu_name || "";
  html($("#sys"), sbRow("CPU", num(hw.cpu) ? `${Math.round(hw.cpu)}%` : "-")
    + `<div class="sb-met">${sbRow("RAM", num(hw.ram_total) ? `${gib(hw.ram_used)} / ${gib(hw.ram_total)}` : "-", "GiB")}${bar(num(hw.ram_total) ? hw.ram_used / hw.ram_total : 0)}</div>`
    + sbRow("Disk read", num(hw.disk_read_mb) ? hw.disk_read_mb.toFixed(1) : "-", "MB/s")
    + (st.driver ? `<div class="sb-foot">Driver ${esc(st.driver)}${st.cuda ? ` · CUDA ${esc(st.cuda)}` : ""}</div>` : ""));

  const m = pl && pl.mechanism;
  if (!m || !m.total_experts) {
    const prof = findProfile(selectedProfile);
    if (eng.reachable) {
      const kvHtml = sbKvBlock(live, null);
      html($("#experts"), `<div class="sb-none flat">This model has no expert placement.</div>`
        + (kvHtml ? `<div class="sb-body flat">${kvHtml}</div>` : ""));
      return;
    }
    const hint = prof && prof.default_experts ? `Profile default: ${prof.default_experts}` : "No model loaded.";
    const pm = prof ? kvMeta(prof.kv_mode, prof.kv_capacity, prof.max_context, prof.max_concurrency) : null;
    const kvLine = prof && pm && pm.side
      ? `<div class="sb-foot">KV pool: ${num(prof.kv_capacity) ? `${kt(prof.kv_capacity)} · ` : ""}${esc(pm.side)}</div>` : "";
    html($("#experts"), `<div class="sb-none flat">${esc(hint)}</div>${kvLine}`);
    return;
  }
  const total = m.total_experts;
  const tiers = [["VRAM", "var(--fg)", m.vram.experts], ["RAM", "var(--fg-3)", m.ram.experts], ["SSD", "var(--basalt-500)", m.ssd.experts]];
  const win = (eng.window || {}).expert_hit, all = (eng.total || {}).expert_hit;
  html($("#experts"), `<div class="sb-stack" aria-hidden="true">${tiers.map(t => `<i style="width:${((t[2] || 0) / total * 100).toFixed(2)}%;background:${t[1]}"></i>`).join("")}</div>`
    + `<div class="sb-leg">${tiers.map(t => `<div style="--c:${t[1]}"><span>${t[0]}</span><b>${pct((t[2] || 0) / total, (t[2] || 0) / total < 1 ? 1 : 0)}</b></div>`).join("")}</div>`
    + `<div class="sb-body flat">${sbRow("VRAM hit", pct(num(win) ? win : all, 1), "", num(win) ? "Last 60 s" : num(all) ? "Since start" : "")}`
    + sbRow("Experts", `${fmt(m.vram.experts)} · ${fmt(m.ram.experts)} · ${fmt(m.ssd.experts)}`, "", `of ${fmt(total)}`)
    + sbRow("Expert VRAM", gib(m.vram.bytes), "GiB") + sbKvBlock(live, m.kv && m.kv.bytes)
    + (pl.switching ? `<div class="sb-foot warn">Placement switch in progress</div>`
      : pl.last_switch && pl.last_switch.message ? `<div class="sb-foot${pl.last_switch.ok ? "" : " err"}" title="${esc(pl.last_switch.message)}">Last switch: ${esc(pl.last_switch.message)}</div>` : "")
    + `</div>`);
}

/* ---- Speed ---- */
function drawHero(live, hist, reqs, best, eng) {
  const generating = live.state === "generating", reading = live.state === "reading";
  const rd = reqs.find(x => x.decode_s > 0 && x.output_tokens > 0), last = rd ? rd.output_tokens / rd.decode_s : null;
  const liveDec = generating && num(live.tok_s) && live.tok_s > 0, dec = liveDec ? live.tok_s : last;
  text($("#dec-k"), liveDec ? "Decode · All requests" : last != null ? "Decode · Last request" : "Decode");
  html($("#dec-v"), num(dec) ? `${dec.toFixed(1)}<small>tok/s</small>` : "-");
  $("#dec-v").classList.toggle("idle", !liveDec);
  const da = tail(hist.tok_s);
  const max = nice(Math.max(40, ...da.filter(num)));
  const y = v => 100 - 4 - Math.min(v, max) / max * 92;
  html($("#dec-chart"), `<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Decode tokens per second, last 60 seconds">${grid([0, .25, .5, .75])}`
    + lines(da, y).map(p => poly(p, `stroke="var(--accent)" stroke-width="1.7"`)).join("") + `</svg>${ticks(max)}`);

  const rp = reqs.find(x => x.prefill_s > 0 && x.read_tokens > 0), lastPre = rp ? rp.read_tokens / rp.prefill_s : null;
  const livePre = reading && num(live.prefill_tok_s) && live.prefill_tok_s > 0;
  const pre = livePre ? live.prefill_tok_s : lastPre;
  text($("#pre-k"), livePre ? "Prefill" : lastPre != null ? "Prefill · Last request" : "Prefill");
  html($("#pre-v"), num(pre) ? `${fmt(pre)}<small>tok/s</small>` : "-");
  const pa = tail(hist.prefill_tok_s);
  const pmax = nice(Math.max(1000, ...pa.filter(num)));
  html($("#pre-chart"), `<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="Prefill tokens per second, last 60 seconds">${grid([0, .5])}`
    + lines(pa, v => 100 - 4 - Math.min(v, pmax) / pmax * 92).map(p => poly(p, `stroke="var(--fg)" stroke-width="1.6"`)).join("") + `</svg>${ticks(pmax)}`);
  const r = reqs[0];
  html($("#pre-last"), r && num(r.prompt_tokens) ? `<b>${fmt(r.prompt_tokens)}</b> tok${r.prefill_s > 0 ? ` in <b>${r.prefill_s.toFixed(2)}</b> s` : ""}` : "-");
  const hit = r && r.prompt_tokens > 0 ? r.reused / r.prompt_tokens : (eng.window || {}).prefix_hit;
  text($("#pre-hit"), pct(hit));

  const bd = best.decode, bp = best.prefill, lanes = live.max_concurrency;
  html($("#foot-dec"), `${fmt(live.running)} of ${fmt(lanes)} lanes busy${live.waiting > 0 ? ` · ${fmt(live.waiting)} waiting` : ""}${live.paused > 0 ? ` · ${fmt(live.paused)} paused` : ""} · Best <b>${bd ? fmt(bd.tok_s, 1) : "-"}</b> tok/s`);
  html($("#foot-pre"), `Best <b>${bp ? fmt(bp.tok_s) : "-"}</b> tok/s`);
  $("#foot-dec").title = bd ? `Fastest decode of a whole request on this server: req#${bd.id}, ${fmt(bd.tokens)} tokens, ${clock(bd.time * 1000)}` : "";
  $("#foot-pre").title = bp ? `Fastest prompt read on this server: req#${bp.id}, ${fmt(bp.tokens)} tokens read, ${clock(bp.time * 1000)}` : "";
}

/* ---- main card: Requests | Engine ---- */
let tab = sessionStorage.getItem("infernix-monitor.tab") || "req";
$("#tabs").addEventListener("click", e => {
  const b = e.target.closest("button[data-t]"); if (!b) return;
  tab = b.dataset.t; try { sessionStorage.setItem("infernix-monitor.tab", tab); } catch (err) { /* private mode */ }
  draw();
});
function requestsPane(reqs, sources) {
  if (!sources.request_log) return `<div class="empty">Request logging is disabled.</div>`;
  if (!reqs.length) return `<div class="empty">No finished requests yet.</div>`;
  return `<table><thead><tr><th>Time</th><th>ID</th><th>API</th><th class="r">Prompt</th><th class="r">Hit</th><th class="r">Output</th>`
    + `<th class="r">Prep</th><th class="r">TTFT</th><th class="r">Prefill</th><th class="r">Decode</th><th class="r">Accept</th><th class="r">Duration</th></tr></thead><tbody>`
    + reqs.map(r => {
      const normalFinish = !r.finish || r.finish === "stop" || r.finish === "stop_token" || r.finish === "stop_string";
      const odd = normalFinish ? "" : (r.finish === "error" ? "err" : "warn");
      const badge = odd ? ` · ${esc(String(r.finish).replace(/_/g, " "))}`
        : (r.tool_calls > 0 ? ` <span class="dim">· ${fmt(r.tool_calls)} tool${r.tool_calls === 1 ? "" : "s"}</span>` : "");
      const prepStr = num(r.prepare_s) && r.prepare_s > 0
        ? (r.prepare_s >= 1 ? `${r.prepare_s.toFixed(2)} s` : `${Math.round(r.prepare_s * 1000)} ms`) : "-";
      const prepCls = num(r.prepare_s) && r.prepare_s >= 1 ? "r warn" : "r dim";
      const preRate = r.prefill_s > 0 && r.read_tokens > 0 ? kt(r.read_tokens / r.prefill_s) : "-";
      const preTip = r.prefill_s > 0 && r.read_tokens > 0
        ? `${fmt(r.read_tokens)} uncached tok in ${r.prefill_s.toFixed(2)} s` : "";
      const ttftTip = num(r.prepare_s) && num(r.prefill_s)
        ? `prepare ${prepStr} + prefill ${r.prefill_s.toFixed(2)} s` : "";
      const rate = r.decode_s > 0 && r.output_tokens > 0 ? (r.output_tokens / r.decode_s).toFixed(1) : "-";
      return `<tr><td>${clock(r.time * 1000)}</td><td class="${odd}">req#${esc(r.id)}${badge}</td>`
        + `<td class="dim">${esc(r.protocol || "-")}</td><td class="r">${fmt(r.prompt_tokens)}</td>`
        + `<td class="r dim">${r.prompt_tokens > 0 ? pct(r.reused / r.prompt_tokens) : "-"}</td>`
        + `<td class="r">${fmt(r.output_tokens)}</td><td class="${prepCls}">${prepStr}</td>`
        + `<td class="r"${ttftTip ? ` title="${esc(ttftTip)}"` : ""}>${r.ttft_s > 0 ? `${r.ttft_s.toFixed(2)} s` : "-"}</td>`
        + `<td class="r"${preTip ? ` title="${esc(preTip)}"` : ""}>${preRate}</td>`
        + `<td class="r">${rate}</td><td class="r dim">${r.drafted > 20 ? pct(r.accepted / r.drafted) : "-"}</td>`
        + `<td class="r">${num(r.duration_s) ? `${r.duration_s.toFixed(1)} s` : "-"}</td></tr>`;
    }).join("") + `</tbody></table>`;
}
function enginePane(live, eng, ctl, pl) {
  const w = eng.window || {}, t = eng.total || {};
  const row = (k, v, note, title) => `<tr${title ? ` title="${esc(title)}"` : ""}><td>${k}</td><td class="r">${v}</td><td class="dim">${note || ""}</td></tr>`;
  const prof = findProfile((ctl && ctl.active_profile) || selectedProfile);
  let profileTable = "";
  if (prof) {
    const label = (ctl && ctl.active_profile) ? "Active profile" : "Selected profile";
    const ctx = prof.max_context, conc = prof.max_concurrency;
    const logical = num(ctx) && num(conc) ? ctx * conc : null;
    const pm = kvMeta(prof.kv_mode, prof.kv_capacity, ctx, conc);
    const ctxLines = num(prof.kv_capacity) && num(ctx) && ctx > 0 ? prof.kv_capacity / ctx : null;
    const kvPoolVal = num(prof.kv_capacity) ? kt(prof.kv_capacity) : "-";
    const kvPoolNote = num(prof.kv_capacity)
      ? `explicit${ctxLines != null ? ` · ${fmtX(ctxLines)} ctx` : ""}`
      : "";
    const kvPoolTip = num(prof.kv_capacity) ? `--kv-capacity ${fmt(prof.kv_capacity)} tokens` : "";
    const hostVal = num(prof.host_context_mib) ? fmtMib(prof.host_context_mib) : "-";
    const hostNote = num(prof.host_context_mib)
      ? (prof.host_context_mib === 0 ? "disabled" : `${fmt(prof.host_context_mib)} MiB`)
      : "";
    profileTable = `<table><thead><tr><th>${label}</th><th class="r">${esc(prof.name)}</th><th></th></tr></thead><tbody>`
      + row("Served name", esc(prof.served_name || "-"))
      + row("KV / spec", `${esc(prof.kv_dtype || "-")} / ${esc(prof.spec || "none")}`)
      + row("Context / lanes", `${num(ctx) ? kt(ctx) : "-"} × ${fmt(conc)}`, logical != null ? `${kt(logical)} max` : "")
      + row("KV pool", kvPoolVal, esc(kvPoolNote), kvPoolTip)
      + row("KV mode", esc(pm.label), esc(pm.profileDetail))
      + row("Host prefix", esc(hostVal), esc(hostNote))
      + row("Default placement", esc(prof.default_experts || "vram=100%"))
      + `</tbody></table>`;
  }
  const lctx = live.max_context, lconc = live.max_concurrency;
  const llogical = num(lctx) && num(lconc) ? lctx * lconc : null;
  const lcap = live.kv_capacity_tokens, lused = num(live.kv_used_tokens) ? live.kv_used_tokens : 0;
  const hasKv = num(lcap) && lcap > 0;
  const lm = hasKv ? kvMeta(live.kv_mode, lcap, lctx, lconc) : null;
  const kvBytes = pl && pl.mechanism && pl.mechanism.kv && num(pl.mechanism.kv.bytes) ? pl.mechanism.kv.bytes : null;
  const kvVal = hasKv ? `${kt(lused)} / ${kt(lcap)}` : "-";
  const kvNote = hasKv
    ? `${kvBytes != null ? `${gib(kvBytes)} GiB · ` : ""}${fmt(live.kv_used_pages)}/${fmt(live.kv_capacity_pages)} pg`
    : "used / pool capacity";
  const kvTip = hasKv ? `${fmt(lused)} / ${fmt(lcap)} tokens (${fmt(live.kv_used_pages)} / ${fmt(live.kv_capacity_pages)} pages · 64 tok/page)` : "";
  const hasHost = num(live.host_cache_capacity_bytes) && live.host_cache_capacity_bytes > 0;
  const hasDisk = num(live.disk_cache_capacity_bytes) && live.disk_cache_capacity_bytes > 0;
  return profileTable
    + `<table><thead><tr><th>Engine</th><th class="r">Now</th><th></th></tr></thead><tbody>`
    + row("Running", `${fmt(live.running)} / ${fmt(live.max_concurrency)}`, "resident requests / lanes")
    + row("Prefilling", fmt(live.prefilling)) + row("Decode-ready", fmt(live.decode_ready))
    + row("Waiting", fmt(live.waiting), "for initial admission") + row("Paused", fmt(live.paused), "waiting for recovery")
    + row("Max context", num(lctx) ? kt(lctx) : "-",
      llogical != null ? `per req · ${kt(llogical)} total` : "tokens per request")
    + row("KV pool", kvVal, esc(kvNote), kvTip)
    + row("KV mode", lm ? esc(lm.label) : "-", lm ? esc(lm.detail) : "", lm ? `Upfront KV pool: ${lm.detail}` : "")
    + (hasHost ? row("Host prefix", `${gib(live.host_cache_used_bytes || 0)} / ${gib(live.host_cache_capacity_bytes)} GiB`, "RAM prefix cache") : "")
    + (hasDisk ? row("Disk prefix", `${gib(live.disk_cache_used_bytes || 0)} / ${gib(live.disk_cache_capacity_bytes)} GiB`, "SSD prefix cache") : "")
    + `</tbody></table><table><thead><tr><th>Rates</th><th class="r">Last 60 s</th><th class="r">Since start</th></tr></thead><tbody>`
    + `<tr><td>Prefix-cache hit</td><td class="r">${pct(w.prefix_hit)}</td><td class="r">${pct(t.prefix_hit)}</td></tr>`
    + `<tr><td>Draft acceptance${eng.spec_backend ? ` (${esc(eng.spec_backend)})` : ""}</td><td class="r">${pct(w.accept)}</td><td class="r">${pct(t.accept)}</td></tr>`
    + `<tr><td>Expert VRAM hit</td><td class="r">${pct(w.expert_hit, 1)}</td><td class="r">${pct(t.expert_hit, 1)}</td></tr>`
    + `<tr><td>Tokens decoded</td><td class="r"></td><td class="r">${num(t.decode_tokens) ? kt(t.decode_tokens) : "-"}</td></tr>`
    + `<tr><td>Tokens prefilled</td><td class="r"></td><td class="r">${num(t.prefill_tokens) ? kt(t.prefill_tokens) : "-"}</td></tr>`
    + `</tbody></table><div class="qsum"><span>Up <b>${dur(eng.uptime_s)}</b></span><span>${esc(eng.url || "")}</span></div>`;
}
function drawMain(live, eng, reqs, sources, ctl, pl) {
  const T = [["req", "Requests"], ["engine", `Engine${live.waiting > 0 ? ` (${live.waiting} waiting)` : ""}`]];
  const cur = T.some(t => t[0] === tab) ? tab : T[0][0];
  html($("#tabs"), T.map(t => `<button type="button" role="tab" data-t="${t[0]}" aria-selected="${t[0] === cur}">${t[1]}</button>`).join(""));
  html($("#pane"), cur === "req" ? requestsPane(reqs, sources) : enginePane(live, eng, ctl, pl));
}

/* ---- placement: VRAM and RAM shares of the experts, the rest on SSD ---- */
const P = { open: false, dirty: false, applied: 0, seq: 0, timer: 0, err: false, pendingReserve: null };
const plV = $("#pl-vram"), plR = $("#pl-ram");
const shares = () => ({ vram: +plV.value, ram: +plR.value });
function setShares(vram, ram) {
  plV.value = vram; plR.max = 100 - vram; plR.value = Math.min(ram, 100 - vram);
  const s = shares();
  text($("#pl-vram-v"), `${s.vram}%`); text($("#pl-ram-v"), `${s.ram}%`); text($("#pl-ssd-v"), `${100 - s.vram - s.ram}%`);
}
function applyProfileDefaultShares() {
  const prof = findProfile(selectedProfile);
  if (prof && prof.default_shares) {
    setShares(prof.default_shares.vram, prof.default_shares.ram);
  } else {
    setShares(100, 0);
  }
}
function note(msg, err) { P.err = !!err; text($("#pl-note"), msg); $("#pl-note").classList.toggle("err", P.err); }
const placementLive = () => M && M.engine && M.engine.reachable && M.placement && M.placement.supported;
function formatPreviewNote(r, suffix = "") {
  const c = r.placement || {}, d = r.predicted || {};
  const problem = !d.fits ? "does not fit in VRAM" : !d.ram_fits ? "more RAM than is available" : "";
  return {
    text: `${fmt(c.vram)} · ${fmt(c.ram)} · ${fmt(c.ssd)} experts; VRAM ${gib(d.vram_expert_bytes)} GiB, ${gib(d.vram_free_after)} free after; RAM ${gib(d.ram_expert_bytes)} GiB${suffix}${problem ? ` — ${problem}` : ""}`,
    err: !!problem
  };
}
function preview() {
  clearTimeout(P.timer);
  P.pendingReserve = null;
  if (!placementLive()) { note(M && M.control && M.control.enabled ? "Load uses these shares." : ""); return; }
  const seq = ++P.seq;
  P.timer = setTimeout(async () => {
    try {
      const r = await post("api/placement", { ...shares(), dry_run: true });
      if (seq !== P.seq) return;
      const out = formatPreviewNote(r);
      note(out.text, out.err);
    } catch (e) { if (seq === P.seq) note(e.message, true); }
  }, 250);
}
function moved() { P.dirty = true; setShares(+plV.value, +plR.value); preview(); drawPlace(); }
plV.addEventListener("input", moved);
plR.addEventListener("input", moved);
$("#pl-all").addEventListener("click", () => { setShares(100, 0); moved(); });
$("#pl-gaming").addEventListener("click", async () => {
  if (!placementLive()) return;
  clearTimeout(P.timer);
  const seq = ++P.seq;
  const g = (M && M.gaming_reserve) || { vram_gb: 32, ram_gb: 24 };
  const req = { reserve_vram_gb: g.vram_gb, reserve_ram_gb: g.ram_gb };
  P.dirty = true; P.pendingReserve = req;
  note("Computing gaming reserve…");
  drawPlace();
  try {
    const r = await post("api/placement", { ...req, dry_run: true });
    if (seq !== P.seq) return;
    if (r.plan && r.plan.total > 0) {
      setShares(Math.max(1, Math.round(r.plan.vram / r.plan.total * 100)), Math.round(r.plan.ram / r.plan.total * 100));
    }
    const out = formatPreviewNote(r, ` (reserve ${g.vram_gb}G VRAM / ${g.ram_gb}G RAM)`);
    note(out.text, out.err);
  } catch (e) { if (seq === P.seq) note(e.message, true); }
  drawPlace();
});
function resetEditor() { P.dirty = false; P.pendingReserve = null; P.seq++; note(""); }
$("#pl-reset").addEventListener("click", () => { resetEditor(); draw(); });
$("#pl-toggle").addEventListener("click", () => {
  P.open = !P.open;
  if (!P.open && !P.applied) resetEditor();
  if (P.open && !placementLive() && !P.dirty) applyProfileDefaultShares();
  draw();
});
$("#pl-apply").addEventListener("click", async () => {
  $("#pl-apply").disabled = true;
  try {
    const payload = P.pendingReserve ? { ...P.pendingReserve, dry_run: false } : shares();
    await post("api/placement", payload);
    P.applied = Date.now(); P.pendingReserve = null; note("Switching…");
  } catch (e) { note(e.message, true); }
  drawPlace();
});
function drawPlace() {
  const pl = M && M.placement, ctl = (M && M.control) || {}, live = placementLive();
  const unloaded = !(M && M.engine && M.engine.reachable), usable = live || (ctl.enabled && unloaded);
  $("#pl-toggle").hidden = !usable;
  text($("#pl-toggle"), P.open ? "Close" : "Change");
  $("#place").hidden = !(usable && P.open);
  if (P.applied && live && !pl.switching && Date.now() - P.applied > 2500) {
    P.applied = 0; P.dirty = false;
    const ls = pl.last_switch || {};
    note(ls.ok === false ? ls.message || "The switch failed." : "", ls.ok === false);
  }
  if (!P.dirty && live) {
    const m = pl.mechanism, t = m.total_experts;
    setShares(Math.max(1, Math.round(m.vram.experts / t * 100)), Math.round(m.ram.experts / t * 100));
  } else if (!P.dirty && unloaded) {
    applyProfileDefaultShares();
    if (!P.err) note(ctl.enabled ? "Load uses these shares." : "");
  }
  $("#pl-gaming").hidden = !live;
  $("#pl-apply").hidden = !live;
  $("#pl-apply").disabled = !P.dirty || !!P.applied || !!(pl && pl.switching);
  $("#pl-reset").hidden = !live;
  $("#pl-reset").disabled = !P.dirty;
}

/* ---- Load / Switch / Unload ---- */
function drawControl() {
  const ctl = (M && M.control) || {};
  $("#ctl").hidden = !ctl.enabled;
  if (!ctl.enabled) return;
  syncProfileSelect();
  const up = !!(M.engine && M.engine.reachable);
  const busy = !!ctl.busy || ["loading", "unloading", "switching"].includes((M.live || {}).state);
  const active = ctl.active_profile || "";
  const switchingProfile = up && selectedProfile && active && selectedProfile !== active;
  const chosen = findProfile(selectedProfile);
  const canLoad = !!chosen && chosen.artifact_exists;

  $("#ctl-model").disabled = busy || profilesList().length === 0;
  const loadBtn = $("#ctl-load");
  if (!up) {
    loadBtn.hidden = false;
    text(loadBtn, "Load");
    loadBtn.disabled = busy || !canLoad;
  } else if (switchingProfile) {
    loadBtn.hidden = false;
    text(loadBtn, "Switch");
    loadBtn.disabled = busy || !canLoad;
  } else {
    loadBtn.hidden = true;
  }
  $("#ctl-unload").disabled = busy || !up;

  const last = ctl.last, msg = $("#ctl-msg");
  const show = last && (!last.ok || Date.now() / 1000 - last.time < 60);
  text(msg, busy ? "" : show ? `${last.action}${last.profile ? ` ${last.profile}` : ""}: ${last.message || (last.ok ? "done" : "failed")}` : "");
  msg.title = show ? last.message || "" : "";
  msg.classList.toggle("err", !!(show && !last.ok));
}
async function control(body) {
  try { M.control = await post("api/control", body); }
  catch (e) { M.control = { ...M.control, last: { action: body.action, profile: body.profile || null, ok: false, message: e.message, time: Date.now() / 1000 } }; }
  draw();
}
$("#ctl-load").addEventListener("click", () => {
  const up = !!(M && M.engine && M.engine.reachable);
  const active = M && M.control && M.control.active_profile;
  if (up && active && selectedProfile && selectedProfile !== active) {
    const running = (M.live && M.live.running) || 0;
    const prompt = running > 0
      ? `Switch from ${active} to ${selectedProfile}? ${running} active request(s) will be cut off.`
      : `Switch from ${active} to ${selectedProfile}?`;
    if (!confirm(prompt)) return;
  }
  const body = { action: "load", profile: selectedProfile };
  if (P.open && P.dirty) { Object.assign(body, shares()); resetEditor(); }
  userPickedProfile = false;
  control(body);
});
$("#ctl-unload").addEventListener("click", () => {
  const running = (M && M.live && M.live.running) || 0;
  const prompt = running > 0
    ? `Unload the model? ${running} active request(s) will be cut off.`
    : "Unload the model and release all VRAM?";
  if (confirm(prompt)) {
    userPickedProfile = false;
    control({ action: "unload" });
  }
});

/* ---- the whole page ---- */
const STATE = { offline: "Offline", unloaded: "Unloaded", starting: "Loading", loading: "Loading",
  stopping: "Unloading", unloading: "Unloading", switching: "Switching", idle: "Idle",
  reading: "Reading", generating: "Generating" };
function draw() {
  if (!M) return;
  const live = M.live || {}, eng = M.engine || {}, hist = M.history || {}, reqs = M.requests || {}, ctl = M.control || {};
  const s = live.state || "offline";
  setState(s, `${STATE[s] || s}${live.waiting > 0 ? ` · ${live.waiting} waiting` : ""}`);
  text($("#model"), eng.model || (ctl.active_profile ? ctl.active_profile : ""));
  drawControl();
  drawSide(M.hardware || {}, M.hardware_static || {}, hist, M.placement, eng, live);
  drawHero(live, hist, reqs, M.best || {}, eng);
  drawMain(live, eng, reqs, M.sources || {}, ctl, M.placement);
  drawPlace();
}

/* ---- logs ---- */
const logEl = $("#log"), MAXLOG = 400;
let logCount = 0, follow = true;
function lineEl(e) {
  const d = document.createElement("div");
  if (e.lvl !== "info") d.className = e.lvl;
  const t = document.createElement("i"); t.textContent = clock(e.t * 1000);
  d.append(t, `  ${e.msg}`);
  return d;
}
function append(lines) {
  logEl.querySelector(".empty")?.remove();
  logEl.append(...lines.map(lineEl));
  while (logEl.childElementCount > MAXLOG) logEl.firstChild.remove();
  logCount += lines.length; text($("#log-count"), `${fmt(logCount)} lines`);
  if (follow) logEl.scrollTop = logEl.scrollHeight;
}
logEl.addEventListener("scroll", () => { follow = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 12; });
function clearLog(note) {
  logCount = 0; text($("#log-count"), "");
  const d = document.createElement("div"); d.className = "empty"; d.textContent = note; logEl.replaceChildren(d);
}

/* ---- polling ---- */
let lastLog = 0;
async function pollState() {
  try {
    M = await get("api/state"); draw();
  } catch (e) {
    M = null; setState("offline", "Monitor offline"); $("#ctl").hidden = true;
  }
  setTimeout(pollState, 1000);
}
async function pollLog() {
  try {
    const r = await get(`api/logs?after=${lastLog}`);
    if (r.last < lastLog) { lastLog = 0; clearLog("The monitor restarted."); }
    else if (r.lines.length) { lastLog = r.last; append(r.lines); }
    else if (!logCount && !logEl.firstChild) clearLog("No log lines yet.");
  } catch (e) { /* the state poll reports the connection */ }
  setTimeout(pollLog, 1000);
}

$("#host").textContent = location.host;
setShares(100, 0);
pollState(); pollLog();
