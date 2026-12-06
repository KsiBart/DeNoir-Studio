// Router + the always-visible mini monitor in the sidebar.

import { api, boot, brandName, jobsOf, screenOf, setting, state, subscribe } from "./store.js";
import { button, failedToast, icon, kindLabel, modelName, waitingCount } from "./kit.js";
import { h, pct, toast } from "./ui.js";
import { avatarsView } from "./views/avatars.js";
import { faceswapView } from "./views/faceswap.js";
import { imageView } from "./views/image.js";
import { galleryView, readyToast } from "./views/gallery.js";
import { downloads, modelsView } from "./views/models.js";
import { memWait, monitorView } from "./views/monitor.js";
import { settingsView } from "./views/settings.js";
import { openQueue } from "./views/queue.js";
import { videoView } from "./views/video.js";

const VIEWS = { avatars: avatarsView, image: imageView, video: videoView, faceswap: faceswapView, gallery: galleryView, models: modelsView, monitor: monitorView, settings: settingsView };
const main = document.getElementById("view");

const KINDS = { image: "Image", video: "Video", faceswap: "Face swap", avatars: "Avatar" };
const label = kindLabel;
const unseen = new Map(); // kind -> "done" | "error": finished while you were on another screen
let current;

function route() {
  let name = VIEWS[location.hash.slice(1)] ? location.hash.slice(1) : state.settings?.values.start_view || "image";
  if (name === "faceswap" && state.features?.face_swap === false) name = "image"; // switched off in brand/features.json
  current = name;
  if (["avatars", "image", "video"].includes(name)) api.avatars().catch(() => {}); // made on another device meanwhile
  unseen.delete(name);
  activity();
  main.firstChild?.cleanup?.();
  main.replaceChildren(VIEWS[name]());
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === name));
}

// A spinner only on the screen whose job runs; a screen with jobs waiting shows how many (rule R2 "Queue"). A dot when
// a job finished (red if it didn't) while you were elsewhere, until you open that screen.
function activity() {
  for (const kind of Object.keys(KINDS)) {
    const a = document.querySelector(`nav a[data-view="${kind}"]`);
    const runs = jobsOf(kind).filter((j) => j.state === "running"), running = runs.length > 0, waits = waitingCount(kind), busy = running || waits > 0;
    const mem = running && runs.every(memWait); // can't load its model yet: an amber ring, not the spinner (f-monitor-memory)
    a.classList.toggle("busy", running && !mem);
    a.classList.toggle("memwait", mem);
    let count = a.querySelector(".nav-count");
    if (!count) a.append(count = h("span", { class: "nav-count", "aria-hidden": "true" }));
    count.textContent = !running && waits ? String(waits) : "";
    a.classList.toggle("done-new", !busy && unseen.get(kind) === "done");
    a.classList.toggle("err-new", !busy && unseen.get(kind) === "error");
    a.title = mem ? "Waiting for memory" : running ? `Running${waits ? ` · ${waits} waiting` : ""}` : waits ? `${waits} waiting`
      : unseen.has(kind) ? (unseen.get(kind) === "error" ? "A job didn't finish" : "New result") : "";
    a.setAttribute("aria-description", a.title); // the count and the dots are not only visual
  }
}

function onFinished(job) {
  const screen = screenOf(job.kind);
  if (screen === current || !(screen in KINDS)) return;
  const failed = job.state === "error" && !/^Stopped\b/.test(job.error || ""); // a stop you made is not a failure
  if (failed) unseen.set(screen, "error");
  else if (job.state === "done" || job.outputs.length) unseen.set(screen, "done");
  else return;
  if (failed) failedToast(job); // title, reason and "Open <Screen>"
  else readyToast(job); // with its picture, and Play or Open
}

const gig = (bytes) => Math.round(bytes / 2 ** 30);
const clock = (job) => { const t = ((job.finished || Date.now() / 1000) - (job.started || Date.now() / 1000)) | 0; return `${(t / 60) | 0}:${String(t % 60).padStart(2, "0")}`; };
// "Image 3 of 8 ready", "step 18/30" -> "3 / 8"; reading the model from disk -> "Loading"
const step = (job) => /GB/.test(job.stage || "") ? "Loading" : (/(\d+)\s*(?:of|\/)\s*(\d+)/.exec(job.stage || "") || []).slice(1).join(" / ") || job.stage || "Starting";

// Sidebar footer: the job card (what runs, its step and time, how many wait ›) over a 2×2 of mini gauges. Built once
// and updated in place every second, so keyboard focus and a click in progress survive the ticks.
const ARC = 69.1; // length of the gauge's half circle (r 22)
const mm = (() => {
  const title = h("b"), time = h("span", { class: "mm-time" }), fill = h("i"), model = h("span", { class: "mm-model" });
  const top = h("a", { class: "mm-top" }, title);
  const row = h("div", { class: "mm-row" }, top, time);
  const bar = h("div", { class: "bar" }, fill);
  const waiting = h("button", { class: "mm-waiting", onclick: () => openQueue() });
  const free = h("a", { class: "mm-free", href: "#monitor", hidden: true }, "Free memory ›");
  const need = h("p", { class: "mm-need", hidden: true });
  const foot = h("div", { class: "mm-foot" }, model, waiting, free);
  const card = h("div", { class: "mm-card" }, row, need, bar, foot);
  const gauge = (name) => {
    const el = h("a", { class: "g", href: "#monitor" });
    el.innerHTML = `<svg viewBox="0 0 54 30" aria-hidden="true"><path d="M5 27a22 22 0 0 1 44 0" class="track"/><path d="M5 27a22 22 0 0 1 44 0" class="fill" stroke-dasharray="0 80"/></svg><b></b><span>${name}</span>`;
    return el;
  };
  const g = { gpu: gauge("GPU"), vram: gauge("GPU mem"), ram: gauge("RAM"), cpu: gauge("CPU") };
  const defs = h("span", { class: "mm-defs", html: '<svg width="0" height="0" aria-hidden="true"><defs><linearGradient id="mm-grad" x1="0" x2="1"><stop offset="0" stop-color="#8b5cf6"/><stop offset=".6" stop-color="#ec4899"/><stop offset="1" stop-color="#f5a65b"/></linearGradient></defs></svg>' });
  const dlTitle = h("b"), dlPct = h("span", { class: "mm-time" }), dlFill = h("i"), dlLeft = h("span", { class: "mm-model" });
  const dl = h("div", { class: "mm-card mm-dl", hidden: true },
    h("div", { class: "mm-row" }, dlTitle, dlPct), h("div", { class: "bar" }, dlFill),
    h("div", { class: "mm-foot" }, dlLeft, h("a", { class: "mm-free", href: "#models" }, "Models ›")));
  document.getElementById("mini-monitor").replaceChildren(defs, dl, card, h("div", { class: "gauges" }, Object.values(g)));
  return { dl, dlTitle, dlPct, dlFill, dlLeft, title, time, fill, model, top, row, bar, foot, waiting, card, g, free, need };
})();

function setGauge(el, frac, value, label) {
  el.querySelector(".fill").setAttribute("stroke-dasharray", `${(Math.max(0, Math.min(1, frac)) * ARC).toFixed(1)} 80`);
  el.querySelector("b").textContent = value;
  el.querySelector("span").textContent = label;
  el.title = el.ariaLabel = `${label.split(" · ")[0]} ${value}${label.includes("·") ? ` ${label.split(" · ")[1]} GB` : ""} · open Monitor`; // "GPU mem 77 GB of 240 GB"
}

function miniMonitor() {
  const s = state.system;
  const jobs = jobsOf();
  const running = jobs.filter((j) => j.state === "running").reverse();
  const waiting = jobs.filter((j) => j.state === "queued").length;
  const j = running.find(memWait) || running[0], mem = j && memWait(j);
  mm.card.classList.toggle("idle", !j);
  mm.card.classList.toggle("wait", !!mem); // amber while a job waits for memory, with the way to free it
  const [, needGb, freeGb] = (mem && /(\d+) GB needed, (\d+) GB free/.exec(j.stage)) || [];
  mm.need.hidden = !mem;
  mm.need.textContent = mem ? `Needs ${Math.max(1, needGb - freeGb || 0)} GB more memory` : "";
  mm.free.hidden = !mem;
  mm.title.textContent = mem ? `${label(j.kind)} · waiting` : j ? `${label(j.kind)} · ${step(j)}` : "Idle";
  mm.time.textContent = j ? clock(j) : waiting ? "" : "Queue empty";
  const home = j ? mm.foot : mm.row; // idle: "n waiting ›" moves up beside "Idle"
  if (mm.waiting.parentNode !== home) home.append(mm.waiting); // only on a change: moving it every tick would drop its focus
  mm.foot.hidden = !j;
  mm.top.href = j ? `#${screenOf(j.kind)}` : "#monitor";
  mm.top.title = j ? j.params.prompt || "" : "Open Monitor";
  mm.bar.hidden = !j || mem;
  mm.fill.style.width = j ? pct(j.progress) : "0";
  mm.model.textContent = j ? modelName(j.model) + (running.length > 1 ? ` · +${running.length - 1} running` : "") : "";
  mm.waiting.textContent = waiting ? `${waiting} waiting ›` : "Queue ›";
  mm.waiting.hidden = (!j && !waiting) || mem;
  mm.waiting.title = "Open the queue: reorder or stop jobs";
  if (!s) return;
  setGauge(mm.g.gpu, (s.gpu_util ?? 0) / 100, `${s.gpu_util ?? 0}%`, "GPU");
  setGauge(mm.g.vram, (s.gpu_mem_used ?? 0) / s.gpu_limit, `${gig(s.gpu_mem_used ?? 0)} GB`, `GPU mem · of ${gig(s.gpu_limit)}`); // "77 GB · of 240" (R4 #39)
  setGauge(mm.g.ram, s.ram_used / s.ram_total, `${gig(s.ram_used)} GB`, `RAM · of ${gig(s.ram_total)}`);
  setGauge(mm.g.cpu, (s.cpu_percent ?? 0) / 100, `${Math.round(s.cpu_percent ?? 0)}%`, "CPU");
}

// Model downloads on every screen: the sidebar card ("2 downloads · 47% · about 4 min left · Models ›") and a progress
// ring on Models, like the spinner a running job gets
function downloadCard() {
  const d = downloads(), nav = document.querySelector('nav a[data-view="models"]');
  mm.dl.hidden = !d;
  nav.classList.toggle("downloading", !!d?.n);
  if (!d) return;
  const p = Math.round(d.frac * 100);
  mm.dlTitle.textContent = d.n ? `${d.n} ${d.n === 1 ? "download" : "downloads"}` : `${d.paused} ${d.paused === 1 ? "download" : "downloads"} paused`;
  mm.dlPct.textContent = d.n ? `${p}%` : "";
  mm.dlFill.style.width = `${p}%`;
  mm.dlLeft.textContent = d.n ? d.left || "measuring speed…" : "resume in Models";
  nav.style.setProperty("--dl", `${p}%`);
  nav.setAttribute("aria-description", d.n ? `Downloading ${p}%` : "");
}

// The brand block's second line: where this copy runs
function brandLine() {
  document.getElementById("brandLine").textContent = setting("share_on_network") ? "On this Mac · shared" : "On this Mac";
}

// A dot on Settings when a new release is out, on Models when a model has news.
function badges() {
  const u = state.updates;
  const dot = (view, on, title) => {
    const a = document.querySelector(`nav a[data-view="${view}"]`);
    a.classList.toggle("has-news", !!on);
    a.title = on ? title : "";
  };
  dot("settings", u?.app?.available, `${brandName()} ${u?.app?.latest?.version} is available`);
  dot("models", u && (Object.keys(u.models?.models || {}).length || u.models?.new?.length), "Model updates available");
}

window.addEventListener("hashchange", route);
subscribe((w) => w === "updates" && badges());
subscribe((w) => w === "settings" && brandLine());
subscribe((w) => (w === "system" || w === "jobs") && miniMonitor());
subscribe((w) => w === "models" && downloadCard());
subscribe((w) => {
  if (w?.finished) onFinished(w.finished);
  if (w === "jobs" || w?.finished) activity();
});
// After a crash: what was running when the app last died (the log has the details). One strip above every screen (its own
// grid row in style.css), until dismissed; hidden while that job's own error card is on screen, which says it once.
const WHAT = { image: "an image", video: "a video", faceswap: "a face swap", upscale: "an upscale", remove_background: "a background removal", avatar: "an avatar" };
const crashEl = document.getElementById("crash");
let crashed = null; // the crashed jobs' ids while the note is up
async function crashNotice() {
  const c = await api.crash().catch(() => null);
  const el = crashEl;
  if (!c) return;
  const jobs = c.jobs.map((j) => `${WHAT[j.kind] || j.kind} (${[modelName(j.model_id) || j.model, j.fast && "Fast", j.size?.replace("x", "×")].filter(Boolean).join(", ")})`);
  const text = `${brandName()} quit unexpectedly last time${jobs.length ? ` while making ${jobs.join(" and ")}` : ""}. `;
  el.replaceChildren(icon("info"),
    h("p", { title: `${text}Your queue and results are safe.` }, text, h("span", { class: "muted" }, "Your queue and results are safe.")),
    button("secondary", "Show log", { compact: true, onClick: () => api.open("logs").catch((e) => toast(e.message, true)) }),
    button("quiet", "", { icon: "close", title: "Dismiss", compact: true, onClick: () => { crashed = null; el.hidden = true; api.dismissCrash(); } }));
  crashed = new Set(c.jobs.map((j) => j.id));
  crashShown();
  new MutationObserver(crashShown).observe(main, { childList: true, subtree: true }); // error cards come and go with each render
}
function crashShown() {
  const card = crashed && [...main.querySelectorAll(".err-card[data-job]")].some((e) => crashed.has(e.dataset.job));
  if (crashed && crashEl.hidden !== !!card) crashEl.hidden = !!card;
}

boot().then(() => {
  // App Store-restricted features switched off in brand/features.json disappear from the sidebar
  document.querySelector('nav a[data-view="faceswap"]').hidden = state.features?.face_swap === false;
  route(); badges(); crashNotice(); brandLine(); miniMonitor(); downloadCard();
});
