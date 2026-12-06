// Models screen. One list grouped by what each model unlocks, the models drive up top, and one clear next step per
// row (Install · size, Pause, Resume, Update, Open licence page). Licence, publisher, Show in Finder and Remove from
// Mac… live in each row's ⋯. With nothing installed it opens on a starter set instead.

import { api, brandName, jobsOf, state, subscribe } from "../store.js";
import { button, confirmSheet, fmt, friendlyError, gbs, icon, ICONS, kindLabel, moreMenu, pill, waitingIndex } from "../kit.js";
import { h, toast } from "../ui.js";
import { heldModel, jobDetail, jobTitle } from "./monitor.js";

const svg = (body) => `<svg viewBox="0 0 24 24" aria-hidden="true">${body}</svg>`;
const ICON = {
  refresh: svg('<path d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7"/>'),
  folder: svg('<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'),
  tools: svg('<path d="M6 4v16M12 4v16M18 4v16"/><circle cx="6" cy="9" r="2"/><circle cx="12" cy="15" r="2"/><circle cx="18" cy="8" r="2"/>'),
};
const GROUPS = [["Image", ICONS.image, ["image"]], ["Video", ICONS.video, ["video"]], ["Tools for your results", ICON.tools, ["upscale", "remove_background", "faceswap"]]];
// the screens each model makes work
const USED_BY = { "qwen-image-2.1": "Image, Avatars", "qwen-image-2.1-turbo": "Image", "ltx-2.5": "Video", "seedvr2-7b": "Upscale",
  birefnet: "Remove background", facefusion: "Face Swap, Avatars" };
const SCREENS = { image: "Image", video: "Video", faceswap: "Face Swap", avatars: "Avatars", gallery: "Gallery" };
// first run: the starter set (checked) and what each one is for
const ESSENTIALS = [["qwen-image-2.1-turbo", "Image · fast drafts, ready first", true], ["birefnet", "Remove background from any result", true],
  ["seedvr2-7b", "Upscale results ×2 or ×4", true], ["facefusion", "Face Swap and avatar likeness", false]];
const ALSO = { "qwen-image-2.1": "Best quality", "ltx-2.5": "Video with sound" };
const PICTURES = [["qwen-image-2.1", "Image"], ["birefnet", "Remove background"], ["seedvr2-7b", "Upscale ×4"], ["ltx-2.5", "Video"]];

const thumb = (id, cls = "mdl-thumb") => h("img", { class: cls, src: `assets/models/${id}.jpg`, alt: "", loading: "lazy" });
const openUrl = (url) => h("a", { href: url, target: "_blank", rel: "noopener" }).click();
const minutes = (bytes, bps) => { const m = bytes / bps / 60; return m < 1.5 ? "about a minute" : m < 90 ? `about ${Math.round(m)} min` : `about ${Math.round(m / 60)} h`; };

// Jobs that need a model: its own, or the image model an avatar step draws with
const usesModel = (j, id) => j.model === id || j.params?.image_model === id;
const active = (id) => [...state.jobs.values()].filter((j) => (j.state === "queued" || j.state === "running") && usesModel(j, id))
  .sort((a, b) => (a.state === "running" ? 0 : waitingIndex(a)) - (b.state === "running" ? 0 : waitingIndex(b))); // running, then Waiting #1, #2…
// "used 2 h ago", "used today", "used yesterday", "used 3 Dec", "never used"
function usedText(id) {
  const t = Math.max(0, ...[...state.jobs.values()].filter((j) => usesModel(j, id)).map((j) => j.finished || j.started || j.created));
  if (!t) return "never used";
  const s = Date.now() / 1000 - t, d = new Date(t * 1000), days = Math.round((new Date(new Date().toDateString()) - new Date(d.toDateString())) / 864e5);
  if (s < 60) return "used just now";
  if (s < 3600) return `used ${Math.round(s / 60)} min ago`;
  if (s < 12 * 3600 && days === 0) return `used ${Math.round(s / 3600)} h ago`;
  return days === 0 ? "used today" : days === 1 ? "used yesterday" : `used ${d.toLocaleDateString("en-GB", { day: "numeric", month: "short" })}`;
}
// The engine holding this model right now, with its memory (the model of the engine's latest job), else null
function inMemory(m) {
  const e = (state.system?.engines || []).find((x) => x.name === m.engine);
  return e && heldModel(e.name)?.model === m.id ? e : null;
}
const memGb = (b) => fmt.bytes(b, { memory: true }); // binary, as Monitor counts memory

// Download speed: measured from the progress polls (remembered for the next estimate), else a typical 40 MB/s
const speeds = new Map(); // model id -> {t, done, bps}
const typicalBps = () => Number(localStorage.getItem("models-bps")) || 40e6;
function measure(m) {
  const s = m.status, now = Date.now() / 1000, last = speeds.get(m.id);
  if (s.state !== "downloading" || !s.total) return speeds.delete(m.id), null;
  if (!last || s.done < last.done) return speeds.set(m.id, { t: now, done: s.done, bps: 0 }), null;
  if (now - last.t >= 1 && s.done > last.done) {
    const bps = (s.done - last.done) / (now - last.t);
    last.bps = last.bps ? last.bps * 0.7 + bps * 0.3 : bps;
    Object.assign(last, { t: now, done: s.done });
    localStorage.setItem("models-bps", String(Math.round(last.bps)));
  }
  return last.bps || null;
}

// ---- downloads you can follow from anywhere (the sidebar card, the Models ring, the "<Model> is ready" toast) ----
const batch = new Set(); // models downloading since the last time nothing downloaded: "Installing 3 · 40 of 49.9 GB"
const ready = new Map(); // model id -> when it landed while the app was open: "Ready" on its row for 10 min
const starterIds = new Set(); // picked in the first-run starter: "Ready · you came from the essentials"
const READY_FOR = 600;
const MAKE = { image: ["make images", "image"], video: ["make videos", "video"], faceswap: ["swap faces", "faceswap"],
  upscale: ["upscale results", "image"], remove_background: ["remove backgrounds", "image"] };
const SCREEN_NAME = { image: "Image", video: "Video", faceswap: "Face Swap" };
const CHECK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 5 5 9-10"/></svg>';
const going = () => state.models.filter((m) => m.status.state === "downloading");
const isReady = (m) => m.status.state === "installed" && Date.now() / 1000 - (ready.get(m.id) || 0) < READY_FOR;
let before = null; // model id -> its last state
subscribe((w) => {
  if (w !== "models") return;
  const was = before;
  before = new Map(state.models.map((m) => [m.id, m.status.state]));
  for (const m of state.models) if (m.status.state === "downloading") { measure(m); batch.add(m.id); } else speeds.delete(m.id);
  if (!was) return; // the first list after launch: nothing landed just now
  for (const m of state.models) {
    if (m.status.state !== "installed" || !["downloading", "paused"].includes(was.get(m.id))) continue;
    ready.set(m.id, Date.now() / 1000);
    const [what, screen] = MAKE[m.kind] || ["use it", "models"], others = going().length;
    toast(h("span", { class: "toast-model" }, h("span", { class: "toast-ok", html: CHECK }),
      h("span", {}, h("b", {}, `${m.name} is ready.`), " ", h("span", { class: "muted" }, `You can ${what} now${others > 1 ? "; the others keep downloading" : others ? "; the other one keeps downloading" : ""}.`))),
      false, SCREEN_NAME[screen] ? { label: `Open ${SCREEN_NAME[screen]}`, run: () => (location.hash = screen) } : null);
  }
  if (!state.models.some((m) => ["downloading", "paused"].includes(m.status.state))) batch.clear();
});

// The whole set in one line: what the sidebar card and the drive bar show. null when nothing downloads or waits paused.
export function downloads() {
  const now = going(), paused = state.models.filter((m) => m.status.state === "paused");
  if (!now.length && !paused.length) return null;
  const sum = (list, f) => list.reduce((a, m) => a + f(m), 0);
  const size = (m) => m.status.total || m.size_gb * 1e9;
  const set = state.models.filter((m) => batch.has(m.id) || m.status.state === "paused");
  const done = sum(now, (m) => m.status.done || 0), total = sum(now, size), bps = sum(now, (m) => speeds.get(m.id)?.bps || 0);
  return { n: now.length, paused: paused.length, frac: total ? done / total : 0, left: bps && total ? `${minutes(total - done, bps)} left` : "",
    setN: set.length, setDone: sum(set, (m) => (m.status.state === "installed" ? size(m) : m.status.done || 0)), setTotal: sum(set, size) };
}

// What failed, in words, with the way out
function downloadError(m) {
  const e = m.status.error || "";
  if (/^The drive is full/.test(e)) return { text: e, full: true };
  if (/timed? ?out|connect|network|resolve|offline|getaddrinfo|reset by peer/i.test(e)) return { text: "The connection dropped. Check the internet, then resume: finished files are kept." };
  return { text: friendlyError(e, { kind: m.kind }).reason || "The download stopped." };
}

// Any "Open Models" / "Install FaceFusion…" link on another screen: remember where it came from and which model it
// means (named in the link or its card, else the screen's missing one), so that row is ringed on arrival.
document.addEventListener("click", (e) => {
  const a = e.target.closest?.('a[href="#models"]');
  const screen = location.hash.slice(1);
  if (!a || screen === "models" || a.closest("nav")) return; // the sidebar is plain navigation, not "you came from"
  const text = `${a.textContent} ${a.closest(".card, .missing-model, label")?.textContent || ""}`;
  const kind = { faceswap: "faceswap", avatars: "faceswap", video: "video" }[screen] || "image";
  const m = state.models.find((x) => text.includes(x.name.split(" ")[0]) && x.status.state !== "installed")
    || state.models.find((x) => x.kind === kind && x.status.state !== "installed") || state.models.find((x) => text.includes(x.name.split(" ")[0]));
  if (m) sessionStorage.setItem("models-from", JSON.stringify({ screen, id: m.id }));
}, true);

export function modelsView() {
  const from = (() => { // arrived from "Open Models" on a screen that needs a model: that row is ringed
    try { return JSON.parse(sessionStorage.getItem("models-from") || "null"); } catch { return null; } finally { sessionStorage.removeItem("models-from"); }
  })();
  let disk = null, diskKey = "", checking = false, ringed = false;
  const checked = new Set(ESSENTIALS.filter((e) => e[2]).map((e) => e[0]));

  const checkNote = h("span", { class: "mdl-checked", role: "status" });
  const checkBtn = button("secondary", "Check for updates", { icon: ICON.refresh, onClick: async () => {
    checking = true; checkBtn.disabled = true; renderCheck();
    try { await api.checkUpdates(); } catch (e) { toast(e.message, true); }
    checking = false; checkBtn.disabled = false; renderCheck();
  } });
  const sub = h("p", { class: "sub mdl-sub" });
  const body = h("div", { class: "mdl-body" });

  function renderCheck() {
    const u = state.updates?.models;
    if (checking) return (checkNote.textContent = "Checking…");
    if (!u?.checked) return (checkNote.textContent = "");
    const n = Object.keys(u.models || {}).length, news = u.new?.length || 0;
    const found = n ? `${n} ${n === 1 ? "update" : "updates"} ready` : news ? `${news} new from publishers` : u.errors?.length ? "couldn't reach every publisher" : "all up to date";
    checkNote.textContent = `Checked ${fmt.date(u.checked)} · ${found}`;
  }

  const installed = () => state.models.filter((m) => m.status.state === "installed");
  const firstRun = () => state.models.length && state.models.every((m) => m.status.state === "available");

  async function refreshDisk() {
    try { disk = await api.modelsDisk(); } catch { return; }
    render();
  }

  // ---- the drive: what the models take, what is left -----------------------------------------------------------
  function diskBar() {
    diskShown = diskKey$();
    const inst = installed(), used = inst.reduce((a, m) => a + m.size_gb * 1e9, 0), dl = downloads();
    const fetched = state.models.filter((m) => ["downloading", "paused"].includes(m.status.state)).reduce((a, m) => a + (m.status.done || 0), 0);
    const all = disk ? used + fetched + disk.free : 0; // empty until the drive is known: never a "full" bar on first paint
    return h("section", { class: "mdl-disk", "aria-label": "On this Mac" },
      h("b", {}, "On this Mac"),
      h("span", { class: "mdl-muted" }, dl ? (dl.n ? `Installing ${dl.setN} · ${gbs(dl.setDone)} of ${gbs(dl.setTotal)} GB${dl.left ? ` · ${dl.left}` : ""}` : `${dl.paused} paused · ${inst.length} installed`) : `${inst.length} installed · ${gbs(used)} GB`),
      h("div", { class: "bar mdl-diskbar", role: "img", "aria-label": disk ? `Models use ${gbs(used)} GB, ${gbs(disk.free)} GB free` : "Models drive" },
        h("i", { style: `width:${all ? (used / all) * 100 : 0}%` }), fetched > 0 && all > 0 && h("i", { class: "going", style: `width:${(fetched / all) * 100}%` })),
      h("span", { class: "mdl-muted" }, disk ? `Models folder · ${disk.volume} · ${gbs(disk.free)} GB free` : ""),
      dl?.n ? button("secondary", "Pause all", { compact: true, title: "Pause every download; Resume goes on where it stopped",
        onClick: () => Promise.all(going().filter((x) => x.repo).map((x) => api.pauseModel(x.id))).then(() => api.models()).catch((e) => toast(e.message, true)) })
        : button("secondary", "Show in Finder", { icon: ICON.folder, compact: true, title: "Open the models folder", onClick: () => api.open("models").catch((e) => toast(e.message, true)) }));
  }

  // ---- one row per model ----------------------------------------------------------------------------------------
  function row(m) {
    const s = m.status, st = s.state, update = st === "installed" && m.update, mem = st === "installed" && inMemory(m);
    const size = `${gbs(m.size_gb * 1e9)} GB`;
    const run = (p) => p.then(() => api.models()).catch((e) => toast(e.message, true));
    const install = () => run(api.install(m.id));
    let status, detail, bar = null, acts = [], sizeText = size;
    const frac = s.total ? Math.min(1, s.done / s.total) : 0;
    const doneOf = s.total ? `${gbs(s.done)} of ${gbs(s.total)} GB` : "";

    if (st === "downloading") {
      const bps = speeds.get(m.id)?.bps;
      status = pill("downloading", { tone: "warn", label: s.total ? `Downloading ${Math.round(frac * 100)}%` : "Preparing…" });
      bar = h("div", { class: "bar mdl-progress", role: "progressbar", "aria-label": `${m.name} download`, "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round(frac * 100) }, h("i", { style: `width:${frac * 100}%` }));
      detail = s.stage || [doneOf, bps && `${(bps / 1e6).toFixed(0)} MB/s`, bps && s.total && `${minutes(s.total - s.done, bps)} left`].filter(Boolean).join(" · ");
      if (m.repo) acts = [button("secondary", "Pause", { onClick: () => run(api.pauseModel(m.id)) }),
        button("quiet", "Cancel download", { onClick: () => run(api.cancelModel(m.id)) })];
    } else if (st === "paused") {
      status = pill("paused", { tone: "neutral", label: s.total ? `Paused ${Math.round(frac * 100)}%` : "Paused" });
      bar = h("div", { class: "bar mdl-progress paused", "aria-hidden": "true" }, h("i", { style: `width:${frac * 100}%` }));
      detail = `${doneOf} downloaded · resume any time`;
      acts = [button("secondary", "Resume", { onClick: install }), button("quiet", "Cancel download", { onClick: () => run(api.cancelModel(m.id)) })];
    } else if (st === "gated") {
      status = pill("gated", { tone: "warn", label: "Needs access" });
      detail = h("span", { class: "mdl-steps" }, h("span", {}, "1 · Accept the licence on Hugging Face"), h("span", {}, "2 · Sign in once in Settings › Network"));
      acts = [button("secondary", "Open licence page ↗", { onClick: () => openUrl(m.license_url) }), h("a", { class: "bt bt-secondary", href: "#settings" }, "Sign in…")];
    } else if (st === "error") {
      const err = downloadError(m);
      status = pill("error", { tone: "err", label: "Download stopped" });
      detail = h("span", { class: "mdl-err" }, err.text);
      acts = [button("secondary", "Resume", { onClick: install }), err.full && h("a", { class: "bt bt-quiet", href: "#settings" }, "Change folder…")];
    } else if (update) {
      status = pill("update", { tone: "ok", label: "Update ready" });
      detail = h("span", {}, "The publisher updated these weights · ", h("a", { class: "mdl-link", href: update.url, target: "_blank", rel: "noopener" }, "What changed ↗"));
      acts = [button("secondary", "Update", { onClick: install }), button("quiet", "Later", { onClick: () => run(api.laterModel(m.id)) })];
    } else if (st === "installed" && isReady(m)) { // landed a moment ago: say so, with the screen it unlocks
      const screen = (MAKE[m.kind] || [])[1];
      status = pill("ready", { tone: "ok", label: "Ready" });
      detail = starterIds.has(m.id) ? "Ready · you came from the essentials" : m.description;
      if (SCREEN_NAME[screen]) acts = [button("secondary", `Open ${SCREEN_NAME[screen]}`, { compact: true, onClick: () => (location.hash = screen) })];
    } else if (st === "installed") { // the normal state: no word, only what needs a look (in memory)
      status = mem ? pill("memory", { tone: "run", label: `In memory · ${memGb(mem.memory || 0)}` }) : "";
      detail = m.description;
      if (from?.id === m.id) {
        const last = jobsOf().find((j) => j.model === m.id);
        const when = last && `last used ${fmt.date(last.created).replace(/^(Today|Yesterday)/, (d) => d.toLowerCase())}`;
        detail = [`You came from ${SCREENS[from.screen] || from.screen}`, "ready", when].filter(Boolean).join(" · ");
      }
    } else { // available
      status = pill("available", { tone: "off", label: "Not installed" });
      const need = m.size_gb * 1e9;
      detail = [from?.id === m.id ? `You came from ${SCREENS[from.screen] || from.screen}` : m.description.replace(/\.$/, ""), `${minutes(need, typicalBps())} to download`, disk && `${gbs(Math.max(0, disk.free - need))} GB free after`].filter(Boolean).join(" · ");
      acts = [button("secondary", `Install · ${size}`, { icon: "download", onClick: install })];
    }

    const more = moreMenu(() => [
      mem && { label: "Unload from memory", kbd: mem.memory ? `frees ${memGb(mem.memory)}` : "", run: () => api.unloadEngine(mem.name).then(() => toast(`${m.name} unloaded from memory`)).catch((e) => toast(`Couldn't unload ${m.name}: ${e.message}`, true)) },
      (st === "gated" || st === "error") && { label: "Try again", run: install },
      { label: "Show in Finder", run: () => api.revealModel(m.id).catch((e) => toast(e.message, true)) },
      m.license_url && { label: "Licence ↗", run: () => openUrl(m.license_url) },
      { label: "Publisher page ↗", run: () => openUrl(m.repo ? `https://huggingface.co/${m.repo.split("/")[0]}` : "https://github.com/facefusion") },
      st === "installed" && "-",
      st === "installed" && { label: "Remove from Mac…", kbd: size, danger: true, run: () => removeModel(m) },
    ].filter(Boolean), { compact: true, label: `More for ${m.name}` });

    const el = h("div", { class: `mdl-row${from?.id === m.id ? " sel" : ""}`, "data-id": m.id, role: "listitem", "aria-label": m.name },
      thumb(m.id),
      h("div", { class: "mdl-main" }, h("h3", {}, m.name), bar, h("p", {}, detail)),
      h("span", { class: "mdl-uses" }, h("b", {}, USED_BY[m.id] || kindLabel(m.kind)), st === "installed" && h("span", {}, isReady(m) ? "just installed" : usedText(m.id))),
      h("span", { class: "mdl-size" }, sizeText),
      h("span", { class: "mdl-state" }, status),
      h("div", { class: "mdl-acts" }, acts.filter(Boolean), more));
    el.addEventListener("contextmenu", (e) => { e.preventDefault(); more.openAt(e.clientX, e.clientY); });
    return el;
  }

  async function removeModel(m) {
    const size = `${gbs(m.size_gb * 1e9)} GB`;
    const jobs = active(m.id); // waiting or running jobs that need it: named and stopped on purpose, not left to fail later
    const n = jobs.length, them = n === 1 ? "It" : "They";
    const extra = n > 0 && [
      h("p", { class: "mdl-sheet-jobs-head" }, h("b", {}, `${n} ${n === 1 ? "job uses" : "jobs use"} it.`), ` ${them} will be stopped.`),
      h("ul", { class: "mdl-sheet-jobs" }, jobs.map((j) => h("li", {}, h("span", {}, [jobTitle(j), jobDetail(j)].filter(Boolean).join(" · ")),
        h("span", { class: "mdl-muted" }, j.state === "running" ? "Running" : `Waiting #${waitingIndex(j)}`))))];
    const ok = await confirmSheet({ title: `Remove ${m.name} from this Mac?`, ok: n ? `Remove and stop ${n} ${n === 1 ? "job" : "jobs"}` : "Remove from Mac", extra,
      text: `This deletes its ${size} of weights. ${(USED_BY[m.id] || kindLabel(m.kind)).replace(", ", " and ")} will need it installed again, a ${size} download. Your results stay.` });
    if (!ok) return;
    try {
      if (n) {
        await Promise.all(jobs.map((j) => api.cancel(j.id).catch(() => {})));
        for (let t = 0; t < 40 && active(m.id).length; t++) await new Promise((r) => setTimeout(r, 250)); // a running one stops at its next step
      }
      const r = await api.removeModel(m.id);
      toast(`${m.name} removed${r.freed >= 1e7 ? ` · ${gbs(r.freed)} GB freed` : ""}${n ? ` · ${n} ${n === 1 ? "job" : "jobs"} stopped` : ""}`);
      refreshDisk();
    } catch (e) { toast(e.message, true); }
  }

  // ---- first run: one decision, one primary button --------------------------------------------------------------
  function starter() {
    const byId = Object.fromEntries(state.models.map((m) => [m.id, m]));
    const pick = ESSENTIALS.filter(([id]) => byId[id]);
    const total = () => pick.filter(([id]) => checked.has(id)).reduce((a, [id]) => a + byId[id].size_gb * 1e9, 0);
    const go = button("primary", "Install", { icon: "download", onClick: async () => {
      go.disabled = true;
      for (const [id] of pick.filter(([i]) => checked.has(i))) {
        starterIds.add(id);
        try { await api.install(id); } catch (e) { toast(e.message, true); break; }
      }
      go.disabled = false;
    } });
    const label = go.lastChild;
    const note = h("span", { class: "mdl-muted" });
    const sum = () => {
      const n = pick.filter(([id]) => checked.has(id)).length, t = total();
      label.textContent = n ? `Install ${n} ${n === 1 ? "model" : "models"} · ${gbs(t)} GB` : "Pick a model to install";
      go.disabled = !n;
      note.textContent = n ? [minutes(t, typicalBps()).replace(/^a/, "A"), disk && `${gbs(Math.max(0, disk.free - t))} GB free after`].filter(Boolean).join(" · ") : "";
    };
    const opts = pick.map(([id, meta]) => {
      const m = byId[id];
      const box = h("input", { type: "checkbox", checked: checked.has(id), "aria-describedby": `mdl-opt-${id}`,
        onchange: () => { box.checked ? checked.add(id) : checked.delete(id); opt.classList.toggle("on", box.checked); sum(); } });
      const opt = h("label", { class: `mdl-opt${checked.has(id) ? " on" : ""}` }, box,
        h("span", { class: "mdl-opt-text" }, h("b", {}, m.name), h("small", { id: `mdl-opt-${id}` }, meta)),
        h("span", { class: "mdl-size" }, `${gbs(m.size_gb * 1e9)} GB`));
      return opt;
    });
    sum();
    const ram = state.system?.ram_total;
    const mac = [ram && `${Math.round(ram / 2 ** 30)} GB memory`, disk && `${gbs(disk.free)} GB free`].filter(Boolean).join(", ");
    const also = state.models.filter((m) => ALSO[m.id]);
    return [
      h("section", { class: "mdl-start", "aria-labelledby": "mdl-start-title" },
        h("div", { class: "mdl-start-text" },
          h("h2", { id: "mdl-start-title" }, "Start with the essentials"),
          h("p", { class: "mdl-muted" }, `Picked for this Mac${mac ? ` (${mac})` : ""}. Downloads run in the background; you can start making images as soon as the first one lands.`),
          h("div", { class: "mdl-opts", role: "group", "aria-label": "Starter models" }, opts),
          h("div", { class: "mdl-go" }, go, note)),
        h("div", { class: "mdl-pics", "aria-hidden": "true" }, PICTURES.map(([id, cap]) => h("figure", {}, thumb(id, ""), h("figcaption", {}, cap))))),
      also.length > 0 && h("h2", { class: "mdl-lbl" }, "Also available"),
      also.length > 0 && h("div", { class: "mdl-also" }, also.map((m) => h("div", { class: "mdl-also-card" }, thumb(m.id),
        h("div", { class: "mdl-main" }, h("h3", {}, m.name), h("p", {}, ALSO[m.id])),
        button("secondary", `Install · ${gbs(m.size_gb * 1e9)} GB`, { onClick: () => api.install(m.id).catch((e) => toast(e.message, true)) })))),
    ];
  }

  // ---- news: models that came out after this version -------------------------------------------------------------
  function news() {
    const items = state.updates?.models?.new || [];
    if (!items.length) return null;
    return h("section", { class: "mdl-grp", "aria-label": "New from publishers" },
      h("h2", { class: "mdl-lbl" }, "New from publishers"),
      h("div", { class: "mdl-news" },
        h("p", { class: "mdl-muted" }, `These came out after this version of ${brandName()}. They need engine support before they can run here; an app update will add them.`),
        items.map((n) => h("div", { class: "engine-row" }, h("a", { class: "mdl-link", href: n.url, target: "_blank", rel: "noopener" }, `${n.repo} ↗`), h("span", {}, n.version || (n.created || "").slice(0, 10))))));
  }

  // ---- render ---------------------------------------------------------------------------------------------------
  let shown = "";
  const rows = new Map(); // model id -> {key, el}
  let diskShown = "";
  const diskKey$ = () => JSON.stringify([disk?.free, state.models.map((m) => [m.status.state, Math.round((m.status.done || 0) / 1e8)]), downloads()?.left]);
  function render() {
    const key = state.models.map((m) => m.status.state).join();
    if (key !== diskKey) { diskKey = key; if (disk) refreshDisk(); } // a model landed or left: the drive changed
    const first = firstRun();
    sub.textContent = first ? "Nothing installed yet. Everything runs offline once installed." : "Everything runs offline once installed. Install only what you use.";
    // keep keyboard focus across the progress polls: put it back on the same control after the rows are rebuilt
    const active = document.activeElement, row$ = active?.closest?.(".mdl-row"), at = row$ && [...row$.querySelectorAll("button, a")].indexOf(active);
    let paused = false;
    if (first) { // rebuilt only when what it says changes: the checkboxes keep their state and focus
      const k = `first:${Math.round(state.system?.ram_total / 2 ** 30) || ""}:${disk ? Math.round(disk.free / 1e9) : ""}`;
      if (shown !== k) body.replaceChildren(...starter().filter(Boolean));
      shown = k;
      return;
    }
    // The list's layout is rebuilt only when it changes; otherwise only the rows (and the drive) whose content changed are
    // swapped, so an open ⋯ menu keeps its button and a progress tick leaves the other rows alone.
    const rowKey = (m) => JSON.stringify([m.status, m.update, disk?.free, m.status.state === "downloading" && speeds.get(m.id)?.bps,
      m.status.state === "installed" && [inMemory(m)?.memory, usedText(m.id), isReady(m)]]);
    const news$ = news();
    const layout = `list:${state.models.map((m) => m.id).join()}:${news$?.textContent || ""}`;
    if (shown !== layout) {
      shown = layout;
      rows.clear();
      body.replaceChildren(diskBar(),
        ...GROUPS.map(([label, ic, kinds]) => {
          const list = state.models.filter((m) => kinds.includes(m.kind));
          return list.length > 0 && h("section", { class: "mdl-grp", "aria-label": label },
            h("h2", { class: "mdl-lbl" }, icon(ic), label),
            h("div", { class: "mdl-list", role: "list" }, list.map((m) => { const el = row(m); rows.set(m.id, { key: rowKey(m), el }); return el; })));
        }).filter(Boolean), news$ || "");
    } else {
      const dk = diskKey$();
      if (dk !== diskShown) {
        const had = active?.closest?.(".mdl-disk");
        body.querySelector(".mdl-disk")?.replaceWith(diskBar());
        paused = had && active.textContent === "Pause all" && body.querySelector(".mdl-disk button")?.textContent !== "Pause all";
        if (had && !paused) body.querySelector(".mdl-disk button")?.focus();
      }
      for (const m of state.models) {
        const old = rows.get(m.id), key = rowKey(m);
        if (!old || old.key === key) continue;
        if (old.el.querySelector('[aria-expanded="true"]')) continue; // its ⋯ menu is open: update after it closes
        const el = row(m);
        old.el.replaceWith(el);
        rows.set(m.id, { key: rowKey(m), el });
      }
    }
    if (paused) ([...body.querySelectorAll(".mdl-row button")].find((b) => b.textContent === "Resume") || body.querySelector(".mdl-disk button"))?.focus(); // after Pause all: a Resume, not Show in Finder
    if (row$ && !row$.isConnected) { // the row now has fewer controls (Remove, Cancel): focus its last one, the ⋯
      const ctl = body.querySelector(`.mdl-row[data-id="${row$.dataset.id}"]`)?.querySelectorAll("button, a") || [];
      (ctl[at] || ctl[ctl.length - 1])?.focus();
    }
    requestAnimationFrame(() => { // the actions column is as wide as the widest row's buttons, no wider (all rows line up)
      const w = Math.max(28, ...[...body.querySelectorAll(".mdl-row .mdl-acts")].map((a) => a.offsetWidth));
      body.style.setProperty("--mdl-acts", `${Math.ceil(w)}px`);
    });
    if (from && !ringed) { ringed = true; body.querySelector(".mdl-row.sel")?.scrollIntoView({ block: "center" }); }
  }

  const off = subscribe((w) => {
    if (w === "models" || w === "updates" || w === "system" || w === "jobs") render(); // system, jobs: In memory and "used 2 h ago"
    if (w === "updates") renderCheck();
  });
  const tick = setInterval(() => { renderCheck(); if (state.models.some((m) => m.status.state === "downloading")) refreshDisk(); }, 15000);
  render();
  renderCheck();
  refreshDisk();
  const root = h("div", { class: "page mdl-page" },
    h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Models"), sub), h("div", { class: "mdl-head-acts" }, checkNote, checkBtn)),
    body);
  root.cleanup = () => { off(); clearInterval(tick); };
  return root;
}
