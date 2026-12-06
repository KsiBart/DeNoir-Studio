// Gallery (the ux2 boards 5-*): calm tiles with one ⋯ menu (also on right-click) and a macOS toolbar: kind as a
// segmented control, Favourites as a toggle, the model as a popup that lights up when it filters, search with ⌘F.

import { api, avatarOf, jobsOf, screenOf, state, subscribe, teamOf } from "../store.js";
import { button, contextMenu, emptyState, fmt, friendlyError, jobTime, kindLabel, modelName, moreMenu, openMenu, rovingFocus, statusText } from "../kit.js";
import { downloadButton, h, isVideo, lightbox, media, mediaUrl, toast } from "../ui.js";
import { openCompare } from "./compare.js";
import { lightboxActions, nth, openInStudio, plainPrompt, useIn } from "./studio.js";

const svg = (body, fill = false) => `<svg viewBox="0 0 24 24" aria-hidden="true"${fill ? ' class="f"' : ""}>${body}</svg>`;
const I = {
  heart: svg('<path d="M12 20s-7.5-4.6-7.5-10.2A4.3 4.3 0 0 1 12 7.1a4.3 4.3 0 0 1 7.5 2.7C19.5 15.4 12 20 12 20z"/>'),
  stack: svg('<rect x="3" y="7" width="13" height="13" rx="2"/><path d="M7 4h11a2 2 0 0 1 2 2v11"/>'),
  play: svg('<path d="M7 4.5v15l12.5-7.5z" fill="currentColor" stroke="none"/>'),
  swap: svg('<circle cx="8" cy="9" r="3"/><circle cx="16" cy="15" r="3"/><path d="M14 5h5v5M10 19H5v-5"/>'),
  person: svg('<circle cx="12" cy="8" r="3.5"/><path d="M5 20c1.2-3.6 3.8-5.5 7-5.5s5.8 1.9 7 5.5"/>'),
  edited: svg('<path d="m4 20 11-11M15 4v3M13.5 5.5h3M19 9v3M17.5 10.5h3"/>'),
  extended: svg('<rect x="7" y="7" width="10" height="10" rx="1"/><path d="M3 7V3h4M21 17v4h-4"/>'),
  upscaled: svg('<path d="M4 14v6h6M20 10V4h-6M4 20l6-6M20 4l-6 6"/>'),
  cutout: svg('<path d="M4 4h4M4 4v4M20 4h-4M20 4v4M4 20h4M4 20v-4M20 20h-4M20 20v-4"/><circle cx="12" cy="11" r="3"/>'),
  open: svg('<path d="M14 4h6v6M20 4l-8 8M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>'),
  zoom: svg('<circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5M11 8v6M8 11h6"/>'),
  reuse: svg('<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="2"/><path d="m21 16-5-5-9 9"/>'),
  video: svg('<rect x="3" y="6" width="13" height="12" rx="2"/><path d="m16 10 5-3v10l-5-3"/>'),
  compare: svg('<rect x="3" y="5" width="8" height="14" rx="1.5"/><rect x="13" y="5" width="8" height="14" rx="1.5"/>'),
  download: svg('<path d="M12 4v11m-5-5 5 5 5-5M5 20h14"/>'),
  finder: svg('<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'),
  copy: svg('<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>'),
  trash: svg('<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>'),
  grid: svg('<rect x="4" y="4" width="7" height="7" rx="1.5"/><rect x="13" y="4" width="7" height="7" rx="1.5"/><rect x="4" y="13" width="7" height="7" rx="1.5"/><rect x="13" y="13" width="7" height="7" rx="1.5"/>'),
  search: svg('<circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5"/>'),
  down: svg('<path d="m7 10 5 5 5-5"/>'),
  check: svg('<path d="m5 12.5 4.5 4.5L19 7.5"/>'),
  info: svg('<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.5h.01"/>'),
  x: svg('<path d="M7 7l10 10M17 7 7 17"/>'),
  select: svg('<circle cx="12" cy="12" r="9"/><path d="m8 12.5 2.8 2.8L16.5 9.5"/>'),
  none: svg(""), // keeps a menu's labels in line
};

const KINDS = { "": "All", image: "Images", video: "Videos", faceswap: "Face swaps" };
const SCREENS = { image: "Image", video: "Video", faceswap: "Face Swap", avatars: "Avatars" };

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// "Today", "Yesterday", "Tuesday, 2 December" (with the year when it is not this year)
function dayLabel(time) {
  const d = new Date(time * 1000), midnight = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate());
  const ago = Math.round((midnight(new Date()) - midnight(d)) / 864e5);
  if (ago === 0) return "Today";
  if (ago === 1) return "Yesterday";
  return `${d.toLocaleDateString("en-GB", { weekday: "long" })}, ${d.toLocaleDateString("en-GB", { day: "numeric", month: "long", ...(d.getFullYear() !== new Date().getFullYear() && { year: "numeric" }) })}`;
}

const finished = (j) => (j.state === "done" || j.state === "cancelled") && j.outputs.length; // stopped early: keeps its images
const videoRun = (j) => isVideo(j.outputs[0] || "");
const noun = (j, n = j.outputs.length) => plural(n, videoRun(j) ? "video" : "image");
const pillEl = (cls, ic, text) => h("span", { class: `g-pill ${cls}` }, ic && h("span", { style: "display:contents", html: ic }), text);

// One icon + a plain word for how a result was made; avatars by name, never a likeness score
function badgeOf(j) {
  const p = j.params, team = teamOf(p);
  if (team.length) return pillEl("", I.person, team.map((id) => avatarOf(id)?.name || "Avatar").join(", "));
  if (j.kind === "faceswap") return pillEl("", I.swap, "Face swap");
  if (j.kind === "upscale") return pillEl("", I.upscaled, `Upscaled ×${p.scale_used || p.scale}`);
  if (j.kind === "remove_background") return pillEl("", I.cutout, "No background");
  if (p.edit_image) return pillEl("", I.edited, "Edited");
  if (p.extend) return pillEl("", I.extended, "Extended");
  return null;
}

const oops = (e) => toast(friendlyError(e).reason, true); // plain words, never "no such job"

// Saves a run (every file of it) the way the Download buttons do: Downloads first in the app, a plain download in a browser.
const download = (j) => downloadButton(j, { index: j.outputs.length > 1 ? null : 0 }).click();

async function trashRun(j) {
  const n = j.outputs.length;
  try {
    const undo = await api.trash(j.id, j.outputs.map((_, i) => i));
    toast(`Moved ${n > 1 ? noun(j) : videoRun(j) ? "the video" : "the image"} to the Trash`, false,
      { label: "Undo", run: () => api.untrash(j.id, undo).catch(oops) });
  } catch (e) { oops(e); }
}

const copyPrompt = (j) => navigator.clipboard.writeText(plainPrompt(j.params)).then(() => toast("Prompt copied"), oops);
const favourite = (j, on = !j.params.favourite) => api.favourite(j.id, on).catch(oops);
const reveal = (j) => api.reveal(j.id).catch(oops);
const handoff = (kind, j, index = 0) => useIn(kind, j, index).catch(oops);

// "Open in Image": the one name for opening a result on its own screen with its prompt and settings (rule R2 "One name
// per action"; "Reuse settings" is only said on the screen that made it)
export const openLabel = (j) => `Open in ${SCREENS[screenOf(j.kind)] || kindLabel(j.kind)}`;

// The ⋯ menu of a tile (and its right-click menu), the one action model of every result (R4 #8): Open large first, then
// Open in and the hand-offs, then Favourite, Download, Show in Finder, and Move to Trash last, red, with Undo
function tileMenu(j, { look } = {}) {
  const n = j.outputs.length, video = videoRun(j), swap = state.features?.face_swap !== false && screenOf(j.kind) !== "faceswap";
  return () => [
    look && { label: "Open large", kbd: "Space", icon: I.zoom, run: look },
    "-",
    { label: openLabel(j), kbd: "↩", icon: I.open, title: "Open it on its screen with its prompt and settings", run: () => openInStudio(j, 0) },
    !video && { label: "Edit in Image…", icon: "edit", run: () => handoff("edit", j) },
    !video && j.kind !== "faceswap" && { label: "Refine in Image", icon: "refine", run: () => handoff("image", j) },
    !video && { label: "Animate in Video", icon: "animate", run: () => handoff("video", j) },
    swap && { label: "Use in Face Swap", icon: I.swap, run: () => handoff("faceswap", j) },
    n > 1 && !video && { label: `Compare the ${n} images`, kbd: "⌘K", icon: I.compare, run: () => openCompare(j) },
    "-",
    { label: j.params.favourite ? "Remove from Favourites" : "Add to Favourites", kbd: "⌘L", icon: I.heart, run: () => favourite(j) },
    { label: "Download", kbd: "⌘S", icon: I.download, run: () => download(j) },
    { label: "Show in Finder", icon: I.finder, run: () => reveal(j) },
    j.params.prompt && { label: "Copy prompt", kbd: "⇧⌘C", icon: I.copy, run: () => copyPrompt(j) },
    "-",
    { label: n > 1 ? `Move ${noun(j)} to Trash` : "Move to Trash", kbd: "⌘⌫", icon: I.trash, danger: true, run: () => trashRun(j) },
  ];
}

// Avatars' "Used in 5 pictures": the Gallery filtered to what was made with that avatar (a token, like the other filters)
let personNext = "";
export function showPersonInGallery(id) { personNext = id; location.hash = "gallery"; }

export function galleryView() {
  let kind = "", fav = false, query = "", model = "", person = personNext;
  personNext = "";
  let big = localStorage.getItem("gallery.big") === "1", info = localStorage.getItem("gallery.info") === "1";
  const groups = h("div", { class: "g-days" });

  // ---- toolbar ----
  const seg = h("div", { class: "seg g-seg", role: "group", "aria-label": "Show" }, Object.entries(KINDS).map(([k, label]) =>
    h("button", { type: "button", class: k === kind ? "on" : "", "aria-pressed": String(k === kind), "data-kind": k, onclick: () => setKind(k) }, label)));
  const favBtn = h("button", { type: "button", class: "g-tbtn g-fav", "aria-pressed": "false", onclick: () => { fav = !fav; render(); } },
    h("span", { style: "display:contents", html: I.heart }), "Favourites");
  const modelBtn = h("button", { type: "button", class: "g-tbtn", "aria-haspopup": "menu", "aria-expanded": "false", onclick: () => {
    const used = [...new Set(jobsOf("").filter(finished).map((j) => j.model))];
    openMenu(modelBtn, [{ label: "All models", icon: model ? I.none : I.check, run: () => { model = ""; render(); } }, "-",
      ...used.map((id) => ({ label: modelName(id), icon: id === model ? I.check : I.none, run: () => { model = id; render(); } }))]);
  } });
  const sizeBtn = h("button", { type: "button", class: "g-tbtn g-lbl", title: "Larger tiles", "aria-label": "Larger tiles", "aria-pressed": String(big), html: `${I.grid}<span>Larger tiles</span>`,
    onclick: () => { big = !big; localStorage.setItem("gallery.big", big ? "1" : "0"); sizeBtn.setAttribute("aria-pressed", String(big)); root.classList.toggle("g-big", big); } });
  const search = h("input", { type: "search", placeholder: "Search prompts", "aria-label": "Search prompts", "aria-keyshortcuts": "Meta+F",
    oninput: () => { query = search.value.trim(); render(); },
    onkeydown: (e) => { if (e.key === "Escape" && search.value) { e.stopPropagation(); search.value = ""; query = ""; render(); } } });
  const searchBox = h("label", { class: "g-search" }, h("span", { style: "display:contents", html: I.search }), search, h("kbd", { "aria-hidden": "true" }, "⌘F"));
  const setKind = (k) => { kind = k; render(); };
  search.addEventListener("blur", () => setTimeout(() => syncTokens())); // folded again: its chip shows the search is on
  const syncToolbar = () => {
    seg.querySelectorAll("button").forEach((b) => { b.classList.toggle("on", b.dataset.kind === kind); b.setAttribute("aria-pressed", String(b.dataset.kind === kind)); });
    favBtn.classList.toggle("act", fav);
    searchBox.classList.toggle("g-q", !!query); // shrunk to its icon, it still shows a search is on
    favBtn.setAttribute("aria-pressed", String(fav));
    modelBtn.classList.toggle("act", !!model);
    modelBtn.replaceChildren(`Model: ${model ? modelName(model) : "All"}`, h("span", { style: "display:contents", html: I.down }));
    modelBtn.setAttribute("aria-label", `Model: ${model ? modelName(model) : "All models"}`);
  };

  // ---- selection: click selects, double-click or ↩ opens, Space is Quick Look, arrows move (one tab stop) ----
  let current = null, at = 0; // the selected run, and which of its files Info shows
  let pointer = false;        // a focus that came from a click: the click selects
  const tiles = () => [...groups.querySelectorAll(".g-tile[data-id]")];
  const tileOf = (id) => groups.querySelector(`.g-tile[data-id="${id}"]`);
  // Several (⌘-click, ⇧-click, drag, "Select all in <day>", ⌘A): a floating bar acts on all of them
  let selecting = false, picked = new Set(), anchor = null;
  const isSel = (id) => (selecting ? picked.has(id) : id === current);
  const syncSel = () => {
    tiles().forEach((t) => { const on = isSel(t.dataset.id); t.classList.toggle("sel", on); t.setAttribute("aria-selected", String(on)); });
    syncBar();
  };
  const select = (id) => { if (current !== id) at = 0; current = id; anchor = id; syncSel(); renderInfo(); };
  const setSelecting = (on) => {
    if (selecting === on) return;
    selecting = on;
    if (on) picked = new Set(current && tileOf(current) ? [current] : []);
    else { if (picked.size) current = [...picked].at(-1); picked.clear(); }
    root.classList.toggle("g-selecting", on);
    groups.querySelectorAll(".g-grid").forEach((g) => g.setAttribute("aria-multiselectable", String(on)));
    syncToolbar();
    syncSel();
    renderInfo();
  };
  const pick = (id, e) => { // a click with the select keys, or any click while selecting
    if (!selecting) setSelecting(true);
    if (e?.shiftKey && anchor && tileOf(anchor)) {
      const all = tiles().map((t) => t.dataset.id), a = all.indexOf(anchor), b = all.indexOf(id);
      all.slice(Math.min(a, b), Math.max(a, b) + 1).forEach((x) => picked.add(x));
    } else { picked.has(id) ? picked.delete(id) : picked.add(id); anchor = id; }
    current = id;
    syncSel();
    renderInfo();
  };
  const pickAll = (ids) => { if (!selecting) setSelecting(true); ids.forEach((x) => picked.add(x)); syncSel(); };
  // focus moves into Quick Look, so Space or arrows there never reach the tile behind it (Space reopened it)
  // Quick Look walks the Gallery as filtered (G3): ← → the next result, ↑ ↓ a run's files; the tile it ends on is selected
  const shownJobs = () => tiles().map((t) => state.jobs.get(t.dataset.id)).filter((x) => x && finished(x));
  const look = (j, index = 0) => lightbox(j, { index, favourite: true, // lightbox() focuses its Close
    open: { label: openLabel, run: (x, i) => openInStudio(x, i) },
    walk: { list: shownJobs, label: (x) => dayLabel(x.created), onMove: (x) => { if (!selecting) select(x.id); }, focus: (x) => tileOf(x.id) } });
  groups.addEventListener("pointerdown", () => { pointer = true; setTimeout(() => (pointer = false)); });
  groups.addEventListener("focusin", (e) => { const id = e.target.dataset?.id; if (id && !pointer && !selecting && e.target.matches(".g-tile")) select(id); });
  // drag over empty space to pick tiles (a lasso)
  groups.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.target.closest(".g-cell, button, a")) return;
    e.preventDefault(); // no text selection while dragging
    const x0 = e.clientX, y0 = e.clientY, base = new Set(e.metaKey || e.shiftKey ? picked : []);
    let lasso = null;
    const move = (m) => {
      if (!lasso && Math.hypot(m.clientX - x0, m.clientY - y0) < 6) return;
      if (!lasso) { lasso = document.body.appendChild(h("div", { class: "g-lasso" })); if (!selecting) setSelecting(true); }
      const [l, r, t, b] = [Math.min(x0, m.clientX), Math.max(x0, m.clientX), Math.min(y0, m.clientY), Math.max(y0, m.clientY)];
      Object.assign(lasso.style, { left: `${l}px`, top: `${t}px`, width: `${r - l}px`, height: `${b - t}px` });
      picked = new Set(base);
      for (const el of tiles()) { const q = el.getBoundingClientRect(); if (q.left < r && q.right > l && q.top < b && q.bottom > t) picked.add(el.dataset.id); }
      syncSel();
    };
    const up = () => { lasso?.remove(); document.removeEventListener("pointermove", move); document.removeEventListener("pointerup", up); if (lasso) renderInfo(); };
    document.addEventListener("pointermove", move);
    document.addEventListener("pointerup", up);
  });

  // ---- tiles ----
  const tile = (j) => {
    const n = j.outputs.length, p = j.params, video = videoRun(j), length = p.duration ?? p.seconds;
    const more = moreMenu(tileMenu(j, { look: () => look(j) }), { compact: true });
    more.classList.add("g-more");
    more.tabIndex = -1; // the grid is one tab stop: ⇧F10 or the context-menu key opens this menu from the keyboard
    const fresh = (j.finished || 0) > seenAt;
    const el = h("div", { class: `g-tile${j.kind === "remove_background" ? " cutout" : ""}${isSel(j.id) ? " sel" : ""}${fresh ? " new" : ""}`, role: "option", "aria-selected": String(isSel(j.id)), "data-id": j.id,
      "aria-label": [fresh && "New", p.prompt || kindLabel(j.kind), n > 1 && noun(j), video && "video", p.favourite && "favourite"].filter(Boolean).join(", "),
      onclick: (e) => (selecting || e.metaKey || e.ctrlKey || e.shiftKey ? pick(j.id, e) : select(j.id)),
      ondblclick: () => !selecting && openInStudio(j, 0),
      oncontextmenu: () => !selecting && select(j.id),
      onkeydown: (e) => {
        if (e.target !== el) return;
        if (selecting && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); e.stopPropagation(); pick(j.id, e); }
        else if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); openInStudio(j, 0); }
        else if (e.key === " ") { e.preventDefault(); e.stopPropagation(); look(j); }
        else if (e.key === "ContextMenu" || (e.shiftKey && e.key === "F10")) { e.preventDefault(); const r = el.getBoundingClientRect(); more.openAt(r.left + 12, r.top + 36); }
      } },
      video  // the first frame (saved when the video finished; older ones get it on first view), never a black tile
        ? h("img", { src: `/api/jobs/${j.id}/poster`, loading: "lazy", alt: "", onerror: (e) => e.target.replaceWith(media(j.outputs[0])) })
        : media(j.outputs[0]),
      h("span", { class: "g-ck", "aria-hidden": "true", html: I.check }),
      fresh && h("span", { class: "g-newdot", "aria-hidden": "true" }, "New"),
      (n > 1 || p.favourite) && h("span", { class: "g-tl" }, n > 1 && pillEl("", I.stack, n), p.favourite && h("span", { class: "g-heart", title: "Favourite", html: I.heart })),
      h("span", { class: "g-bl" }, badgeOf(j)),
      video && h("span", { class: "g-br" }, pillEl("", I.play, length ? fmt.duration(length) : "Video")),
      h("span", { class: "g-cap", "aria-hidden": "true" }, h("b", {}, p.prompt || kindLabel(j.kind)), h("small", {}, [modelName(j.model), n > 1 && noun(j)].filter(Boolean).join(" · "))));
    contextMenu(el, more);
    more.addEventListener("focus", () => el.focus({ preventScroll: true })); // a closed menu hands focus back to its tile
    return h("div", { class: "g-cell", role: "none" }, el, more);
  };

  // ---- Info (⌘I): the prompt, settings and file, and what you can do with this run, all in words ----
  const pane = h("aside", { class: "g-info", "aria-label": "Info" });
  const infoBtn = h("button", { type: "button", class: "g-tbtn g-lbl", title: "Info (⌘I)", "aria-label": "Info", "aria-keyshortcuts": "Meta+I", html: `${I.info}<span>Info</span><kbd class="g-k" aria-hidden="true">⌘I</kbd>`, onclick: () => toggleInfo() });
  const toggleInfo = (on = !info) => {
    info = on;
    localStorage.setItem("gallery.info", info ? "1" : "0");
    root.classList.toggle("g-info-on", info);
    infoBtn.setAttribute("aria-pressed", String(info));
    paneKey = null;
    renderInfo();
  };
  let paneKey = null;
  const renderInfo = () => {
    const j = state.jobs.get(current);
    const key = info && j && finished(j) ? `${j.id}:${at}:${j.outputs.join()}:${!!j.params.favourite}:${j.params.duration}` : String(info);
    if (key === paneKey) return;
    paneKey = key;
    if (!info) return pane.replaceChildren();
    const head = h("div", { class: "g-info-head" }, h("h2", {}, "Info"), h("kbd", { class: "g-k", "aria-hidden": "true" }, "⌘I"));
    if (!j || !finished(j)) return pane.replaceChildren(head, h("p", { class: "g-info-none" }, "Select a picture or video to see its prompt, settings and files."));
    const n = j.outputs.length, i = Math.min(at, n - 1), p = j.params, out = j.outputs[i], video = isVideo(out);
    const length = p.duration ?? p.seconds, team = teamOf(p);
    const { change, make } = lightboxActions(j, i);
    const openBtn = button("primary", openLabel(j), { icon: I.open, cls: "g-open", onClick: () => openInStudio(j, i) });
    openBtn.append(h("small", {}, j.kind === "faceswap" ? "· faces and settings" : "· prompt and settings")); // a swap has no prompt
    const seed = typeof p.seed === "number" ? (p.extend ? p.seed : p.seed + nth(out)) : null; // file n of a run: the run's seed + n
    const files = h("dd", {}, `${n} ${(out.split(".").pop() || "").toUpperCase()}`);
    fileSizes(j).then((bytes) => { if (bytes) files.textContent = `${n} ${(out.split(".").pop() || "").toUpperCase()} · ${size(bytes)}`; });
    const row = (label, value) => value != null && value !== "" && value !== false && [h("dt", {}, label), h("dd", {}, value)];
    const link = (label, ic, run, kbd, danger) => h("button", { type: "button", class: `g-row${danger ? " danger" : ""}`, onclick: run },
      h("span", { style: "display:contents", html: ic }), h("span", {}, label), kbd && h("kbd", { class: "g-k" }, kbd));
    pane.replaceChildren(...[head, // native replaceChildren writes undefined/false as text: only nodes go in
      h("div", { class: "g-pv-wrap" },
        h("button", { type: "button", class: `g-pv${j.kind === "remove_background" ? " cutout" : ""}`, title: "Open large (Space)", "aria-label": "Open large", onclick: () => look(j, i) },
          video ? h("img", { src: `/api/jobs/${j.id}/poster?index=${i}`, alt: "" }) : media(out),
          n > 1 && pillEl("g-of", null, `${i + 1} of ${n}`)),
        n > 1 && h("div", { class: "g-dots" }, j.outputs.map((_, k) => h("button", { type: "button", "aria-label": `${video ? "Video" : "Image"} ${k + 1} of ${n}`, "aria-current": k === i ? "true" : null,
          onclick: () => { at = k; renderInfo(); pane.querySelectorAll(".g-dots button")[k]?.focus(); } }, h("i"))))),
      p.prompt && h("div", { class: "g-prompt" }, h("div", { class: "g-ptitle" }, h("span", {}, "Prompt"), h("button", { type: "button", class: "g-link", onclick: () => copyPrompt(j) }, "Copy")), h("p", {}, plainPrompt(p))),
      h("dl", { class: "g-meta" },
        row("Model", modelName(j.model)),
        row("People", team.length > 0 && team.map((id) => avatarOf(id)?.name || "Avatar").join(", ")),
        row("Size", p.width && p.height && `${p.width} × ${p.height}${n > 1 ? ` · ${noun(j)}` : ""}`),
        row(p.steps ? "Seed · steps" : "Seed", seed != null && [seed, p.steps].filter((x) => x != null).join(" · ")),
        row("Length", video && length && fmt.duration(length)),
        row("Made", [fmt.date(j.created), jobTime(j)].filter(Boolean).join(" · ")), // as Quick Look: "Today, 15:18 · 18 s"
        [h("dt", {}, "Files"), files]),
      // G4: one primary, then the same Change / Make groups as Quick Look, so the next step is one click from the grid
      h("div", { class: "g-acts" },
        openBtn),
      change.length > 0 && h("section", { class: "g-group" }, h("h3", { class: "g-ptitle" }, "Change this picture"), h("div", { class: "g-grid2" }, change)),
      make.length > 0 && h("section", { class: "g-group" }, h("h3", { class: "g-ptitle" }, "Make something new"), h("div", { class: "g-grid2" }, make)),
      h("div", { class: "g-rows" },
        n > 1 && !video && link(`Compare the ${n} images`, I.compare, () => openCompare(j), "⌘K"),
        link(p.favourite ? "Remove from Favourites" : "Add to Favourites", I.heart, () => favourite(j), "⌘L"),
        link("Download", I.download, () => download(j), "⌘S"),
        link("Show in Finder", I.finder, () => reveal(j)),
        link(n > 1 ? `Move ${noun(j)} to Trash` : "Move to Trash", I.trash, () => trashRun(j), "⌘⌫", true))].filter(Boolean));
  };

  // ---- the floating bar: words, not icons; Move to Trash set apart, red, and Undo in the toast ----
  const pickedJobs = () => [...picked].map((id) => state.jobs.get(id)).filter((j) => j && finished(j));
  const bulk = {
    fav: () => { const js = pickedJobs(), on = !js.every((j) => j.params.favourite); Promise.all(js.map((j) => api.favourite(j.id, on))).catch(oops); },
    download: async () => {
      const js = pickedJobs();
      if (!js.length) return;
      if (!state.settings?.can_save) return js.forEach(download); // a browser: plain downloads
      try {
        const { saved } = await post("/api/save", { ids: js.map((j) => j.id) });
        if (saved.length) toast(`Saved ${plural(saved.length, "file")} to ${saved[0].replace(/^\/Users\/[^/]+/, "~").replace(/\/[^/]+$/, "")}`);
      } catch (e) { oops(e); }
    },
    compare: () => { const [j, more] = pickedJobs(); if (j && !more && j.outputs.length > 1 && !videoRun(j)) openCompare(j); },
    trash: async () => {
      const js = pickedJobs(), undo = [];
      let failed = "";
      for (const j of js) {
        try { undo.push([j.id, await api.trash(j.id, j.outputs.map((_, i) => i))]); } catch (e) { failed = friendlyError(e).reason; break; }
      }
      picked.clear();
      syncSel();
      const back = { label: "Undo", run: () => Promise.all(undo.map(([id, u]) => api.untrash(id, u))).catch(oops) };
      if (undo.length) toast(`Moved ${plural(undo.length, "run")} to the Trash${failed ? `; the rest stayed: ${failed}` : ""}`, !!failed, back);
      else if (failed) toast(failed, true);
    },
  };
  const count = h("b", { "aria-live": "polite" });
  const favB = button("quiet", "Favourite", { icon: I.heart, cls: "g-bb", onClick: bulk.fav, attrs: { "aria-keyshortcuts": "Meta+L" } });
  const dlB = button("quiet", "Download", { icon: I.download, cls: "g-bb", onClick: bulk.download, attrs: { "aria-keyshortcuts": "Meta+S" } });
  const cmpB = button("quiet", "Compare", { icon: I.compare, cls: "g-bb", onClick: bulk.compare, attrs: { "aria-keyshortcuts": "Meta+K" } });
  const trashB = button("danger", "Move to Trash", { icon: I.trash, cls: "g-bb", onClick: bulk.trash, attrs: { "aria-keyshortcuts": "Meta+Backspace" } });
  const doneB = button("quiet", "Done", { cls: "g-bb g-done", onClick: () => setSelecting(false), attrs: { "aria-keyshortcuts": "Escape" } });
  doneB.append(h("kbd", { class: "g-k", "aria-hidden": "true" }, "esc"));
  const bar = h("div", { class: "g-bar", role: "toolbar", "aria-label": "Selected results" }, count, favB, dlB, cmpB, h("span", { class: "g-sep" }), trashB, h("span", { class: "g-sep" }), doneB);
  const why = h("p", { class: "g-why", id: "g-why", hidden: true }, "Compare works on one run of several pictures"); // a disabled Compare says why in words
  const syncBar = () => {
    if (!selecting) return;
    const js = pickedJobs(), files = js.reduce((s, j) => s + j.outputs.length, 0);
    const vids = js.filter(videoRun).length, unit = !vids ? "picture" : vids === js.length ? "video" : "file";
    count.textContent = js.length ? `${js.length} selected · ${plural(files, unit)}` : "Nothing selected";
    [favB, dlB, trashB].forEach((b) => (b.disabled = !js.length));
    favB.setAttribute("aria-pressed", String(js.length > 0 && js.every((j) => j.params.favourite)));
    cmpB.disabled = !(js.length === 1 && js[0].outputs.length > 1 && !videoRun(js[0]));
    why.hidden = !(js.length && cmpB.disabled);
    cmpB.setAttribute("aria-describedby", why.hidden ? "" : "g-why");
  };

  // ---- states: first run, active filters as tokens, no matches (why, and the nearest hit), running, new ----
  const seenAt = Number(localStorage.getItem("gallery.seen")) || Date.now() / 1000; // what finished since then is New
  const tokens = h("div", { class: "g-tokens" });
  const matches = (j, f) => (!f.kind || screenOf(j.kind) === f.kind) && (!f.fav || j.params.favourite) && (!f.model || j.model === f.model)
    && (!f.person || (j.kind !== "avatar" && teamOf(j.params).includes(f.person))) && (!f.q || (j.params.prompt || "").toLowerCase().includes(f.q));
  const filters = () => ({ kind, fav, model, person, q: query.toLowerCase() });
  const apply = (f) => { ({ kind, fav, model, person = "" } = f); if (f.q !== query.toLowerCase()) { query = f.q; search.value = f.q; } render(); };
  const clearAll = () => apply({ kind: "", fav: false, model: "", person: "", q: "" });
  const syncTokens = () => {
    const token = (label, drop) => h("button", { type: "button", class: "g-tok", title: `Remove the filter ${label}`, onclick: () => apply({ ...filters(), ...drop }) },
      label, h("span", { style: "display:contents", html: I.x }));
    // chips only for filters without a control of their own: the avatar filter, and a search while its field is folded to
    // an icon (narrow column); the kind, Favourites and Model controls light up themselves (R4 #50)
    const folded = searchBox.offsetWidth > 0 && searchBox.offsetWidth < 60;
    const all = [query && folded && token(`“${query}”`, { q: "" }), person && token(`With ${avatarOf(person)?.name || "an avatar"}`, { person: "" })].filter(Boolean);
    tokens.hidden = !all.length;
    tokens.replaceChildren(...all, ...(all.length > 1 ? [h("button", { type: "button", class: "g-link", onclick: clearAll }, "Clear all")] : []));
  };
  const nounOf = (k, n) => (n === 1 ? { "": "result", image: "image", video: "video", faceswap: "face swap" } : { "": "results", image: "images", video: "videos", faceswap: "face swaps" })[k];
  const noMatch = (all) => {
    const f = filters(), what = `${fav ? "favourite " : ""}${nounOf(kind, 2)}`;
    let near = null;
    for (const [k, v] of [["kind", ""], ["model", ""], ["fav", false], ["person", ""], ["q", ""]]) {
      if (f[k] === v) continue;
      const g = { ...f, [k]: v }, hits = all.filter((j) => matches(j, g));
      if (hits.length) { near = { g, hits, k }; break; }
    }
    const made = model && screenOf(state.models.find((m) => m.id === model)?.kind || "");
    const why = made && kind && made !== kind ? `${modelName(model)} makes ${nounOf(made, 2)}, not ${nounOf(kind, 2)}. ` : "";
    const kinds = near && [...new Set(near.hits.map((j) => screenOf(j.kind)))];
    const dropped = { kind: `the ${KINDS[kind]} filter`, model: `the ${modelName(model)} filter`, fav: "the Favourites filter", person: `the ${avatarOf(person)?.name || "avatar"} filter`, q: `the search “${query}”` };
    const hitNoun = near && nounOf(kinds.length === 1 && kinds[0] in KINDS ? kinds[0] : "", near.hits.length);
    const on = ["kind", "model", "fav", "person", "q"].filter((k) => f[k]).length;
    const showAll = { label: `Show all ${all.length}`, run: clearAll };
    // Favourites with none at all: say how to add one (R4 #50)
    if (fav && on === 1 && !all.some((j) => j.params.favourite)) return emptyState({ icon: I.heart, title: "No favourites yet",
      text: "Press ⌘L or the heart on any result to keep it here.", actions: [showAll] });
    return emptyState({ icon: I.search,
      title: query ? `No ${what} match “${query}”` : `No ${what}${model ? ` from ${modelName(model)}` : ""}`,
      text: h("span", {}, why, on > 1 && near && [`Without ${dropped[near.k]} there ${near.hits.length === 1 ? "is" : "are"} `, h("b", {}, `${near.hits.length} ${hitNoun}`), "."]),
      // one filter on: one way back, "Show all 29"; several: the nearest hit, then clear them all
      actions: on > 1 ? [near && { label: `Show the ${near.hits.length} ${hitNoun}`, run: () => apply(near.g) }, { label: "Clear filters", run: clearAll, kind: near ? "secondary" : "primary" }].filter(Boolean) : [showAll] });
  };
  const firstRun = () => emptyState({ icon: I.grid, title: "Your pictures and videos land here",
    text: "Everything you make is saved on this Mac and grouped by day. Search, filters and favourites appear once there is something to sort.",
    actions: [{ label: "Make an image", icon: I.reuse, run: () => (location.hash = "image") }, { label: "Make a video", icon: I.video, run: () => (location.hash = "video") }],
    foot: ["Saved in your outputs folder · ", h("button", { type: "button", class: "g-link", onclick: () => api.open("outputs").catch(oops) }, "Show in Finder")] });

  // the queue's run order is the server's (the drawer can reorder it); jobs it does not list yet go last, oldest first
  const queuePos = (j) => (state.waiting.includes(j.id) ? state.waiting.indexOf(j.id) : 1e6 + j.created);
  const queuedInOrder = () => jobsOf("").filter((x) => x.state === "queued").sort((a, b) => queuePos(a) - queuePos(b));
  let queuedSeen = null;
  const askOrder = () => { // a job joined or left the queue: ask for the order again, as the drawer does
    const ids = jobsOf("").filter((x) => x.state === "queued").map((x) => x.id).sort().join();
    if (ids !== queuedSeen) { queuedSeen = ids; if (ids) api.waiting().catch(() => {}); }
  };
  // a running or waiting job: a placeholder first in Today, its progress updated in place
  const pendTile = (j) => h("div", { class: "g-tile g-pend", role: "option", "aria-selected": "false", "data-pend": j.id, onclick: () => openInStudio(j, 0) },
    h("b"), h("small"), h("span", { class: "g-pbar" }, h("i")));
  const syncPending = () => groups.querySelectorAll(".g-pend").forEach((el) => {
    const j = state.jobs.get(el.dataset.pend);
    if (!j) return;
    const parts = statusText(j).split(" · "), waiting = queuedInOrder();
    const head = j.state === "queued" ? `${kindLabel(j.kind)} · waiting` : parts[0];
    const sub = j.state === "queued" ? `#${waiting.indexOf(j) + 1} in queue` : parts.find((x) => /left$/.test(x)) || parts[1];
    el.querySelector("b").textContent = head;
    el.querySelector("small").textContent = [modelName(j.model), sub].filter(Boolean).join(" · ");
    el.querySelector("i").style.width = `${Math.round((j.state === "running" ? j.progress || 0 : 0) * 100)}%`;
    el.setAttribute("aria-label", `${head}, ${el.querySelector("small").textContent}. Opens its screen`);
  });

  let shown; // what the grid shows: a running job's progress ticks leave it alone (they rebuilt every tile, videos too)
  const render = () => {
    syncToolbar();
    const all = jobsOf("").filter(finished);
    if (model && !all.some((j) => j.model === model)) model = "";
    const f = filters();
    const list = all.filter((j) => matches(j, f));
    const pending = fav ? [] : jobsOf("").filter((j) => (j.state === "running" || j.state === "queued") && matches(j, f))
      .sort((a, b) => (b.state === "running") - (a.state === "running") || queuePos(a) - queuePos(b)); // running, then the queue in order
    syncTokens();
    renderInfo();
    syncPending();
    const key = [kind, fav, model, person, f.q, ...pending.map((j) => `${j.id}:${j.state}`), ...list.map((j) => `${j.id}:${j.outputs.join()}:${!!j.params.favourite}:${j.params.duration}`)].join("|");
    if (key === shown) return;
    shown = key;
    const empty = !all.length && !pending.length;
    toolbar.hidden = empty;
    const focused = groups.contains(document.activeElement) && document.activeElement.dataset.id;
    const before = focused ? tiles().map((t) => t.dataset.id) : [];
    const days = new Map(pending.length ? [["Today", []]] : []);
    for (const j of list) { const d = dayLabel(j.created); days.set(d, [...(days.get(d) || []), j]); }
    groups.replaceChildren(...(empty ? [firstRun()] : !days.size ? [noMatch(all)]
      : [...days].map(([day, jobs]) => {
          const files = jobs.reduce((s, j) => s + j.outputs.length, 0), making = day === "Today" ? pending : [], id = `g-day-${day.replace(/\W+/g, "-")}`;
          return h("section", { class: "g-day", "aria-labelledby": id },
            h("div", { class: "g-dh" }, h("h2", { id }, day),
              h("span", {}, [jobs.length && plural(jobs.length, "run"), files > jobs.length && plural(files, "file"), making.length && `${making.length} making`].filter(Boolean).join(" · ")),
              jobs.length > 0 && h("button", { type: "button", class: "g-link g-all g-sel-only", onclick: () => pickAll(jobs.map((j) => j.id)) }, `Select all in ${day}`)),
            h("div", { class: "g-grid", role: "listbox", "aria-multiselectable": String(selecting), "aria-labelledby": id }, making.map(pendTile), jobs.map(tile)));
        })));
    syncPending();
    if (selecting) picked = new Set([...picked].filter((id) => tileOf(id))); // trashed or filtered away
    syncBar();
    rovingFocus(groups, ".g-tile");
    let back = (focused && tileOf(focused)) || null;
    if (focused && !back) { // its run left (Move to Trash): the next tile takes the focus, else the one before
      const i = before.indexOf(focused), next = [...before.slice(i + 1), ...before.slice(0, i).reverse()].find((id) => tileOf(id));
      if (next) { back = tileOf(next); select(next); }
    }
    if (back) { tiles().forEach((t) => (t.tabIndex = t === back ? 0 : -1)); back.focus({ preventScroll: true }); }
    if (stuck) pin();
  };
  const off = subscribe((w) => { if (w === "jobs") askOrder(); if (w === "jobs" || w === "models" || w === "avatars" || w === "queue") render(); });
  const keys = (e) => {
    const mod = e.metaKey || e.ctrlKey, k = e.key.toLowerCase();
    const box = document.querySelector(".lightbox");
    if (box) { if ((e.key === " " || e.key === "Escape") && !e.target.closest?.("input, textarea")) { e.preventDefault(); box.querySelector(".lb-close")?.click(); tileOf(current)?.focus(); } return; }
    if (document.querySelector(".compare, dialog[open], .menu")) return;
    if (mod && !e.shiftKey && k === "f") { e.preventDefault(); setSelecting(false); search.focus(); search.select(); return; }
    if (e.target.closest?.("input, textarea, select")) return;
    if (mod && !e.shiftKey && k === "i") { e.preventDefault(); toggleInfo(); return; }
    if (e.key === "Escape" && selecting) { e.preventDefault(); setSelecting(false); return; }
    if (mod && !e.shiftKey && k === "a") { e.preventDefault(); pickAll(tiles().map((t) => t.dataset.id)); return; }
    if (selecting) {
      const act = { l: bulk.fav, s: bulk.download, backspace: bulk.trash, k: bulk.compare }[k];
      if (mod && act && !e.shiftKey) { e.preventDefault(); act(); }
      return;
    }
    const j = state.jobs.get(current);
    if (!mod || !j || !finished(j)) return;
    const act = { l: () => favourite(j), s: () => download(j), backspace: () => trashRun(j),
      k: () => j.outputs.length > 1 && !videoRun(j) && openCompare(j), c: () => e.shiftKey && j.params.prompt && copyPrompt(j) }[k];
    if (act && (k === "c") === e.shiftKey) { e.preventDefault(); act(); }
  };
  document.addEventListener("keydown", keys);
  // words at 1440, the icon with its shortcut in the tooltip at 1280 (R4 #87)
  const selectBtn = h("button", { type: "button", class: "g-tbtn g-lbl g-norm", title: "Select several (⌘-click, ⇧-click or drag)", "aria-label": "Select several", html: `${I.select}<span>Select</span>`, onclick: () => setSelecting(true) });
  [infoBtn, sizeBtn, searchBox].forEach((x) => x.classList.add("g-norm"));
  const toolbar = h("div", { class: "g-toolbar" }, seg, favBtn, modelBtn, h("span", { class: "grow" }), selectBtn, infoBtn, sizeBtn, searchBox); // select mode ends with the bar's one "Done esc" (R4 #46)
  // G1: the title, toolbar and filter tokens stay pinned while the grid scrolls; pinned, the title shrinks and the
  // day line of the day under it ("Today · 24 runs · 33 files") sits beside it
  const now = h("span", { class: "g-now", "aria-hidden": "true" });
  const head = h("div", { class: "g-head" }, h("div", { class: "g-title" }, h("h1", {}, "Gallery"), now), toolbar, tokens);
  const page = h("div", { class: "page g-page" }, head, groups);
  let stuck = false;
  const pin = () => {
    const y = page.scrollTop, on = stuck ? y > 8 : y > 40; // apart, so the shorter bar never flips it back
    if (on !== stuck) { stuck = on; root.classList.toggle("g-stuck", on); }
    if (!stuck) return;
    const line = head.getBoundingClientRect().bottom + 1;
    const day = [...groups.querySelectorAll(".g-day")].filter((d) => d.getBoundingClientRect().top < line).at(-1) || groups.querySelector(".g-day");
    now.textContent = day ? [day.querySelector("h2")?.textContent, day.querySelector(".g-dh > span")?.textContent].filter(Boolean).join(" · ") : "";
  };
  page.addEventListener("scroll", pin, { passive: true }); // a few rects per scroll event: cheap enough
  const root = h("div", { class: `g-split${big ? " g-big" : ""}${info ? " g-info-on" : ""}` }, h("div", { class: "g-col" }, page, why, bar), pane);
  infoBtn.setAttribute("aria-pressed", String(info));
  askOrder();
  render();
  const seen = () => localStorage.setItem("gallery.seen", String(Date.now() / 1000));
  window.addEventListener("pagehide", seen); // quitting or reloading on the Gallery counts as a visit too
  root.cleanup = () => { off(); document.removeEventListener("keydown", keys); window.removeEventListener("pagehide", seen); seen(); };
  if (!localStorage.getItem("gallery.seen")) localStorage.setItem("gallery.seen", String(seenAt));
  return root;
}

async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(await r.json().then((x) => x.detail).catch(() => r.statusText));
  return r.json();
}

// Bytes of a run's files, from the file server (HEAD), once per file
const sizes = new Map();
const fileSizes = (j) => Promise.all(j.outputs.map((o) => sizes.get(o) ?? sizes.set(o, fetch(mediaUrl(o), { method: "HEAD" })
  .then((r) => Number(r.headers.get("content-length")) || 0).catch(() => 0)).get(o))).then((all) => all.reduce((a, b) => a + b, 0));
const size = (b) => fmt.bytes(b);

// "Video ready" with its picture and a way to it: Play (Quick Look) or Open. app.js shows it when a job finishes.
export function readyToast(job) {
  const out = job.outputs[0] || "", video = isVideo(out), p = job.params, length = p.duration ?? p.seconds;
  toast(h("span", { class: "toast-ready" },
    out && h("img", { src: video ? `/api/jobs/${job.id}/poster` : mediaUrl(out), alt: "" }),
    h("span", {}, h("b", {}, `${kindLabel(job.kind)} ready`), h("small", {}, [plainPrompt(p), video && length && fmt.duration(length)].filter(Boolean).join(" · ")))),
  false, { label: video ? "Play" : "Open", run: () => (video ? lightbox(job, { index: 0, onReuse: (x) => openInStudio(x, 0) }) : openInStudio(job, 0)) });
}
