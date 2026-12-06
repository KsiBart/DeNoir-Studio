// Small DOM helpers shared by all views. No framework: `h(tag, props, ...children)` builds elements.

import { api, jobsOf, likeness as scoresOf, state, teamOf } from "./store.js";
import { button, closeEsc, emptyState, faceLockNote, fmt, icon, jobTime, kindLabel, likeness, modelName, player, rovingFocus, trashResult } from "./kit.js";
import { lightboxActions, nth, plainPrompt } from "./views/studio.js";

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (v === true) el.setAttribute(k, "");
    else if (v !== false && v != null) el.setAttribute(k, v);
  }
  for (const c of children.flat(Infinity)) if (c != null && c !== false) el.append(c instanceof Node ? c : String(c)); // any depth: lists of [dt, dd] pairs too
  return el;
}

let toastTimer;
// `action` {label, run}: a button in the toast (Undo), shown for 8 s
export function toast(text, error = false, action = null) {
  const el = document.getElementById("toast");
  const back = document.activeElement; // Undo hides the toast: focus goes back where it was, not to a hidden button
  el.replaceChildren(text, ...(action ? [h("button", { class: "toast-act", onclick: () => { el.className = "toast"; action.run(); if (back?.isConnected && back !== document.body) back.focus(); else document.activeElement?.blur(); } }, action.label)] : []));
  el.className = `toast show${error ? " err" : ""}${action ? " has-act" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.className = "toast"; el.querySelector(".toast-act")?.remove(); }, action ? 8000 : error ? 6000 : 2600); // a hidden Undo must not stay reachable
}

export const pct = (x) => `${Math.round(x * 100)}%`;
export const isVideo = (path) => /\.(mp4|mov|webm|m4v|mkv)$/i.test(path);
export const mediaUrl = (path) => `/outputs/${path.split("/").map(encodeURIComponent).join("/")}`;

const DOWNLOAD_ICON = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11m-5-5 5 5 5-5M5 20h14"/></svg>';

// Saves a result where the user picks (Downloads first). In a plain browser (--server) it is a normal download.
export function downloadButton(job, { label = "", cls = "dl", index = 0 } = {}) { // index null: every image of the run
  return h("button", { class: cls, title: "Download", "aria-label": label ? null : "Download", html: DOWNLOAD_ICON + (label ? `<span>${label}</span>` : ""), onclick: async (e) => {
    e.stopPropagation();
    if (!state.settings?.can_save) return h("a", { href: mediaUrl(job.outputs[index ?? 0]), download: "" }).click();
    try {
      const { saved } = await api.save(job.id, index);
      if (saved.length) toast(`Saved ${saved.length > 1 ? `${saved.length} files ` : ""}to ${saved[0].replace(/^\/Users\/[^/]+/, "~").replace(/\/[^/]+$/, "")}`);
    } catch (err) {
      toast(err.message, true);
    }
  } });
}

const TRASH_ICON = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>';

// Deletes one result from the app and the disk. First click arms it ("Delete?"), a second click within 3 s deletes.
export function deleteButton(job, { index = 0, label = "", cls = "dl del", onDone, title = "Delete from the app and the disk" } = {}) {
  let armed;
  const btn = h("button", { class: cls, title, html: TRASH_ICON + (label ? `<span>${label}</span>` : ""), onclick: async (e) => {
    e.stopPropagation();
    if (!armed) {
      btn.classList.add("armed");
      btn.innerHTML = TRASH_ICON + "<span>Delete?</span>";
      armed = setTimeout(() => { armed = null; btn.classList.remove("armed"); btn.innerHTML = TRASH_ICON + (label ? `<span>${label}</span>` : ""); }, 3000);
      return;
    }
    clearTimeout(armed);
    try {
      await api.remove(job.id, index);
      onDone?.();
    } catch (err) {
      toast(err.message, true);
    }
  } });
  return btn;
}

export const duration = (job) => jobTime(job); // "18 s", "1 min 42 s" (kit fmt.duration)

// A video never plays or loops by itself (owner, 2026-12-06): the person starts it with the controls.
export function media(path, { controls = false, large = false } = {}) {
  const src = mediaUrl(path);
  return isVideo(path)
    ? h("video", { src: `${src}#t=0.1`, controls, muted: !controls, playsinline: true, preload: "metadata" }) // #t: WebKit draws no frame for a paused video otherwise
    // The big view gets its own URL: WebKit otherwise reuses a thumbnail's small decode and shows the image at thumbnail size.
    : h("img", large ? { src: `${src}?view`, alt: "" } : { src, loading: "lazy", alt: "" });
}

// Drop zone that uploads the chosen file and calls onChange(storedName | null).
let examplesList; // assets/samples/index.json: [{file, label, use: ["face" | "target" | "start" | "scene"]}], loaded once

// Drop zone that uploads the chosen file and calls onChange(storedName | null). `examples` ("face", "target" or
// "start") adds a row of ready-made example inputs under it (generated by Atelier, fictional people only).
export function dropZone({ label, accept = "image/*", hint = "", value = null, onChange, examples }) {
  const input = h("input", { type: "file", accept, hidden: true });
  const zone = h("div", { class: "drop", tabindex: 0 });
  const render = (name, localUrl) => {
    zone.replaceChildren(input);
    if (name) {
      const url = localUrl || `/uploads/${name}`;
      zone.append(
        isVideo(name) ? h("video", { src: `${url}#t=0.1`, muted: true, playsinline: true, preload: "metadata" }) : h("img", { src: url }),
        h("button", { class: "clear", title: "Remove", onclick: (e) => { e.stopPropagation(); render(null); onChange(null); } }, "×"),
      );
    } else zone.append(h("div", {}, label, h("small", {}, hint || "Drop a file or click to choose")));
  };
  const take = async (file) => {
    if (!file) return;
    render("uploading" + file.name.slice(file.name.lastIndexOf(".")), URL.createObjectURL(file));
    try {
      const { name } = await api.upload(file);
      onChange(name);
    } catch (e) {
      toast(`Upload failed: ${e.message}`, true);
      render(null);
      onChange(null);
    }
  };
  zone.onclick = () => input.click();
  input.onchange = () => take(input.files[0]);
  zone.ondragover = (e) => (e.preventDefault(), zone.classList.add("over"));
  zone.ondragleave = () => zone.classList.remove("over");
  zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove("over"); take(e.dataTransfer.files[0]); };
  render(value);
  if (!examples) return zone;
  const row = h("div", { class: "examples" });
  (examplesList ??= fetch("assets/samples/index.json").then((r) => (r.ok ? r.json() : [])).catch(() => [])).then((list) => {
    const mine = list.filter((x) => x.use.includes(examples));
    if (mine.length) row.replaceChildren(h("small", {}, "Or try an example"), ...mine.map((x) =>
      h("button", { title: x.label, onclick: async () => {
        try {
          const { name } = await api.useSample(x.file);
          render(name);
          onChange(name);
        } catch (e) { toast(e.message, true); }
      } }, h("img", { src: `assets/samples/${x.file}`, alt: x.label, loading: "lazy" }))));
  });
  return h("div", {}, zone, row);
}

// ---- the Gallery as an input: every slot that takes a photo can take a result too (owner, 2026-12-06) ----------
// Each finished file, newest first; videos only where the slot takes one (Face Swap's target).
const galleryFiles = (video) => jobsOf("").filter((j) => (j.state === "done" || j.state === "cancelled") && j.outputs.length)
  .flatMap((j) => j.outputs.map((out, i) => ({ j, i, out }))).filter((x) => video || !isVideo(x.out));

// "Drop a photo, Choose… or Gallery…": the slot's words, the Gallery link only while it has something to give.
// onPick(names): upload names, one unless `max` > 1.
export function chooseLine(lead, choose, onPick, opts) {
  const c = h("button", { type: "button", class: "link-btn", onclick: choose }, "Choose…"), g = galleryLink(onPick, opts);
  return g ? h("span", {}, `${lead}, `, c, " or ", g) : h("span", {}, `${lead} or `, c);
}
export const hasGallery = (video = false) => galleryFiles(video).length > 0;
export function galleryLink(onPick, { video = false, max = 1, label = "Gallery…", cls = "link-btn" } = {}) {
  if (!hasGallery(video)) return null;
  return h("button", { type: "button", class: cls, "aria-haspopup": "dialog", onclick: async () => { const names = await pickFromGallery({ video, max }); if (names.length) onPick(names); } }, label);
}

const pickedJobs = new Map(); // upload name -> the result it was copied from, so a slot can name it ("Pick · Today 15:18")
export const pickedFrom = (name) => pickedJobs.get(name);
// The picker sheet (board "Pick from Gallery"): the Gallery's tiles, arrows move, ↩ or a click picks (with `max` > 1
// they toggle and the button adds them), esc closes. The pick is copied server-side (POST /api/jobs/{id}/use): the
// slot gets an ordinary upload name, as if the file had been dropped. Resolves to [] when closed.
export function pickFromGallery({ video = false, max = 1 } = {}) {
  const PAGE = 60, files = galleryFiles(video), many = max > 1, picked = [];
  const back = document.activeElement;
  return new Promise((done) => {
    const dlg = h("dialog", { class: "sheet gpick", "aria-labelledby": "gpick-title" });
    const end = (names) => { dlg.close(); dlg.remove(); back?.focus?.(); done(names); };
    const grid = h("div", { class: `g-grid${many ? " g-selecting" : ""}`, role: "listbox", "aria-labelledby": "gpick-title", "aria-multiselectable": String(many) });
    const add = many && button("primary", "Add", { kbd: "⌘↩", disabled: true, onClick: () => use(picked) });
    const sync = () => {
      grid.querySelectorAll(".g-tile").forEach((t) => { const on = picked.includes(files[t.dataset.n]); t.classList.toggle("sel", on); t.setAttribute("aria-selected", String(on)); });
      if (add) { add.disabled = !picked.length || busy; add.querySelector("span").textContent = picked.length ? `Add ${picked.length} ${picked.length === 1 ? "photo" : "photos"}` : "Add"; }
    };
    let busy = false;
    const use = async (list) => {
      if (busy || !list.length) return;
      busy = true; dlg.classList.add("busy"); sync();
      try { end(await Promise.all(list.map((x) => api.useResult(x.j.id, x.i).then((r) => (pickedJobs.set(r.name, x.j), r.name))))); }
      catch (e) { busy = false; dlg.classList.remove("busy"); sync(); toast(e.message, true); }
    };
    const choose = (x) => {
      if (!many) return use([x]);
      const at = picked.indexOf(x);
      if (at >= 0) picked.splice(at, 1);
      else if (picked.length < max) picked.push(x);
      else return toast(`Up to ${max} ${max === 1 ? "photo" : "photos"}`, true);
      sync();
    };
    const tile = (x, n) => {
      const p = x.j.params, vid = isVideo(x.out), what = plainPrompt(p) || kindLabel(x.j.kind);
      return h("div", { class: `g-tile${x.j.kind === "remove_background" ? " cutout" : ""}`, role: "option", "aria-selected": "false", "data-n": n, title: what,
        "aria-label": [what, vid && "video", x.j.outputs.length > 1 && `${x.i + 1} of ${x.j.outputs.length}`].filter(Boolean).join(", "), onclick: () => choose(x) },
      vid ? h("img", { src: `/api/jobs/${x.j.id}/poster?index=${x.i}`, loading: "lazy", alt: "" }) : media(x.out),
      h("span", { class: "g-ck", "aria-hidden": "true", html: CHECK_ICON }),
      vid && h("span", { class: "g-br" }, h("span", { class: "g-pill" }, icon("play"), (x.j.params.duration ?? x.j.params.seconds) ? fmt.duration(x.j.params.duration ?? x.j.params.seconds) : "Video")), // the Gallery's own tile badge (R4 #87)
      h("span", { class: "g-cap", "aria-hidden": "true" }, h("b", {}, what), h("small", {}, [modelName(x.j.model), fmt.date(x.j.finished || x.j.created)].filter(Boolean).join(" · "))));
    };
    let shown = 0;
    const more = () => { // a page at a time, as the list scrolls
      if (shown >= files.length) return;
      grid.append(...files.slice(shown, shown + PAGE).map((x, k) => tile(x, shown + k)));
      shown = Math.min(files.length, shown + PAGE);
      rovingFocus(grid, ".g-tile");
      sync();
    };
    const body = h("div", { class: "gpick-body", onscroll: () => body.scrollTop + body.clientHeight > body.scrollHeight - 400 && more() });
    grid.addEventListener("focusin", (e) => e.target.dataset.n >= shown - 12 && more()); // arrows near the end bring the next page
    dlg.append(
      // a sheet that commits closes with Cancel only (R4 #46)
      h("div", { class: "gpick-head" }, h("h2", { id: "gpick-title" }, "Pick from Gallery"),
        h("small", {}, `${video ? "Pictures and videos" : "Pictures"}, newest first${many ? ` · up to ${max}` : ""}`)),
      body,
      h("div", { class: "sheet-acts" }, h("small", { class: "gpick-keys", "aria-hidden": "true" }, many ? "← → ↑ ↓ move · ↩ select · esc close" : "← → ↑ ↓ move · ↩ pick · esc close"),
        button("secondary", "Cancel", { onClick: () => end([]) }), add));
    if (files.length) { body.append(grid); more(); }
    else body.append(emptyState({ icon: "image", title: "Nothing in the Gallery yet", text: `${video ? "Pictures and videos" : "Pictures"} you make land in the Gallery; pick one here once there is one.` }));
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); end([]); }); // esc
    dlg.addEventListener("keydown", (e) => { if (many && e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); e.stopPropagation(); use(picked); } }, true); // before the grid's ↩ toggles a tile
    document.body.append(dlg);
    dlg.showModal();
    (grid.querySelector(".g-tile") || dlg.querySelector(".sheet-acts .bt")).focus();
  });
}
const CHECK_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';

// Labelled range slider bound to obj[key].
export function slider(label, obj, key, { min, max, step = 1, fmt = (v) => v }) {
  const out = h("output", {}, fmt(obj[key]));
  const input = h("input", { type: "range", min, max, step, value: obj[key] });
  input.oninput = () => { obj[key] = Number(input.value); out.textContent = fmt(obj[key]); };
  return h("div", { class: "field" }, h("label", {}, label, out), input);
}

const HEART_ICON = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20s-7.5-4.6-7.5-10.2A4.3 4.3 0 0 1 12 7.1a4.3 4.3 0 0 1 7.5 2.7C19.5 15.4 12 20 12 20z"/></svg>';

// A result full size with its details in plain words (board 1-lightbox-details): ✕ Close (esc), "2 of 9 · ← →", the
// prompt with Copy, Reuse settings as the main button, Download and Show in Finder, the details, the toolbar's two
// groups of actions, Move to Trash last (with Undo).
// From the Gallery (Quick Look, board G3): `open` {label(job), run(job, index)} is the main button instead of Reuse
// settings ("Open in Image"); `walk` {list() -> jobs as shown, label(job) -> "Today", onMove(job), focus(job) -> element to
// focus on close} makes ← → step through the Gallery's results and ↑ ↓ through a run's files, with a filmstrip of the
// neighbours. Favourite (⌘L) sits with Download and Show in Finder everywhere (R4 #8); `favourite` is kept for callers.
export function lightbox(job, { onReuse, index = 0, back = document.activeElement, open, walk, favourite } = {}) {
  const p = job.params, many = job.outputs.length > 1, path = job.outputs[index] || "";
  const opts = { onReuse, open, walk, favourite };
  const list = walk ? walk.list() : [], at = list.findIndex((x) => x.id === job.id);
  const keys = (e) => {
    if (e.target.closest?.("input, textarea, .menu, .extend-pop")) return;
    if (e.key === "Escape") { e.preventDefault(); close(); }
    else if (walk && (e.key === "ArrowLeft" || e.key === "ArrowRight")) { e.preventDefault(); step(e.key === "ArrowLeft" ? -1 : 1); }
    else if (walk && many && (e.key === "ArrowUp" || e.key === "ArrowDown")) { e.preventDefault(); go(e.key === "ArrowUp" ? -1 : 1); }
    else if (many && !walk && e.key === "ArrowLeft") go(-1);
    else if (many && !walk && e.key === "ArrowRight") go(1);
    else if (e.metaKey && e.key.toLowerCase() === "l") { e.preventDefault(); favBtn.click(); }
    else if (e.key === "Backspace" && e.metaKey) { e.preventDefault(); trash(); }
    else if (e.key === "Tab") { // focus stays inside
      const f = [...box.querySelectorAll("button:not(:disabled), a[href], [tabindex='0']")].filter((x) => x.offsetParent);
      if (e.shiftKey ? document.activeElement === f[0] : document.activeElement === f.at(-1)) { e.preventDefault(); (e.shiftKey ? f.at(-1) : f[0]).focus(); }
      return;
    } else return;
    e.stopPropagation();
  };
  // walking the Gallery, focus goes to the tile of the result shown last (looked up now: the grid may have re-rendered)
  const close = (refocus = true) => { document.removeEventListener("keydown", keys, true); box.remove(); if (refocus) (walk?.focus?.(job) || back)?.focus?.(); };
  const go = (d) => { close(false); lightbox(job, { ...opts, back, index: (index + d + job.outputs.length) % job.outputs.length }); }; // focus still returns to the opener
  // the next or previous result of the Gallery as filtered; nothing past either end
  const show = (next) => { if (!next) return; close(false); walk.onMove?.(next); lightbox(next, { ...opts, back, index: 0 }); };
  const step = (d) => at >= 0 && show(list[at + d]);
  // to the Trash, then the next picture of the run (the one that moved into this place), or close with none left
  // (walking the Gallery: the next result instead)
  const trash = async () => {
    if (!(await trashResult(job, index))) return;
    const left = state.jobs.get(job.id);
    if (!left?.outputs.length) {
      const rest = walk ? walk.list().filter((x) => x.id !== job.id) : [];
      return rest.length ? show(rest[Math.min(Math.max(at, 0), rest.length - 1)]) : close();
    }
    close(false);
    lightbox(left, { ...opts, back, index: Math.min(index, left.outputs.length - 1) });
  };
  document.addEventListener("keydown", keys, true);
  const team = teamOf(p), ids = (p.identity || []).some((x) => x != null);
  const when = fmt.date(job.finished || job.created);
  const seed = typeof p.seed === "number" ? (p.extend ? p.seed : p.seed + nth(path)) : null;
  const rows = [
    ["Model", modelName(job.model)],
    ["Size", p.width && `${p.width} × ${p.height}`],
    ["Length", isVideo(path) && (p.duration ?? p.seconds) && fmt.duration(p.duration ?? p.seconds)],
    ["Seed", seed],
    ["Steps", job.kind === "image" && p.steps],
    ["Style", p.style],
    ["Avatars", team.length && team.map((id) => state.avatars.find((x) => x.id === id)?.name || "deleted").join(", ")],
    // Info keeps the number beside the word (rule R2 "Likeness in words")
    ["Likeness", ids && Object.entries(scoresOf(p, index)).map(([id, x]) => `${team.length > 1 ? `${state.avatars.find((a) => a.id === id)?.name || "?"} ` : ""}${likeness(x).word}${x == null ? "" : ` (${x.toFixed(2)})`}`).join(" · ")],
    ["Face lock", faceLockNote(job).replace(/^Face not locked · /, "Not locked · ")],
    ["Extend", p.extend_note],
    ["Made", [when, duration(job)].filter(Boolean).join(" · ")], // as Info: "Today, 15:18 · 1 min 42 s"
  ].filter(([, v]) => v != null && v !== "" && v !== false && v !== 0);
  const { change, make } = lightboxActions(job, index, () => close(false));
  const prompt = plainPrompt(p);
  let on = !!p.favourite;
  const favBtn = h("button", { type: "button", class: "bt bt-secondary lb-fav", "aria-pressed": String(on), title: "Favourite (⌘L)", "aria-keyshortcuts": "Meta+L",
    html: `${HEART_ICON}<span>Favourite</span><kbd aria-hidden="true">⌘L</kbd>`,
    onclick: () => { on = !on; favBtn.setAttribute("aria-pressed", String(on)); api.favourite(job.id, on).catch((e) => { on = !on; favBtn.setAttribute("aria-pressed", String(on)); toast(e.message, true); }); } });
  // the neighbours as a filmstrip: where you are, and a click away
  const strip = walk && at >= 0 && list.length > 1 && h("div", { class: "lb-film", role: "group", "aria-label": "Results nearby" },
    list.slice(Math.max(0, at - 5), at + 6).map((x) => h("button", { type: "button", class: x.id === job.id ? "on" : "", "aria-current": x.id === job.id ? "true" : null,
      "aria-label": plainPrompt(x.params) || x.kind, title: plainPrompt(x.params) || "", tabindex: -1, onclick: () => x.id !== job.id && show(x) },
      h("img", { src: isVideo(x.outputs[0] || "") ? `/api/jobs/${x.id}/poster` : mediaUrl(x.outputs[0] || ""), alt: "", loading: "lazy" }))));
  const where = walk && at >= 0 ? h("div", { class: "lb-where" }, h("b", {}, walk.label(job)), ` · ${at + 1} of ${list.length}${list.length > 1 ? " · ← → next result" : ""}`, // one result: the arrows do nothing, so no hint
    many && ` · ${isVideo(path) ? "video" : "picture"} ${index + 1} of ${job.outputs.length} · ↑ ↓`)
    : many && h("div", { class: "counter" }, `${index + 1} of ${job.outputs.length} · ← →`);
  const arrows = walk ? [at > 0 && h("button", { class: "nav-arrow prev", title: "Previous result (←)", "aria-label": "Previous result", onclick: () => step(-1) }, "‹"),
    at >= 0 && at < list.length - 1 && h("button", { class: "nav-arrow next", title: "Next result (→)", "aria-label": "Next result", onclick: () => step(1) }, "›")]
    : many && [h("button", { class: "nav-arrow prev", title: "Previous (←)", "aria-label": "Previous", onclick: () => go(-1) }, "‹"),
      h("button", { class: "nav-arrow next", title: "Next (→)", "aria-label": "Next", onclick: () => go(1) }, "›")];
  const main = onReuse ? button("primary", "Reuse settings", { icon: "reuse", cls: "grow", title: "Put this result's prompt and settings back on the left", onClick: () => { close(false); onReuse(job); } })
    : open && button("primary", open.label(job), { icon: "open", cls: "grow", title: "Open it on its screen with its prompt and settings", onClick: () => { close(false); open.run(job, index); } });
  const box = h("div", { class: `lightbox${job.kind === "remove_background" ? " cutout" : ""}${strip ? " walk" : ""}`, role: "dialog", "aria-modal": "true", "aria-label": "Result",
    onclick: (e) => { if (e.target === box) close(); } },
    h("div", { class: "media", onclick: (e) => { if (e.target.classList.contains("media")) close(); } },
      path ? (isVideo(path) ? player(media(path, { large: true })) : media(path, { large: true })) : h("p", {}, job.error || "No output"), // the app's own player bar (R4 #48)
      closeEsc(() => close(), { cls: "lb-close" }),
      where, arrows, strip),
    h("aside", {},
      prompt && h("section", {},
        h("div", { class: "lb-head" }, h("span", { class: "lb-label" }, "Prompt"),
          button("quiet", "Copy", { icon: "copy", compact: true, cls: "lb-copy", title: "Copy the prompt",
            onClick: () => navigator.clipboard.writeText(prompt).then(() => toast("Prompt copied"), (e) => toast(e.message, true)) })),
        h("p", { class: "lb-prompt" }, prompt)),
      // the same order as Gallery Info and the ⋯ menus (R4 #8): facts, Open in, hand-offs, Favourite · Download · Show in Finder, Trash
      h("dl", { class: "lb-details" }, rows.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, String(v))))),
      main && h("div", { class: "lb-main" }, main),
      change.length > 0 && h("section", {}, h("h3", { class: "lb-label" }, "Change this picture"), h("div", { class: "lb-grid" }, change)),
      make.length > 0 && h("section", {}, h("h3", { class: "lb-label" }, "Make something new"), h("div", { class: "lb-grid" }, make)),
      // words, not two bare icons (G3)
      h("div", { class: "lb-files" }, favBtn, downloadButton(job, { index, label: "Download", cls: "bt bt-secondary" }),
        button("secondary", "Show in Finder", { icon: "finder", onClick: () => api.reveal(job.id).catch((e) => toast(e.message, true)) })),
      h("span", { class: "grow" }),
      path && button("danger", "Move to Trash", { icon: "trash", cls: "lb-trash", kbd: "⌘⌫", title: "Move this result to the Trash (you can undo)", onClick: trash })),
  );
  document.body.append(box);
  box.querySelector(".lb-close").focus();
}
