// The shared UX kit (the "UX rules" board, 2026-12-05): every screen builds its buttons, menus, cards, pills, status
// lines, empty states and error cards from here, so they look and behave the same. Styles: "UX kit" in style.css.
//
//   button(kind, label, opts) -> <button>   kind "make" | "primary" | "secondary" | "quiet" | "danger"; label "" = icon only
//       opts {icon, title, onClick, compact, disabled, kbd, cls, attrs}. An icon-only button needs `title` (also its aria-label).
//       make: only the composer's job-starting button (Generate, Generate video, Swap face), full width, kbd "⌘↩".
//       primary: at most one per view, card or sheet. danger: red text, never filled.
//   makeRow(btn, reason) -> <div>          the Make button with its one-line reason under it;
//       row.setReason(text, disabled): "Install a video model first" (disabled) or "Joins the queue · Waiting #2" (queueLine).
//   icon(name) -> <span>                    ICONS: more, download, trash, stop, queue, alert, close, plus, image, video, face,
//       upscale, cutout, extend, edit, animate, heart, refine, swap, copy, finder, reuse, info, open, chevron, sparkle
//   moreMenu(items, opts) -> <button>      the ⋯ icon button ("More"). items: [{label, icon, run, kbd, title, disabled, danger, href}]
//       or "-" for a separator, or a function returning that list (read when it opens). opts {trash, remove, compact, label}:
//       trash: run | {run, disabled, title} adds "Move to Trash ⌘⌫" last, separated, red (files; follow with trashResult's
//       Undo toast); remove: {label: "Delete Mira…" | "Remove from Mac…", run, confirm: {title, text, ok}} for things that
//       are not files, asked in a sheet first. btn.openAt(x, y) opens the same menu at a point.
//   contextMenu(el, moreBtn)                right-click on `el` opens moreBtn's menu at the pointer
//   openMenu(anchor, items, at?)            the menu itself: ↑ ↓ Home End move, ↩ / Space pick, Esc closes (focus back to anchor)
//   confirmSheet({title, text, ok, danger, extra}) -> Promise<boolean>   a modal sheet; Cancel only closes it; extra: nodes under the text
//   resultToolbar(job, actions) -> <div>    caption (prompt · model · size · time), secondary buttons, ⋯, Download far right.
//       actions {index, buttons: [element | {label, run, title, icon}], more: items, trash: run, after: [elements], caption,
//       inline}: caption [first, ...rest], strings or elements; inline puts it in the row, right before Download
//   statusText(job) / statusLine(job)       "Image 1 of 3 · step 14 of 30 · ~50 s left" (string / <span class="status-line">);
//       a long video "Video · clip 2 of 4 · Draft · step 3 of 8 · ~3 min left", waiting "Image · Waiting #2"; statusHead(job) without step and time
//   timeLeft(job)                            "~50 s left" from the progress so far, or ""
//   pill(state | job, opts) -> <span>       running / queued (opts.n, or the job's own place: "Waiting #2") / done / cancelled
//       ("Stopped") / error ("Didn't finish"); any other word with opts.tone "ok" | "warn" | "err" | "run" | "neutral", opts.title.
//       A user stop is never red.
//   card({media, name, meta, pill, primary, actions, more, trash, remove, selected, onOpen, cls}) -> <article>
//   emptyState({icon, pictures, title, text, actions, foot}) -> <div>   actions: elements or {label, run, href}; first is primary
//   missingModel({screen, model, text, name}) -> <div>   "<Screen> needs <Model>", Install <Model> · <size>, Open Models;
//       name: a shorter display name ("FaceFusion" for "FaceFusion 3.9")
//   friendlyError(err | job, {kind}) -> {title, reason, short, action}   never "RuntimeError:"; action {label, href} or null
//   errorCard(job, {onRetry, onDismiss, extra}) -> <div role="alert" data-job>   a failed job's card that stays: "Didn't finish", why, a way out
//       (extra: more secondary buttons after Try again, e.g. "Use Turbo")
//   trashResult(job, index) -> Promise<boolean>   output `index` to the Trash, with an Undo toast
//   kindLabel(kind), modelName(id)          "Face swap", "Qwen-Image 2.1": display names, never ids
//   rovingFocus(container, selector)        a grid or strip as one tab stop: arrows, Home, End; ↩ / Space click. Call after each render.
//   player(video) -> <div class="player">   a slim Mac-style bar over a <video> instead of WebKit's controls: play / pause,
//       time, a scrubber, length, sound, full screen. A click on the picture plays or pauses.
//
// Round 2 (the "R2" rules on the UX rules board, 2026-12-05):
//   fmt.duration(seconds) -> "<1 s" | "18 s" | "1 min 42 s" | "1 h 5 min"     the only duration style; jobTime(job) is a job's
//   fmt.date(t) -> "Today, 15:18" | "Yesterday, 09:02" | "3 Dec, 15:18" | "3 Dec 2025, 15:18"   t: epoch seconds or a Date
//   fmt.bytes(n, {memory}) -> "2.4 GB" | "13 GB" | "812 MB" | "4 KB"   one decimal under 10, none above (R4 #39); locale-aware
//       digits; decimal (disk, as Finder) unless memory: true (binary, as Activity Monitor). gbs(n) is the same number without the unit.
//   likeness(score) -> {word, tone, title}   "Strong match" ok (>= 0.75) | "Partly alike" warn (0.5-0.75) | "Not alike" err;
//       score null -> "No face". The number only in `title` (tooltip), Info and the API. pill(word, {tone, title}) shows it.
//   didntFinish(job) -> {word, title, reason, short, action, line}   a failed job on a tile, a drawer row, Monitor, a toast:
//       word "Didn't finish"; title/reason/action as friendlyError; short "Waited 10 min; 21 GB more is needed.";
//       line "Image didn't finish · not enough memory" (no model name).
//   failedToast(job)                         a failure on another screen: line + reason, and "Open <Screen>"
//   faceLockNote(job, index?) -> "Face not locked · <reason>" | ""  (index: that output's note)   faceLockLine(job) -> <p class="lock-note"> (amber) | null
//   lockSentence(job, index?) -> "Face not locked · FaceFusion stopped early. Kept as drawn." | ""   the words on screen
//   waitingIndex(job) -> n                  "Waiting #n": its place among the waiting jobs only (1-based), 0 if not waiting
//   runName(job) -> "the Image run (3 pictures)" | "the Video job"   what a waiting job starts after
//   waitingCount(screen?) -> n              waiting jobs, all or one screen's ("image", "video", "faceswap", "avatars")
//   queueLine() -> "Joins the queue · Waiting #3" | ""   a job about to be sent: where it lands (make lines, Extend, the toast)
//   stopButton(job, {title, compact, attrs}) -> <button>   the secondary "Stop" with a red ■, for any running or waiting job
//   switchRow({label, effect, checked, onChange, disabled, reason, key}) -> <label class="switch-row">   an on/off option:
//       the name, its one-line effect, a switch; disabled shows `reason` as text. row.input is the checkbox.
//   savedTick(el, {ms, quiet})             "✓ Saved" next to a control (inside a container) for 2 s, in a polite live region;
//       quiet: put it back after a re-render without a second announcement
//   closeEsc(onClick, {title, cls}) -> <button>            "Close esc", top left of a full view (Quick Look, Compare, the avatar sheet)
//   Colours (style.css :root): --keep #be185d (filled kept / favourite, white text --on-keep), --keep-ring #ec4899 (rings,
//       icons only), --run (blue: Running pills, the nav spinner, a running tile). Violet (--accent, --focus) is only focus and selection. Danger is red text (.bt-danger), never filled.

import { api, brandName, screenOf, state } from "./store.js";
import { downloadButton, h, toast } from "./ui.js";

const svg = (body) => `<svg viewBox="0 0 24 24" aria-hidden="true">${body}</svg>`;
export const ICONS = {
  more: svg('<circle cx="5" cy="12" r="1.4" fill="currentColor"/><circle cx="12" cy="12" r="1.4" fill="currentColor"/><circle cx="19" cy="12" r="1.4" fill="currentColor"/>'),
  download: svg('<path d="M12 4v11M7 10l5 5 5-5M5 20h14"/>'),
  trash: svg('<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>'),
  stop: '<svg viewBox="0 0 24 24" class="ic-stop" aria-hidden="true"><rect x="6.5" y="6.5" width="11" height="11" rx="2"/></svg>',
  queue: svg('<path d="M4 6h16M4 12h16M4 18h10"/>'),
  alert: svg('<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17h.01"/>'),
  close: svg('<path d="M6 6l12 12M18 6 6 18"/>'),
  plus: svg('<path d="M12 5v14M5 12h14"/>'),
  image: svg('<rect x="3" y="4" width="18" height="16" rx="3"/><path d="m4 17 5-4.5 4 3 3-2.5 4 4"/><circle cx="16" cy="8.5" r="1.6"/>'),
  video: svg('<rect x="2.5" y="6" width="13" height="12" rx="3"/><path d="M15.5 10.5 21 7.5v9l-5.5-3"/>'),
  face: svg('<circle cx="12" cy="9" r="4"/><path d="M4.5 20c1.2-3.6 4-5.6 7.5-5.6s6.3 2 7.5 5.6"/>'),
  // result actions (the Image boards): change this picture / make something new
  upscale: svg('<path d="M4 14v6h6M20 10V4h-6M4 20l7-7M20 4l-7 7"/>'),
  cutout: svg('<path d="M4 4h4M4 4v4M20 4h-4M20 4v4M4 20h4M4 20v-4M20 20h-4M20 20v-4"/><circle cx="12" cy="11" r="3"/>'), // the Gallery badge's cut-out (was a bulb)
  extend: svg('<rect x="7" y="7" width="10" height="10" rx="1.5"/><path d="M3 9V3h6M21 15v6h-6M3 15v6h6M21 9V3h-6"/>'),
  edit: svg('<path d="M4 20h4L19 9l-4-4L4 16z"/><path d="m13.5 6.5 4 4"/>'),
  animate: svg('<rect x="2.5" y="6" width="13" height="12" rx="3"/><path d="M15.5 10.5 21 7.5v9l-5.5-3"/>'), // Video's camera: a hand-off, never ▶ (R4 #32)
  heart: svg('<path d="M12 20s-7.5-4.6-7.5-10.2A4.3 4.3 0 0 1 12 7.1a4.3 4.3 0 0 1 7.5 2.7C19.5 15.4 12 20 12 20z"/>'),
  refine: svg('<path d="M12 3v3M12 18v3M3 12h3M18 12h3M6 6l2 2M16 16l2 2M6 18l2-2M16 8l2-2"/><circle cx="12" cy="12" r="3"/>'),
  swap: svg('<circle cx="9" cy="9" r="3"/><circle cx="16" cy="9" r="3"/><path d="M3 19c1-3 3.5-4.5 6-4.5s5 1.5 6 4.5M14 14.6c2.4 0 4.5 1.4 5.5 4.4"/>'),
  copy: svg('<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>'),
  finder: svg('<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'), // a folder, as Gallery Info and the mockups
  reuse: svg('<path d="M4 12a8 8 0 1 0 3-6.2M4 4v4h4"/>'),
  info: svg('<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>'),
  open: svg('<path d="M14 4h6v6M20 4l-8 8M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>'), // Open in <screen>
  chevron: svg('<path d="m6 9 6 6 6-6"/>'),
  sparkle: svg('<path d="M12 3v4M12 17v4M3 12h4M17 12h4M5.6 5.6l2.5 2.5M15.9 15.9l2.5 2.5M5.6 18.4l2.5-2.5M15.9 8.1l2.5-2.5"/>'), // the prompt helper
  play: svg('<path d="M8 5.5v13l10.5-6.5z" fill="currentColor" stroke="none"/>'),
  pause: svg('<path d="M8.5 5.5v13M15.5 5.5v13" stroke-width="3"/>'),
  sound: svg('<path d="M4 10v4h4l5 4V6L8 10z"/><path d="M16.5 8.5a5 5 0 0 1 0 7"/>'),
  muted: svg('<path d="M4 10v4h4l5 4V6L8 10z"/><path d="m16.5 9.5 5 5M21.5 9.5l-5 5"/>'),
  fullscreen: svg('<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>'),
};

export const icon = (name) => h("span", { class: "ic", "aria-hidden": "true", style: "display:contents", html: ICONS[name] || name });

const KEYS = { "⌘": "Meta", "⇧": "Shift", "⌥": "Alt", "↩": "Enter", "⌫": "Backspace" };
const ariaKeys = (kbd) => [...kbd].map((c) => KEYS[c] || c.toUpperCase()).join("+");

export function button(kind, label, { icon: ic, title, onClick, compact, disabled, kbd, cls = "", attrs = {} } = {}) {
  const only = !label;
  const b = h("button", { type: "button", class: `bt bt-${kind}${compact ? " bt-sm" : ""}${only ? " bt-icon" : ""}${cls ? ` ${cls}` : ""}`,
    title: title || null, "aria-label": only ? title : null, disabled: !!disabled, ...attrs });
  if (onClick) b.addEventListener("click", onClick);
  if (ic) b.append(icon(ic));
  if (label) b.append(h("span", {}, label));
  if (kbd) { b.append(h("kbd", { "aria-hidden": "true" }, kbd)); b.setAttribute("aria-keyshortcuts", ariaKeys(kbd)); }
  return b;
}

export function makeRow(btn, reason = "") {
  const why = h("p", { class: "make-why", id: `why-${Math.random().toString(36).slice(2, 8)}` });
  const row = h("div", { class: "make-row" }, btn, why);
  btn.setAttribute("aria-describedby", why.id);
  row.setReason = (text = "", disabled = false) => { why.textContent = text; btn.disabled = disabled; };
  row.setReason(reason, btn.disabled);
  return row;
}

// ---- menus ----------------------------------------------------------------------------------------------------
let openNow = null; // one menu at a time

export function openMenu(anchor, items, at = null) {
  openNow?.close(false);
  const list = items.filter(Boolean).filter((x, i, a) => x !== "-" || (i > 0 && i < a.length - 1 && a[i + 1] !== "-"));
  const menu = h("div", { class: "menu", role: "menu" });
  const close = (refocus) => {
    if (openNow?.menu !== menu) return;
    openNow = null;
    menu.remove();
    anchor?.setAttribute?.("aria-expanded", "false");
    document.removeEventListener("pointerdown", outside, true);
    window.removeEventListener("resize", lose);
    if (refocus) anchor?.focus?.();
  };
  const outside = (e) => { if (!menu.contains(e.target) && !anchor?.contains?.(e.target)) close(false); };
  const lose = () => close(false);
  for (const it of list) {
    if (it === "-") { menu.append(h("div", { class: "menu-sep", role: "separator" })); continue; }
    const why = it.disabled && it.title; // a disabled item says why in words, not only in a hover title (rule R2)
    const el = h("button", { type: "button", role: "menuitem", class: `menu-item${it.danger ? " danger" : ""}${why ? " has-why" : ""}`, title: it.title || null, disabled: !!it.disabled },
      it.icon && icon(it.icon), h("span", {}, it.label, why && h("small", { class: "menu-why" }, it.title)), it.kbd && h("kbd", {}, it.kbd));
    el.onclick = (e) => { e.stopPropagation(); close(true); if (it.href) location.hash = it.href.replace(/^#/, ""); else it.run?.(e); };
    menu.append(el);
  }
  const enabled = () => [...menu.querySelectorAll(".menu-item:not(:disabled)")];
  menu.onkeydown = (e) => {
    const all = enabled(), i = all.indexOf(document.activeElement);
    const go = (j) => { e.preventDefault(); all[(j + all.length) % all.length]?.focus(); };
    if (e.key === "ArrowDown") go(i + 1);
    else if (e.key === "ArrowUp") go(i < 0 ? -1 : i - 1);
    else if (e.key === "Home") go(0);
    else if (e.key === "End") go(-1);
    else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(true); }
    else if (e.key === "Tab") { e.preventDefault(); close(true); }
  };
  document.body.append(menu);
  const r = menu.getBoundingClientRect(), vw = innerWidth, vh = innerHeight;
  let x, y;
  if (at) [x, y] = [at.x, at.y];
  else {
    const a = anchor.getBoundingClientRect();
    x = a.right - r.width;
    y = a.bottom + 6 + r.height > vh ? a.top - 6 - r.height : a.bottom + 6; // above the button when there is no room below
  }
  menu.style.left = `${Math.max(8, Math.min(x, vw - r.width - 8))}px`;
  menu.style.top = `${Math.max(8, Math.min(y, vh - r.height - 8))}px`;
  anchor?.setAttribute?.("aria-expanded", "true");
  openNow = { menu, close };
  document.addEventListener("pointerdown", outside, true);
  window.addEventListener("resize", lose);
  enabled()[0]?.focus();
  return { el: menu, close };
}

export function moreMenu(items, { trash, remove, compact, label = "More" } = {}) {
  const btn = button("secondary", "", { icon: "more", title: label, compact, attrs: { "aria-haspopup": "menu", "aria-expanded": "false" } });
  const all = () => {
    const list = typeof items === "function" ? items() : items || [];
    const t = typeof trash === "function" ? { run: trash } : trash;
    const last = t ? { label: "Move to Trash", icon: "trash", kbd: "⌘⌫", danger: true, run: t.run, disabled: t.disabled, title: t.title }
      : remove ? { label: remove.label, danger: true, run: async () => {
        if (!remove.confirm || await confirmSheet({ danger: true, ...remove.confirm })) remove.run();
      } } : null;
    return [...list, last && "-", last];
  };
  btn.onclick = (e) => {
    e.stopPropagation();
    if (openNow && btn.getAttribute("aria-expanded") === "true") openNow.close(true);
    else openMenu(btn, all());
  };
  btn.openAt = (x, y) => openMenu(btn, all(), { x, y });
  return btn;
}

export function contextMenu(el, moreBtn) {
  el.addEventListener("contextmenu", (e) => { e.preventDefault(); moreBtn.openAt(e.clientX, e.clientY); });
  return el;
}

export function confirmSheet({ title, text = "", ok = "Delete", danger = true, extra = null }) { // extra: more content under the text
  return new Promise((done) => {
    const dlg = h("dialog", { class: "sheet", "aria-labelledby": "sheet-title" });
    const end = (yes) => { dlg.close(); dlg.remove(); done(yes); };
    dlg.append(h("h2", { id: "sheet-title" }, title), text ? h("p", {}, text) : "", ...[extra].flat().filter(Boolean),
      h("div", { class: "sheet-acts" },
        button("secondary", "Cancel", { onClick: () => end(false) }),
        button(danger ? "danger" : "primary", ok, { onClick: () => end(true), cls: danger ? "bt-secondary" : "" })));
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); end(false); }); // Esc
    document.body.append(dlg);
    dlg.showModal();
    dlg.querySelector(".sheet-acts .bt")?.focus(); // Cancel first: a stray ↩ never deletes
  });
}

// ---- names ----------------------------------------------------------------------------------------------------
const KINDS = { image: "Image", video: "Video", faceswap: "Face swap", upscale: "Upscale", remove_background: "Remove background", avatar: "Avatar" };
export const kindLabel = (kind) => KINDS[kind] || kind || "Job";
// Disk space in decimal GB, as Finder and the model catalog count it: "13.3", "0.44", "812" (memory stays binary, as Activity Monitor)
export const gbs = (bytes) => { const g = bytes / 1e9; return num(g, g >= 10 ? 0 : g < 1 ? 2 : 1); }; // as fmt.bytes: "2.4", "13", "0.44"
export const modelName = (id) => state.models.find((m) => m.id === id)?.name || id || "";

// ---- result toolbar -------------------------------------------------------------------------------------------
export function captionText(job, index = 0) {
  const p = job.params || {};
  return [p.prompt, modelName(job.model), p.width && p.height && `${p.width}×${p.height}`, jobTime(job)].filter(Boolean);
}

export function resultToolbar(job, { index = 0, buttons = [], more = [], trash, after = [], caption, inline } = {}) {
  const [first, ...rest] = caption || captionText(job, index);
  const meta = inline && h("span", { class: "result-meta" }, [first, ...rest].filter(Boolean).flatMap((c, i) => (i ? [" · ", c] : [c])));
  const more$ = moreMenu(more, { trash });
  const dl = downloadButton(job, { index, cls: "bt bt-secondary bt-icon" });
  return h("div", { class: "result-bar", role: "group", "aria-label": "Result" },
    !inline && h("p", { class: "result-caption", title: job.params?.prompt || null }, first && h("b", {}, first), rest.length ? h("span", { class: "cap-meta" }, rest.flatMap((c, i) => (i ? [" · ", c] : [c]))) : ""),
    h("div", { class: "result-acts" },
      buttons.filter(Boolean).map((b) => b instanceof Node ? b : button("secondary", b.label, { icon: b.icon, title: b.title, onClick: b.run })),
      more$, h("span", { class: "grow" }), meta, dl, after));
}

// ---- status ---------------------------------------------------------------------------------------------------
const isUserStop = (job) => job.state === "cancelled" || (job.state === "error" && /^Stopped\b/.test(job.error || ""));
const loadingModel = (job) => /^Loading|\d+ of \d+ GB/.test(job.stage || "");

export function timeLeft(job) {
  const p = job.progress || 0;
  if (job.state !== "running" || !job.started || p < 0.03 || p >= 1 || loadingModel(job)) return "";
  const left = ((Date.now() / 1000 - job.started) * (1 - p)) / p;
  return left < 60 ? `~${Math.max(5, Math.round(left / 5) * 5)} s left` : `~${Math.round(left / 60)} min left`;
}

export function statusText(job) {
  const clip = /^Clip (\d+) of (\d+)(?: · )?/.exec(job.stage || ""); // a long video: "Clip 2 of 4 · Draft · step 3/8"
  const s = (job.stage || "").slice(clip?.[0].length || 0), count = job.params?.count || 1;
  if (job.state === "queued") return `${kindLabel(job.kind)} · Waiting #${waitingIndex(job)}`;
  if (job.state !== "running") return `${kindLabel(job.kind)} · ${pillWord(job)}`;
  const nth = /(?:Image|Edit) (\d+)(?:\/| of )(\d+)/.exec(s);
  let head = kindLabel(job.kind);
  if (nth) head += ` ${nth[1]} of ${nth[2]}`;
  else if (count > 1) head += ` ${Math.min(job.outputs.length + 1, count)} of ${count}`;
  const parts = clip ? [head, `clip ${clip[1]} of ${clip[2]}`] : [head]; // its time left is for the whole video
  const step = /step (\d+)\s*\/\s*(\d+)/.exec(s);
  if (step) {
    const name = /^(.*?) · step/.exec(s)?.[1];
    if (name && !/^(?:Image|Edit) \d/.test(name)) parts.push(name); // "Draft", "Portrait"
    parts.push(`step ${step[1]} of ${step[2]}`);
  } else if (s && !nth && s !== "Done") parts.push(s); // "Loading model · 12 of 66 GB", "Encoding video"
  else if (!s) parts.push("starting");
  const left = timeLeft(job);
  if (left) parts.push(left);
  return parts.join(" · ");
}
// The sidebar's short form: no step, video phase or time left ("Avatar · Portrait 1 of 3", "Video · clip 2 of 4")
export const statusHead = (job) => statusText(job).split(" · ").filter((x) => !/^step \d|left$|GB$|^(?:Draft|Upscaling|Refine|One pass)\b/.test(x)).join(" · ");
export const statusLine = (job) => h("span", { class: "status-line", title: job.stage || null }, statusText(job));

const PILLS = { running: ["Running", "run"], queued: ["Waiting", "neutral"], waiting: ["Waiting", "neutral"], done: ["Done", "ok"],
  cancelled: ["Stopped", "stop"], stopped: ["Stopped", "stop"], error: ["Didn't finish", "err"], failed: ["Didn't finish", "err"] };
const pillWord = (job) => PILLS[isUserStop(job) ? "cancelled" : job.state]?.[0] || job.state;

export function pill(st, { n, label, tone, title } = {}) {
  if (st && typeof st === "object") { n ??= st.state === "queued" ? waitingIndex(st) : undefined; st = isUserStop(st) ? "cancelled" : st.state; }
  const [word, t] = PILLS[st] || [st, "neutral"];
  return h("span", { class: `pill pill-${tone || t}`, title: title || null }, h("i", { "aria-hidden": "true" }), label || (n && word === "Waiting" ? `Waiting #${n}` : word));
}

// ---- cards and empty states -----------------------------------------------------------------------------------
const mediaEl = (m) => (m == null ? null : m instanceof Node ? m : h("img", { src: m, alt: "", loading: "lazy" }));

export function card({ media, name, meta, pill: p, primary, actions = [], more, trash, remove, selected, onOpen, cls = "" } = {}) {
  const pic = media != null && (onOpen
    ? h("button", { type: "button", class: "kcard-media", "aria-label": `Open ${name}`, onclick: onOpen }, mediaEl(media))
    : h("div", { class: "kcard-media" }, mediaEl(media)));
  const more$ = (more?.length || trash || remove) ? moreMenu(more || [], { trash, remove, compact: true }) : null;
  const acts = [primary, ...actions.slice(0, 2)].filter(Boolean); // at most two secondary buttons, the rest in ⋯
  const el = h("article", { class: `kcard${selected ? " sel" : ""}${cls ? ` ${cls}` : ""}` }, pic,
    p && (p instanceof Node ? p : pill(p.state ?? p, p)),
    h("div", { class: "kcard-body" }, h("h3", { class: "kcard-name", title: name }, name), meta && h("p", { class: "kcard-meta" }, meta),
      (acts.length || more$) && h("div", { class: "kcard-acts" }, acts, h("span", { class: "grow" }), more$)));
  if (more$) contextMenu(el, more$);
  return el;
}

const action = (a, i) => a instanceof Node ? a : a.href
  ? h("a", { class: `bt bt-${a.kind || (i ? "secondary" : "primary")}`, href: a.href }, a.label)
  : button(a.kind || (i ? "secondary" : "primary"), a.label, { onClick: a.run, icon: a.icon });

export function emptyState({ icon: ic, pictures, title, text, actions = [], foot } = {}) {
  return h("div", { class: "empty-state" },
    pictures?.length ? h("div", { class: "empty-pics", "aria-hidden": "true" }, pictures.slice(0, 3).map(mediaEl))
      : ic && h("div", { class: "empty-pic", "aria-hidden": "true", html: ICONS[ic] || ic }),
    h("h2", {}, title), text && h("p", {}, text),
    actions.length > 0 && h("div", { class: "empty-acts" }, actions.slice(0, 2).map(action)),
    foot && h("p", { class: "empty-foot" }, foot));
}

export function missingModel({ screen, model, text, name } = {}) {
  const box = h("div", { class: "missing-model" });
  const id = typeof model === "string" ? model : model?.id;
  const render = () => {
    const m = state.models.find((x) => x.id === id) || model;
    const s = m.status || {};
    const busy = s.state === "downloading", label = name || m.name;
    const got = busy && s.total ? ` ${Math.round((s.done / s.total) * 100)}%` : "";
    box.replaceChildren(
      h("h3", {}, `${screen} needs ${label}`),
      h("p", {}, text || "It runs on this Mac: one download, then nothing you make leaves it."),
      s.error ? h("p", { class: "err-text" }, friendlyError(s.error).reason) : "", // replaceChildren would print "undefined"
      h("div", { class: "missing-acts" },
        button("primary", busy ? `Downloading${got}` : `Install ${label} · ${m.size_gb} GB`, { icon: "download", disabled: busy,
          onClick: () => api.install(m.id).catch((e) => toast(e.message, true)) }),
        h("a", { class: "bt bt-quiet", href: "#models" }, "Open Models")));
  };
  let last = "", seen = false;
  const update = () => { const m = state.models.find((x) => x.id === id) || model, key = JSON.stringify(m.status); if (key !== last) { last = key; render(); } };
  update();
  // follows the download while on screen; redraws only on a change, so keyboard focus stays
  const tick = setInterval(() => { if (box.isConnected) { seen = true; update(); } else if (seen) clearInterval(tick); }, 1500);
  return box;
}

// ---- errors ---------------------------------------------------------------------------------------------------
const RULES = [ // [test, title, reason when the text is technical, way out]
  [/out of memory|not enough (?:free )?memory|MemoryError/i, "Not enough memory", "Close other apps, or try a smaller size, fewer images or a shorter video.", { label: "Open Monitor", href: "#monitor" }],
  [/not installed|install it from the models/i, "A model is missing", "Install it from the Models screen.", { label: "Open Models", href: "#models" }],
  [/no space left|disk is full|ENOSPC/i, "The disk is full", "Free some space, or choose another folder in Settings.", { label: "Open Settings", href: "#settings" }],
  [/^Stopped\b/i, "Stopped", "", null],
  [/stopped unexpectedly/i, "The app quit during this job", (j) => `${brandName()} quit while making this ${WHAT[j?.kind] || "job"}${made(j)}. Your other results and the queue are safe.`, null, true,
    "Your other results and the queue are safe."], // [5]: the short line, for lists and toasts
  [/could not be read|cannot identify image/i, "This file could not be read", "Try a JPEG or PNG.", null],
  [/content check stopped/i, "FaceFusion's content check stopped this swap", "FaceFusion checks every target before it swaps and refused this one. Nothing was saved. Another target usually works.", null, true],
  [/no face found|no source face/i, "No face found", "Use a photo where the face is clear.", null, true],
];
const WHAT = { image: "image", video: "video", faceswap: "face swap", upscale: "upscale", remove_background: "background removal", avatar: "avatar" };
const made = (j) => { const m = j?.model && modelName(j.model), p = j?.params || {}; const x = [m, p.width && p.height && `${p.width}×${p.height}`].filter(Boolean); return x.length ? ` (${x.join(", ")})` : ""; };
// "Not enough memory to load Qwen-Image 2.1 after waiting 10 minutes. 66 GB needed, 45 GB free. Close other apps, then try again."
// -> {reason: "Waited 10 min for memory to free up; 21 GB more is needed. Close other apps, …", short: "Waited 10 min; 21 GB more is needed."}:
// its own sentence, never cut at the dot in "2.1"
const memoryReason = (text, model) => {
  const waited = /after waiting (\d+) minutes?\.\s*(.*)$/i.exec(text);
  if (!waited) { const r = text.replace(/^Not enough memory.*?\.\s+(?=[A-Z])/, ""); return { reason: r, short: r }; }
  const gb = /(\d+) GB needed, (\d+) GB free/.exec(waited[2]), more = /(\d+) GB more/.exec(waited[2]);
  const need = gb ? `${Math.max(1, gb[1] - gb[2])} GB more is needed` : more ? `${more[1]} GB more is needed` : "";
  if (!need) return { reason: `Waited ${waited[1]} min for memory; ${waited[2]}`, short: `Waited ${waited[1]} min for memory.` };
  const way = model === "qwen-image-2.1" ? "Close other apps, or use Turbo, which needs less." : "Close other apps, then try again.";
  return { reason: `Waited ${waited[1]} min for memory to free up; ${need}. ${way}`, short: `Waited ${waited[1]} min; ${need}.` };
};

export function friendlyError(err, { kind } = {}) {
  kind ??= err?.kind;
  const raw = String(err?.error ?? err?.message ?? err ?? "").trim();
  const prefixed = /^[A-Z]\w*(?:Error|Exception): /.test(raw);
  let reason = raw.replace(/^[A-Z]\w*(?:Error|Exception): /, "").split("\n")[0];
  const technical = prefixed || !reason || /^[a-z]|Traceback|0x[0-9a-f]+|\w+\.\w+\(/.test(reason);
  const rule = RULES.find(([re]) => re.test(raw));
  if (technical || rule?.[4]) reason = (typeof rule?.[2] === "function" ? rule[2](err) : rule?.[2]) || "Something went wrong. The details are in Settings → About → Logs."; // [4]: our words always
  const model = rule === RULES[0] && err?.model && modelName(err.model); // "Not enough memory for Qwen-Image 2.1"
  let short = rule?.[5] || reason;
  if (rule === RULES[0]) ({ reason, short } = memoryReason(reason, err?.model)), (reason ||= rule[2]); // the title says it already
  return { title: rule ? `${rule[1]}${model ? ` for ${model}` : ""}` : `${kindLabel(kind)} didn't finish`, reason, short: short || reason, action: rule?.[3] || null };
}

// R2 "Failures" (r4 #28): the title is always "Didn't finish", the cause and reason its own sentences, Try again first
// (primary), then the job's own way out, then Open Monitor (or the page that fixes it: Models, Settings)
export function errorCard(job, { onRetry, onDismiss, extra = [] } = {}) {
  const { title, reason, action: way } = friendlyError(job);
  const cause = /didn't finish$/.test(title) ? "" : `${title.replace(/[.]$/, "")}.`; // "Not enough memory for Qwen-Image 2.1."
  const out = way && way.href !== "#monitor" ? way : { label: "Open Monitor", href: "#monitor" };
  return h("div", { class: "err-card", role: "alert", "data-job": job?.id || null }, // data-job: the crash note hides behind its own job's card
    h("span", { style: "display:contents", html: ICONS.alert }),
    h("div", {}, h("h3", {}, "Didn't finish"), (cause || reason) && h("p", {}, [cause, reason].filter(Boolean).join(" "))),
    onDismiss && button("quiet", "", { icon: "close", title: "Dismiss", compact: true, onClick: onDismiss }),
    h("div", { class: "err-acts" },
      onRetry && button("primary", "Try again", { compact: true, onClick: onRetry }),
      extra,
      h("a", { class: "bt bt-secondary bt-sm", href: out.href }, out.label)));
}

export async function trashResult(job, index = 0) {
  try {
    const undo = await api.trash(job.id, [index]);
    toast("Moved to the Trash", false, { label: "Undo", run: () => api.untrash(job.id, undo).catch((e) => toast(e.message, true)) });
    return true;
  } catch (e) {
    toast(e.message, true);
    return false;
  }
}

// ---- keyboard -------------------------------------------------------------------------------------------------
export function rovingFocus(container, selector) {
  const items = [...container.querySelectorAll(selector)];
  const cur = items.find((el) => el.tabIndex === 0 && el.dataset.roving) || items.find((el) => el.matches(".sel, [aria-selected='true'], [aria-current]")) || items[0];
  items.forEach((el) => { el.tabIndex = el === cur ? 0 : -1; el.dataset.roving = 1; });
  if (container.dataset.roving) return;
  container.dataset.roving = 1;
  container.addEventListener("keydown", (e) => {
    const all = [...container.querySelectorAll(selector)], i = all.indexOf(e.target);
    if (i < 0) return;
    const top = (el) => Math.round(el.getBoundingClientRect().top); // not offsetTop: items may sit in their own positioned cells
    const row = all.filter((el) => top(el) === top(all[i])).length || 1; // items per row, for ↑ ↓
    const to = e.metaKey || e.ctrlKey || e.altKey ? null : { ArrowRight: i + 1, ArrowLeft: i - 1, ArrowDown: i + row, ArrowUp: i - row, Home: 0, End: all.length - 1 }[e.key]; // ⌘↑ (Reuse settings) is the page's, not a move
    if (to != null) {
      e.preventDefault();
      e.stopPropagation();
      const next = all[Math.max(0, Math.min(all.length - 1, to))];
      all.forEach((el) => (el.tabIndex = el === next ? 0 : -1));
      next.focus();
    } else if ((e.key === "Enter" || e.key === " ") && e.target.tagName !== "BUTTON") {
      e.preventDefault();
      e.target.click();
    }
  });
}

// ---- video player ---------------------------------------------------------------------------------------------
const clock = (s) => { const t = Math.max(0, Math.floor(s || 0)); return `${(t / 60) | 0}:${String(t % 60).padStart(2, "0")}`; };

export function player(video) {
  video.controls = false;
  video.muted = false; // the clip has sound; WebKit's controls showed it unmuted too
  const ctl = (name, title, run) => {
    const b = h("button", { type: "button", class: "pl-btn", title, "aria-label": title }, icon(name));
    b.onclick = (e) => { e.stopPropagation(); run(); };
    return b;
  };
  const toggle = () => (video.paused ? video.play().catch(() => {}) : video.pause());
  const play = ctl("pause", "Pause", toggle);
  const now = h("span", { class: "pl-time" }, "0:00"), end = h("span", { class: "pl-time end" }, "0:00");
  const seek = h("input", { type: "range", class: "pl-seek", min: 0, max: 1000, value: 0, "aria-label": "Position" });
  const sound = ctl("sound", "Mute", () => (video.muted = !video.muted));
  const wrap = h("div", { class: "player" });
  const full = ctl("fullscreen", "Full screen", () => (document.fullscreenElement ? document.exitFullscreen() : (wrap.requestFullscreen?.() ?? video.webkitEnterFullscreen?.())));
  const bar = h("div", { class: "pl-bar", role: "group", "aria-label": "Player", ondblclick: (e) => e.stopPropagation() }, play, now, seek, end, sound, full);
  let dragging = false;
  const show = () => {
    const d = video.duration || 0;
    play.replaceChildren(icon(video.paused ? "play" : "pause"));
    play.title = video.paused ? "Play" : "Pause";
    play.setAttribute("aria-label", play.title);
    sound.replaceChildren(icon(video.muted ? "muted" : "sound"));
    sound.title = video.muted ? "Unmute" : "Mute";
    sound.setAttribute("aria-label", sound.title);
    now.textContent = clock(video.currentTime);
    end.textContent = clock(d);
    if (!dragging && d) seek.value = Math.round((video.currentTime / d) * 1000);
    seek.style.setProperty("--p", `${seek.value / 10}%`);
    seek.setAttribute("aria-valuetext", `${clock(video.currentTime)} of ${clock(d)}`);
  };
  seek.oninput = () => { dragging = true; if (video.duration) video.currentTime = (seek.value / 1000) * video.duration; show(); };
  seek.onchange = () => { dragging = false; };
  for (const ev of ["play", "pause", "timeupdate", "loadedmetadata", "volumechange", "seeked"]) video.addEventListener(ev, show);
  video.addEventListener("click", toggle);
  wrap.append(video, bar);
  show();
  return wrap;
}

// ---- round 2: formats, likeness, failures, the queue, switches, feedback --------------------------------------
const num = (x, digits = 1) => new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(x);
const DAY = { day: "numeric", month: "short" };

export const fmt = {
  duration(s) {
    s = Math.max(0, Number(s) || 0);
    if (s < 1) return "<1 s";
    if (s < 60) return `${Math.round(s)} s`;
    const t = Math.round(s), h$ = (t / 3600) | 0, m = ((t % 3600) / 60) | 0, sec = t % 60;
    if (h$) return m ? `${h$} h ${m} min` : `${h$} h`;
    return sec ? `${m} min ${sec} s` : `${m} min`;
  },
  date(t) {
    const d = t instanceof Date ? t : new Date(t * 1000), now = new Date();
    const time = d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
    const days = Math.round((new Date(now.toDateString()) - new Date(d.toDateString())) / 864e5);
    const day = days === 0 ? "Today" : days === 1 ? "Yesterday"
      : d.toLocaleDateString("en-GB", d.getFullYear() === now.getFullYear() ? DAY : { ...DAY, year: "numeric" });
    return `${day}, ${time}`;
  },
  bytes(n, { memory = false } = {}) {
    const k = memory ? 1024 : 1000, units = ["bytes", "KB", "MB", "GB", "TB"];
    let i = 0, v = Math.max(0, Number(n) || 0);
    while (v >= k && i < units.length - 1) { v /= k; i++; }
    if (i === 0) return v ? "1 KB" : "0 KB"; // a file of a few bytes still reads in KB
    return `${num(v, v >= 10 || i === 1 ? 0 : 1)} ${units[i]}`;
  },
};
console.assert(["2.4 GB", "13 GB", "812 MB", "4 KB"].join() === [2.4e9, 13.3e9, 812e6, 4e3].map((n) => fmt.bytes(n)).join() || new Intl.NumberFormat().format(2.4) !== "2.4", "fmt.bytes");
// How long a job ran (or has run so far): "18 s", "1 min 42 s"; "" before it starts
export const jobTime = (job) => (job?.started ? fmt.duration((job.finished || Date.now() / 1000) - job.started) : "");

// Face match 0-1 (FaceFusion's embedding): >= 0.75 the same person (avatars.LOCK_BELOW), 0.5-0.75 partly, below not
export function likeness(score) {
  if (score == null || !Number.isFinite(score)) return { word: "No face", tone: "neutral", title: "No face was found to compare" };
  const [word, tone] = score >= 0.75 ? ["Strong match", "ok"] : score >= 0.5 ? ["Partly alike", "warn"] : ["Not alike", "err"];
  return { word, tone, title: `Face match ${score.toFixed(2)} · 0.75 or more is a strong match, under 0.5 not alike` };
}

const SCREENS = { image: "Image", video: "Video", faceswap: "Face Swap", avatars: "Avatars" };
export function didntFinish(job) {
  const { title, reason, short, action: way } = friendlyError(job);
  const generic = /didn't finish$/.test(title);
  const what = kindLabel(job.kind), cause = title.replace(/^(Not enough memory) for .*$/, "$1"); // the model is on the card, not in a line
  return { word: "Didn't finish", title, reason, short, action: way,
    line: generic ? title : /^(?:Not enough|A model|The disk|The app quit)/.test(title) ? `${what} didn't finish · ${cause[0].toLowerCase()}${cause.slice(1)}` : title };
}

export function failedToast(job) {
  const { line, short } = didntFinish(job), screen = screenOf(job.kind), prompt = job.params?.prompt || "";
  const body = h("span", { class: "toast-failed" }, h("span", { class: "tf-ic", html: ICONS.alert }),
    h("span", {}, h("b", {}, line), (short || prompt) && h("small", { title: [short, prompt].filter(Boolean).join(" ") }, [short, prompt].filter(Boolean).join(" "))));
  toast(body, true, SCREENS[screen] ? { label: `Open ${SCREENS[screen]}`, run: () => (location.hash = screen) } : null);
}

// Older records say "Face lock skipped: …" or "Face lock: Tomas was not found in the picture"
// index: that output's own note (params.face_lock_notes, by index; older jobs have only the run's first note)
export function faceLockNote(job, index) {
  const all = job?.params?.face_lock_notes;
  const n = Array.isArray(all) && index != null ? all[index] : job?.params?.face_lock_note;
  if (!n) return "";
  if (n.startsWith("Face not locked")) return n;
  const found = /^Face lock: (.*)$/.exec(n);
  if (found) return `Face not locked · ${found[1]}`;
  return `Face not locked · ${/content|exit 3/i.test(n) ? "FaceFusion's content check stopped it" : /no (?:source )?face/i.test(n) ? "no face found" : "FaceFusion stopped before it finished"}`;
}
// "Face not locked · FaceFusion stopped early. Kept as drawn." (r4 #29): what happened and what you got, one sentence each
const LOCK_WHY = [[/content check/i, "FaceFusion's content check refused it"], [/no face found/i, "No face was found"],
  [/not enough memory/i, "Not enough memory for FaceFusion"], [/was not found in the picture/i, null], [/./, "FaceFusion stopped early"]];
export function lockSentence(job, index) {
  const said = faceLockNote(job, index).replace(/^Face not locked · /, "");
  if (!said) return "";
  return `Face not locked · ${LOCK_WHY.find(([re]) => re.test(said))[1] || said}. Kept as drawn.`;
}
export const faceLockLine = (job) => { const n = lockSentence(job); return n ? h("p", { class: "lock-note", role: "note" }, icon("alert"), h("span", {}, n)) : null; };

// The server's run order (state.waiting) when it has been read, else oldest first
const waitingJobs = () => {
  const q = [...state.jobs.values()].filter((j) => j.state === "queued");
  const at = (j) => { const i = state.waiting.indexOf(j.id); return i < 0 ? Infinity : i; };
  return q.sort((a, b) => at(a) - at(b) || a.created - b.created);
};
export const waitingIndex = (job) => waitingJobs().findIndex((j) => j.id === job.id) + 1;
// "the Image run (3 pictures)", "the Video job": what a waiting job starts after, never "Image 1 of 3" (R4 #93)
export function runName(job) {
  const n = job.params?.count || 1;
  return `the ${kindLabel(job.kind)} ${n > 1 ? `run (${n} ${job.kind === "image" ? "pictures" : "files"})` : "job"}`;
}
console.assert(runName({ kind: "image", params: { count: 3 } }) === "the Image run (3 pictures)" && runName({ kind: "video", params: {} }) === "the Video job", "runName");
export const waitingCount = (screen) => waitingJobs().filter((j) => !screen || screenOf(j.kind) === screen).length;
// A new job's place before it is sent, for the make lines and the toast (R2: one number, "Waiting #n"): "" when the Mac is free
export const queueLine = () => [...state.jobs.values()].some((j) => j.state === "running" || j.state === "queued") ? `Joins the queue · Waiting #${waitingCount() + 1}` : "";

export function stopButton(job, { title, compact = true, attrs = {} } = {}) {
  return button("secondary", "Stop", { icon: "stop", compact, attrs,
    title: title || (job.state === "queued" ? "Take this job out of the queue" : `Stop this ${kindLabel(job.kind).toLowerCase()}`),
    onClick: (e) => { e.stopPropagation(); api.cancel(job.id).catch((err) => toast(err.message, true)); } });
}

export function switchRow({ label, effect, checked, onChange, disabled, reason, key } = {}) {
  const input = h("input", { type: "checkbox", role: "switch", checked: !!checked, disabled: !!disabled, "data-fk": key || null });
  const id = `sw-${Math.random().toString(36).slice(2, 8)}`;
  const text = h("span", { class: "sw-text" }, h("b", { id }, label), effect && h("small", {}, effect),
    disabled && reason && h("small", { class: "sw-why" }, reason));
  input.setAttribute("aria-labelledby", id);
  if (onChange) input.onchange = () => onChange(input.checked, input);
  const row = h("label", { class: `switch-row${disabled ? " off" : ""}` }, text, h("span", { class: "switch" }, input, h("i")));
  row.input = input;
  return row;
}

// quiet: put it back after a re-render without announcing it again; ms: how long it stays
export function savedTick(el, { ms = 2000, quiet = false } = {}) {
  if (!el) return;
  const control = el.matches("input, select, textarea, button, .switch, .seg");
  let tick = (control ? el.parentElement : el)?.querySelector(":scope > .saved-tick");
  if (!tick) {
    tick = h("span", { class: "saved-tick", role: "status", "aria-live": "polite" }, quiet ? "✓ Saved" : "");
    control ? el.after(tick) : el.append(tick);
  }
  if (!quiet) { tick.textContent = ""; requestAnimationFrame(() => (tick.textContent = "✓ Saved")); } // a change of text: heard once
  clearTimeout(tick.timer);
  tick.timer = setTimeout(() => (tick.textContent = ""), ms);
}

export const closeEsc = (onClick, { title = "Close (esc)", cls = "" } = {}) =>
  button("secondary", "Close", { icon: "close", kbd: "esc", cls: `close-esc${cls ? ` ${cls}` : ""}`, title, onClick });
