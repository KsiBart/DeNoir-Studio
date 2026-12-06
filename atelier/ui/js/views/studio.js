// The shared two-column layout: a controls column (built by each view) and a canvas showing the
// selected result, the progress of the running job, and a strip of this kind's recent results.

import { api, avatarOf, jobsOf, likeness, MAX_TEAM, screenOf, state, subscribe, teamOf } from "../store.js";
import { button, didntFinish, errorCard, faceLockLine, faceLockNote, lockSentence, switchRow, icon, ICONS, kindLabel, likeness as inWords, modelName, openMenu, pill, player, resultToolbar, rovingFocus, statusLine, stopButton, trashResult, waitingIndex } from "../kit.js";
import { newAvatar, showAvatar } from "./avatars.js";
import { duration, h, isVideo, lightbox, media, pct, toast } from "../ui.js";
import { openCompare } from "./compare.js";
import { extendButton } from "./extend.js";
import { openQueue } from "./queue.js";

const EMPTY = {
  image: ["Describe an image", "Write a prompt on the left and press Generate. Everything runs on this Mac."],
  video: ["Make a short video", "Write a scene, or add a start image to animate it. Videos include sound."],
};

let toOpen = null; // a result the Gallery asked to open here

// Opens a result in its own screen: shown on the canvas, its prompt and settings filled in on the left.
let toUse = null; // a result another screen sent here as an input

// Start a new job from a result: it becomes Video's start image, Image's start image (refine), Image's photo to
// edit ("edit": an instruction keeps everything else; an edited result can be edited again), or Face Swap's target.
export async function useIn(kind, job, index = 0) {
  const { name } = await api.useResult(job.id, index);
  const p = job.params;
  const screen = kind === "edit" ? "image" : kind;
  toUse = { kind: screen, input: kind === "faceswap" ? { target: name }
    : kind === "video" ? { image: name, aspect: (p.width || 1) / (p.height || 1), prompt: "" }
    : kind === "edit" ? { edit_image: name, image: null, prompt: "" }
    : { image: name, strength: 0.55, prompt: p.prompt || "", width: p.width, height: p.height }, from: { job, index } };
  if (location.hash === `#${screen}`) window.dispatchEvent(new HashChangeEvent("hashchange"));
  else location.hash = screen;
}

// What can be done with output `index` of a finished run. Each returns a click handler.
const handoff = (kind, job, index, onGo) => async (e) => { e?.stopPropagation(); onGo?.(); try { await useIn(kind, job, index); } catch (err) { toast(err.message, true); } };
const upscale = (job, index, scale) => async (e) => {  // starts at once, stays on this screen; the result joins the Image strip
  e?.stopPropagation();
  try {
    const { name } = await api.useResult(job.id, index);
    await api.submit("upscale", "seedvr2-7b", { image: name, scale, prompt: job.params.prompt || "" });
    toast(`Upscaling ×${scale}…`);
  } catch (err) {
    toast(/not installed/.test(err.message) ? "Install SeedVR2 7B in Models to upscale" : err.message, true);
  }
};
const removeBg = (job, index) => async (e) => {  // like upscale: a new transparent PNG joins the Image strip
  e?.stopPropagation();
  try {
    const { name } = await api.useResult(job.id, index);
    await api.submit("remove_background", "birefnet", { image: name, prompt: job.params.prompt || "" });
    toast("Removing the background…");
  } catch (err) {
    toast(/not installed/.test(err.message) ? "Install BiRefNet in Models to remove backgrounds" : err.message, true);
  }
};

// The result toolbar's buttons and ⋯ items on each screen (the ux2 boards 1, 2 and 3): the common actions as buttons,
// the rarer ones in ⋯, Move to Trash last.
// Every action on output `index`, by name; onGo runs before a hand-off to another screen (the lightbox closes).
function actionsFor(screen, job, index, onReuse, onGo) {
  const on = () => !!(state.jobs.get(job.id) || job).params.favourite;
  return {
    up2: { label: "Upscale ×2", icon: "upscale", title: "Upscale to twice the size, adding detail", run: upscale(job, index, 2) },
    up4: { label: "Upscale ×4", icon: "upscale", title: "Upscale to four times the size (long side at most 4096 px)", run: upscale(job, index, 4) },
    bg: { label: "Remove background", icon: "cutout", title: "Keep the subject, make the background transparent (a new PNG)", run: removeBg(job, index) },
    animate: { label: "Animate in Video", icon: "animate", title: "Start a video from this image", run: handoff("video", job, index, onGo) },
    edit: { label: "Edit in Image…", icon: "edit", title: "Change one thing by instruction (\"at night\", \"add a hat\"): the rest of the picture stays as it is", run: handoff("edit", job, index, onGo) },
    refine: { label: "Refine in Image", icon: "refine", title: "Image to image: redraw the whole picture from its prompt, loosely keeping its layout and colours", run: handoff("image", job, index, onGo) },
    swap: state.features?.face_swap !== false && { label: screen === "faceswap" ? "Use as the next target" : "Use in Face Swap", icon: "swap", title: "Use as the face swap target", run: handoff("faceswap", job, index, onGo) },
    reuse: onReuse && { label: "Reuse settings", icon: "reuse", title: "Put this result's prompt and settings back on the left", run: () => onReuse(job) },
    // one action model per result (R4 #8): Open large · Space, hand-offs, then Favourite, Download, Show in Finder, Move to Trash
    fav: { get label() { return on() ? "Remove from Favourites" : "Add to Favourites"; }, icon: "heart", kbd: "⌘L", run: () => api.favourite(job.id, !on()).catch((e) => toast(e.message, true)) }, // read when the menu opens
    large: { label: "Open large", icon: "fullscreen", kbd: "Space", title: "The result large, with its details (Space on the picture or its tile)", run: () => lightbox(job, { onReuse, index }) },
    finder: { label: "Show in Finder", icon: "finder", run: () => api.reveal(job.id).catch((e) => toast(e.message, true)) },
    copy: job.params.prompt && { label: "Copy prompt", icon: "copy", run: () => navigator.clipboard.writeText(plainPrompt(job.params)).then(() => toast("Prompt copied"), (e) => toast(e.message, true)) },
  };
}

// actions(job, index, a): a screen's own buttons and ⋯ items from these (Face Swap); a.extend() -> [button, popover].
function resultActions(screen, job, index, onReuse, actions) {
  const video = isVideo(job.outputs[index] || "");
  const a = { ...actionsFor(screen, job, index, onReuse), extend: () => extendButton(job, index) };
  if (actions) return actions(job, index, a);
  if (video) return screen === "faceswap" ? { buttons: [a.swap], more: () => [a.large, "-", a.fav, a.finder, a.reuse] } : { buttons: [a.reuse], more: () => [a.large, "-", a.swap, "-", a.fav, a.finder, a.copy] };
  const [extend, pop] = extendButton(job, index);
  // Image (board 1-result-toolbar): change this picture | make something new, ⋯ with shortcuts, Download last
  const up = button("secondary", "Upscale", { icon: "upscale", title: "Upscale ×2 or ×4", attrs: { "aria-haspopup": "menu", "aria-expanded": "false" } });
  up.append(icon("chevron"));
  up.classList.add("has-caret");
  let upMenu = null;
  up.onclick = (e) => { e.stopPropagation(); if (up.getAttribute("aria-expanded") === "true") upMenu?.close(true); else upMenu = openMenu(up, [a.up2, a.up4]); };
  const p = job.params, seed = typeof p.seed === "number" && !p.extend ? p.seed + nth(job.outputs[index] || "") : null;
  // every button keeps its label (R4 #32); on a narrow canvas (1280 px windows) Remove background moves into ⋯
  const bg = button("secondary", a.bg.label, { icon: a.bg.icon, title: a.bg.title, onClick: a.bg.run, cls: "bt-low" });
  const derived = job.kind !== "image" || !!p.extend; // an upscale, cut-out or extend: no settings of its own to reuse (R4 #84)
  return { buttons: [up, bg, extend, h("span", { class: "bar-sep", "aria-hidden": "true" }), a.edit, a.animate],
    after: [pop],
    more: () => [a.large, "-", { ...a.refine, kbd: "⌘R" }, a.swap, !bg.offsetParent && a.bg, "-",
      a.fav, { ...a.finder, kbd: "⌥⌘R" }, a.copy && { ...a.copy, kbd: "⇧⌘C" }, !derived && a.reuse && { ...a.reuse, kbd: "⌘↑" }],
    caption: derived ? derivedCaption(job, index) : [plainPrompt(p), modelName(job.model), p.width && p.height && `${p.width}×${p.height}`, seed != null && `seed ${seed}`, duration(job)].filter(Boolean) };
}
// R4 #84: a derived result says what was done and from what, in the R2 caption order:
// "Extended to 21:9 · from “Cinematic photo…” · Qwen-Image 2.1 · 2389×1024 · 5 s"
const pixelsSeen = new Map();
function pixels(path) { // the file's own size: derived jobs carry no width or height
  const el = h("span", {}, pixelsSeen.get(path) || "");
  if (!pixelsSeen.has(path)) { const im = new Image(); im.onload = () => { pixelsSeen.set(path, `${im.naturalWidth}×${im.naturalHeight}`); el.textContent = pixelsSeen.get(path); }; im.src = `/outputs/${path.split("/").map(encodeURIComponent).join("/")}`; }
  return el;
}
function derivedCaption(job, index) {
  const p = job.params, src = p.extend ? p.source_prompt : p.prompt, cut = (t) => (t.length > 48 ? `${t.slice(0, 46).trimEnd()}…` : t);
  const what = p.extend ? (p.extend.shape === "margin" ? "Extended on all sides" : `Extended to ${p.extend.shape}`)
    : job.kind === "upscale" ? `Upscaled ×${p.scale_used || p.scale || 2}` : job.kind === "remove_background" ? "Background removed" : kindLabel(job.kind);
  return [what, src && `from “${cut(plainPrompt({ ...p, prompt: src }))}”`, modelName(job.model), pixels(job.outputs[index] || ""), duration(job)].filter(Boolean);
}
// The lightbox's two groups (board 1-lightbox-details): the same words and icons as the result toolbar
export function lightboxActions(job, index = 0, onGo) {
  const a = actionsFor("", job, index, null, onGo);
  const b = (x) => x && button("secondary", x.label, { icon: x.icon, title: x.title, onClick: x.run });
  if (isVideo(job.outputs[index] || "")) return { change: [], make: [b(a.swap)].filter(Boolean) };
  const [extend] = extendButton(job, index);
  return { change: [b(a.up2), b(a.up4), b(a.bg), extend], make: [b(a.edit), b(a.animate), job.kind !== "faceswap" && b(a.refine), b(a.swap)].filter(Boolean) };
}
// output n of a run is saved as <job id>-n.png (engines.output_path): its seed is the run's seed + n
export const nth = (path) => Number(/-(\d+)\.\w+$/.exec(path)?.[1] || 0);
// "⇧⌘C" for a key press, to run the ⋯ item that shows that shortcut
const KEYS = { ArrowUp: "↑", ArrowDown: "↓", Backspace: "⌫", Enter: "↩" };
const combo = (e) => `${e.shiftKey ? "⇧" : ""}${e.altKey ? "⌥" : ""}${e.metaKey ? "⌘" : ""}${KEYS[e.code] || e.code.replace(/^Key|^Digit/, "")}`;

const dismissed = new Set(); // failed jobs whose error card was closed, for this window
export const RETRY_DROP = ["identity", "face_lock_note", "face_lock_notes", "extend_note", "duration", "favourite", "long_note", "kept_clips", "segments"]; // written by the run, not settings

export function openInStudio(job, index = 0) {
  toOpen = { job, index };
  location.hash = screenOf(job.kind);
}

// "Original" shape: the start image's aspect ratio at about `pixels`, on the engine's grid [multiple, min side, max side].
// Only shows the size: the server computes it again (engines.fit) when a job has shape "original". Keep both alike.
export function fit(aspect, pixels, [step, lo, hi]) {
  const w = Math.sqrt(pixels * aspect), h = Math.sqrt(pixels / aspect);
  const k = Math.min(hi / Math.max(w, h), Math.max(lo / Math.min(w, h), 1));
  return [w, h].map((v) => Math.max(lo, Math.min(hi, Math.round((v * k) / step) * step)));
}

// Width / height of an uploaded picture as shown (WebKit applies the EXIF rotation of phone photos).
export const aspectOf = (name) => new Promise((ok, fail) => {
  const img = new Image();
  img.onload = () => ok(img.naturalWidth / img.naturalHeight);
  img.onerror = fail;
  img.src = `/uploads/${encodeURIComponent(name)}`;
});

// Copies a finished job's settings into a view's form. A missing value (no start image) clears the field;
// a missing number keeps the form's own value. sizes: the view's shape presets, to light the right chip (or Original).
export function restore(form, params, sizes = {}) {
  for (const [k, v] of Object.entries(params)) if (k in form && (v != null || typeof form[k] !== "number")) form[k] = v ?? (k === "seed" ? "" : v);
  if (!("ratio" in form)) return;
  if (form.image && (params.shape === "original" || (form.ratio === "Original" && params.width == null))) {  // an example without a size keeps Original
    if (params.shape === "original") form.aspect = form.width / form.height; // the job's size already follows its image
    form.ratio = "Original";
  } else form.ratio = Object.keys(sizes).find((r) => sizes[r][0] === form.width && sizes[r][1] === form.height) || "";
}

// `look` (or the same names as options, Face Swap) lets a screen draw parts of the canvas its own way (Video, ux2 board 2); each falls back to the shared one:
//   empty() -> element | null      the stage with nothing to show (a missing-model card)
//   busy(job) -> element | null    the stage while a run without outputs works or waits (its draft frame)
//   progress(job, {others, position}) -> element | null   the progress card
//   preview(job) -> url | null     the picture behind a running tile's percentage
//   meta(job) -> text              a tile's badge ("▶ 5 s · 16:9"); its age moves to the tooltip
//   caption(job, index) -> [first, ...rest]   the result toolbar's caption
//   player: true                   videos get the Mac-style player bar (kit.js player) instead of WebKit's controls
//   note(job) -> element | null      a line above the result's buttons (Video: why a long video is shorter)
//   stripEmpty: text               what the empty strip says
//   failed(job) -> bool            a run with no output that gets its own "Didn't finish" tile and frame (Video, R2 V1):
//                                  selecting it shows busy(job) with the error card on it ([data-notes] in busy's element)
//   failTile(job, {sel, pick}) -> element   that tile;  errorNote(job) -> element | null   a line added to its error card
//   slim(job) -> element | null    a run you are not watching, as one line above the toolbar instead of the card (R2 V2)
//   bar(job) -> element            the toolbar under busy(job) (a run without a clip: caption, Reuse settings, Remove)
// Face Swap's own options: actions (its result toolbar, see resultActions); tile(job) -> {info: [nodes], label} for its
// strip tiles (instead of the age · model badge); line({sel, running, active, waiting}) -> a slim line under the picture
// instead of the floating progress card; busy and empty as in look; failure(job) -> [buttons] | null: a failed run's own
// way out on its error card, instead of Try again (Face Swap: "Choose another target").
// overlay: an element kept over the canvas across renders (the prompt helper's compare card, views/enhance.js).
export function studio(kind, controls, { onReuse, onInput, cleanup, look = {}, actions, tile, busy, line, empty, overlay, failure } = {}) {
  look = { empty, busy, ...look };
  // a run that didn't finish has its own tile and, selected, its card where the result would be (r4 #28); Video brings its own
  const failedRun = look.failed || ((j) => j.state === "error" && !j.outputs.length && !/^Stopped\b/.test(j.error || "") && !dismissed.has(j.id));
  const failTile = look.failTile || defaultFailTile;
  const frameOf = (j) => (!look.failed && failedRun(j) ? failFrame(j) : look.busy?.(j));
  const opened = toOpen && screenOf(toOpen.job.kind) === kind ? toOpen : null;
  const input = toUse?.kind === kind ? toUse.input : null;
  const from = input && screenOf(toUse.from.job.kind) === kind ? toUse.from : null; // Refine / Edit in Image: the picture used stays on the stage
  toOpen = toUse = null;
  // What the canvas shows: a run and one of its images, flipped with ‹ › and ← →. While an image run renders, the
  // last slide is its live preview (`live`): the picture sharpening step by step, followed until you flip away.
  const first = opened || from;
  let selected = { id: first?.job.id || jobsOf(kind).find((j) => j.outputs.length)?.id, i: first?.index || 0, live: false };
  const started = new Set(); // running jobs already brought to the canvas
  const liveImg = h("img", { class: "result live", alt: "Live preview" });
  liveImg.onload = () => liveImg.classList.add("ready");
  const stage = h("div", { class: "stage" });
  const bar = h("div", { class: "result-slot" }); // the result toolbar, under the picture
  const notes = h("div", { class: "stage-notes" }); // the error card
  const prog = h("div", { class: "prog-slot" }); // the progress row, under the picture on every screen, never over it (R4 #31)
  const strip = h("div", { class: "strip", role: "listbox", "aria-label": "Results", "aria-orientation": "horizontal" });
  strip.addEventListener("keydown", (e) => { // Quick Look: Space on a focused tile opens its result large (↩ still picks it); before rovingFocus's handler
    const j = e.key === " " && e.target.matches?.(".thumb") ? state.jobs.get(e.target.dataset.id) : null;
    if (j?.outputs.length) { e.preventDefault(); e.stopImmediatePropagation(); lightbox(j, { onReuse, index: 0 }); }
  });
  let shown = null; // the result on the canvas, kept across renders: a playing video must not restart
  let tools = null; // its toolbar, kept while the result and its state stay: an open menu or focus survives progress ticks
  const thumbs = new Map(); // strip pictures by path, kept across renders for the same reason
  const thumb = (path) => thumbs.get(path) || thumbs.set(path, media(path)).get(path);
  const hasLive = (job) => job?.kind === "image" && job.state === "running" && loading(job) == null; // step previews, once the model is loaded
  const slides = (job) => (job?.outputs.length || 0) + (hasLive(job) ? 1 : 0);
  const flip = (d) => {
    const job = state.jobs.get(selected.id), n = slides(job);
    if (n < 2) return;
    const cur = selected.live ? job.outputs.length : selected.i;
    const i = (cur + d + n) % n;
    selected = { id: job.id, i, live: hasLive(job) && i === job.outputs.length };
    render();
  };
  const keys = (e) => {
    if (e.target.closest("input, textarea, select, .menu, dialog") || document.querySelector(".lightbox")) return;
    const tile = e.target.closest(".strip") && e.target.closest(".thumb"); // the strip's arrows move focus; ⌘ keys act on the shown picture's tile
    if (e.target.closest(".strip") && (!e.metaKey || tile?.dataset.id !== tools?.job?.id)) return;
    if (e.key === "ArrowLeft" && !tile) flip(-1);
    if (e.key === "ArrowRight" && !tile) flip(1);
    if (e.key === "Backspace" && e.metaKey && tools?.job && !["running", "queued"].includes(tools.job.state)) { e.preventDefault(); trashResult(tools.job, tools.index); }
    const it = e.metaKey && (typeof tools?.more === "function" ? tools.more() : tools?.more)?.find((x) => x?.kbd && x.kbd === combo(e)); // ⋯ items read when it opens (Video)
    if (it) { e.preventDefault(); it.run(); }
  };
  document.addEventListener("keydown", keys);
  const previewUrl = (job) => `/api/jobs/${job.id}/preview?s=${encodeURIComponent(job.stage || "")}`;

  const render = () => {
    const jobs = jobsOf(kind);
    const picked = state.jobs.get(selected.id); // a run stopped or failed with nothing to show gives the stage back to the last result
    const sel = picked && (picked.outputs.length || ["running", "queued"].includes(picked.state) || failedRun(picked)) ? picked : jobs.find((j) => j.outputs.length);
    const mine = sel && sel.id === selected.id; // `sel &&`: with no done jobs both ids are undefined and === would pass
    const live = mine && hasLive(sel) && (selected.live || selected.i >= sel.outputs.length);
    const at = live ? sel.outputs.length : mine ? Math.min(selected.i, Math.max(0, sel.outputs.length - 1)) : 0;
    // the job actually running (the one you are watching first), else the next in line; the rest are counted
    const active = jobs.filter((j) => j.state === "running");
    const waiting = jobs.filter((j) => j.state === "queued");
    const running = [...active, ...waiting].find((j) => j.id === sel?.id) || active.at(-1) || waiting.at(-1); // a selected waiting tile gets its own card and Stop
    const n = slides(sel);
    const focused = document.activeElement;
    const refocus = [notes, prog, stage, bar].some((x) => x.contains(focused)) ? focused.dataset.act : strip.contains(focused) ? focused.dataset.id : null;
    const barFocus = bar.contains(focused) && (focused.getAttribute("aria-label") || focused.textContent); // a rebuilt toolbar (after Move to Trash) keeps keyboard focus
    stage.replaceChildren();
    let toolKey = null, busyShown = false;
    if (live) {
      const { width = 1024, height = 1024 } = sel.params;
      liveImg.style.cssText = `aspect-ratio:${width}/${height}; width:min(100cqw, calc(100cqh * ${width / height}))`;
      if (liveImg.dataset.src !== previewUrl(sel)) { liveImg.dataset.src = liveImg.src = previewUrl(sel); }
      stage.append(liveImg);
    } else if (sel?.outputs?.length) {
      const key = `${sel.id}/${at}/${sel.outputs[at]}`;
      if (shown?.key !== key) {
        const vid = look.player && isVideo(sel.outputs[at]);
        const m = media(sel.outputs[at], { controls: !vid, large: true });
        m.classList.add("result");
        if (sel.kind === "remove_background") m.classList.add("cutout");
        m.ondblclick = () => lightbox(sel, { onReuse, index: at });
        if (!vid && !isVideo(sel.outputs[at])) { // Quick Look: Space (or ↩) on the focused picture opens it large; a video keeps Space for play
          Object.assign(m, { tabIndex: 0, onkeydown: (e) => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); lightbox(sel, { onReuse, index: at }); } } });
          m.setAttribute("aria-label", `${plainPrompt(sel.params) || "Result"} · Space opens it large`);
        }
        shown = { key, els: [vid ? player(m) : m] };
      }
      stage.append(...shown.els);
      toolKey = `${key}/${sel.state}`;
      if (tools?.key !== toolKey) {
        const busy = sel.state === "running" || sel.state === "queued";
        const acts = resultActions(kind, sel, at, onReuse, actions);
        const el = resultToolbar(sel, { index: at, ...acts, caption: look.caption?.(sel, at) || acts.caption,
          trash: { run: () => trashResult(sel, at), disabled: busy, title: busy ? "Wait for the run to finish" : null } });
        // an avatar's result gets the lock card (why, Try again, Show log); any other skipped lock the one-line note (R2 FaceFusion)
        const lockNote = lockCard(sel, at) || look.note?.(sel); // look.note: a screen's own line (Video: a long video stopped early)
        if (lockNote) el.insertBefore(lockNote, el.querySelector(".result-acts"));
        shown.els[0].oncontextmenu = (e) => { e.preventDefault(); el.querySelector("[aria-haspopup=menu]").openAt(e.clientX, e.clientY); };
        tools = { key: toolKey, el, job: sel, index: at, more: acts.more };
      }
    } else if (mine && (["running", "queued"].includes(sel.state) || failedRun(sel)) && frameOf(sel)) {
      stage.append(frameOf(sel));
      busyShown = true;
    } else {
      const [title, text] = EMPTY[kind] || ["", ""];  // a screen with its own empty state (Face Swap) has no entry here
      stage.append(look.empty?.() || h("div", { class: "empty" }, h("img", { src: "brand/logo.svg" }), h("h2", {}, title), h("p", {}, text)));
    }
    if (sel && (n > 1 || live))
      stage.append(...[
        n > 1 && h("button", { class: "nav-arrow prev", title: "Previous (←)", onclick: () => flip(-1) }, "‹"),
        n > 1 && h("button", { class: "nav-arrow next", title: "Next (→)", onclick: () => flip(1) }, "›"),
        h("div", { class: "counter" }, live
          ? `Live preview · image ${sel.outputs.length + 1} of ${sel.params.count || 1}`
          : `${at + 1} / ${sel.outputs.length}${hasLive(sel) ? " · more rendering" : ""}`),
      ].filter(Boolean)); // Element.append would print false as text
    if (!toolKey) tools = null;
    const slim = running && running.id !== sel?.id && look.slim?.(running);
    const barKids = [slim, tools?.el || (busyShown && look.bar?.(sel)), line?.({ sel, running, active, waiting })].filter(Boolean); // the same toolbar stays put: its focus (the Extend panel's field) survives
    if (barKids.length !== bar.children.length || barKids.some((x, i) => bar.children[i] !== x)) bar.replaceChildren(...barKids);
    if (barFocus && !bar.contains(document.activeElement)) [...bar.querySelectorAll("button, a")].find((x) => (x.getAttribute("aria-label") || x.textContent) === barFocus)?.focus();
    // a failed run says why in a card that stays until closed (or the next run of this screen)
    // only the selected run's: on its own frame, or under a run that made some of its pictures before it failed
    const failed = mine && sel.state === "error" && !/^Stopped\b/.test(sel.error || "") && !dismissed.has(sel.id) && (busyShown || sel.outputs.length) ? sel : null;
    const close = (j) => () => { dismissed.add(j.id); render(); };
    const retry = (j, model = j.model) => async () => {
      const params = Object.fromEntries(Object.entries(j.params).filter(([k]) => !RETRY_DROP.includes(k)));
      try { await api.submit(j.kind, model, params); close(j)(); } catch (e) { toast(e.message, true); }
    };
    // out of memory with the full image model: the same job on Turbo, when it is installed
    const lighter = (j) => j.model === "qwen-image-2.1" && /memory/i.test(j.error || "") && state.models.find((m) => m.id === "qwen-image-2.1-turbo")?.status.state === "installed"
      ? [button("secondary", "Use Turbo", { compact: true, title: "Run the same job on Qwen-Image 2.1 Turbo: less memory, faster", onClick: retry(j, "qwen-image-2.1-turbo") })] : [];
    // waiting: every screen's queued jobs but the one on this card, the same count as the sidebar's "n waiting ›"
    const others = running && [...state.jobs.values()].filter((j) => j.state === "queued" && j.id !== running.id).length;
    notes.replaceChildren(...[
      failed && ((own) => withNote(errorCard(failed, { onDismiss: close(failed), onRetry: own ? null : retry(failed), extra: own || lighter(failed) }), look.errorNote?.(failed)))(failure?.(failed)),
    ].filter(Boolean));
    prog.replaceChildren(...[running && !line && !slim && (look.progress?.(running, { others, position: waiting.length - waiting.indexOf(running) })
      || progressCard(running, others, waiting.length - waiting.indexOf(running)))].filter(Boolean));
    (stage.querySelector("[data-notes]") || stage).append(notes);
    if (refocus) [notes, prog, stage, bar].map((x) => x.querySelector(`[data-act="${refocus}"]`)).find(Boolean)?.focus();
    strip.replaceChildren(
      ...jobs.slice(0, 40).flatMap((j) => {
        const busy = j.state === "running" || j.state === "queued";
        const pick = () => { selected = { id: j.id, i: 0, live: hasLive(j) && !j.outputs.length }; onReuse?.(j); render(); };
        if (!tile && !j.outputs.length && j.state === "queued") { // a waiting tile says what and where in line: "#1 · 2 images"
          const n = waitingIndex(j), what = waitingWhat(j);
          return [h("div", { class: `thumb pending waiting${j.id === sel?.id ? " sel" : ""}`, onclick: pick, role: "option", "aria-selected": String(j.id === sel?.id), "data-id": j.id, "aria-label": `${what} · Waiting #${n}` },
            n > 0 && h("span", { class: "q-pos" }, `Waiting #${n}`), icon(j.kind === "video" ? "video" : j.kind === "faceswap" ? "face" : "image"), h("span", { class: "q-what" }, what))];
        }
        if (!j.outputs.length && failedRun(j)) return [failTile(j, { sel: j.id === sel?.id, pick })];
        if (!j.outputs.length)
          return busy ? [h("div", { class: `thumb pending${j.id === sel?.id ? " sel" : ""}`, onclick: pick, role: "option", "aria-selected": String(j.id === sel?.id), "data-id": j.id, "aria-label": tile?.(j).label || `${kindLabel(j.kind)} · ${j.state === "queued" ? "waiting" : "running"}` },
            (hasLive(j) || look.preview?.(j)) && h("img", { src: look.preview?.(j) || previewUrl(j), alt: "", onerror: (e) => e.target.remove() }),
            h("span", {}, j.state === "queued" ? "Queued" : loading(j) != null ? ["Loading", h("small", {}, pct(loading(j)))] : pct(j.progress)), tile?.(j).info)] : [];
        // one tile per run: several images stack, a run still rendering shows its progress on top
        return [h("div", { class: `thumb${j.outputs.length > 1 ? " stack" : ""}${j.id === sel?.id ? " sel" : ""}${j.kind === "remove_background" ? " cutout" : ""}`,
          title: [j.params.prompt, `${ago(j.finished || j.created)}${ago(j.finished || j.created) === "now" ? "" : " ago"}`, modelName(j.model)].filter(Boolean).join(" · "), // the model whole here and in the caption, never cut on the tile (R4 #33)
          role: "option", "aria-selected": String(j.id === sel?.id), "data-id": j.id, "aria-label": tile?.(j).label || j.params.prompt || kindLabel(j.kind),
          onclick: pick, ondblclick: () => lightbox(j, { onReuse, index: 0 }) },
          thumb(j.outputs[0]),
          j.id === sel?.id && h("span", { class: "check", "aria-label": "Shown" }),
          tile && tile(j).info,
          badge(j),
          // the bottom row: age · model; on a run of several the 28 px "Compare n" button takes the row instead (G2)
          h("span", { class: "thumb-foot" }, !busy && h("span", { class: "badge meta" }, look.meta?.(j) || ago(j.finished || j.created))),
          j.outputs.length > 1 && (busy ? h("span", { class: "count" }, j.outputs.length)
            : button("secondary", `Compare ${j.outputs.length}`, { compact: true, cls: "compare-btn", title: "Compare this run's images side by side", onClick: (e) => { e.stopPropagation(); openCompare(j); } })),
          busy && h("span", { class: "live" }, pct(j.progress)))];
      }),
    );
    if (!strip.children.length && look.stripEmpty) strip.append(h("p", { class: "strip-empty" }, look.stripEmpty));
    fade();
    rovingFocus(strip, ".thumb");
    if (refocus && strip.querySelector(`.thumb[data-id="${refocus}"]`)) {
      const t = strip.querySelector(`.thumb[data-id="${refocus}"]`);
      strip.querySelectorAll(".thumb").forEach((x) => (x.tabIndex = x === t ? 0 : -1));
      t.focus();
    }
  };

  // a right-edge fade while more tiles sit past the edge (R4 #33)
  const fade = () => strip.classList.toggle("more-right", strip.scrollLeft + strip.clientWidth < strip.scrollWidth - 4);
  strip.addEventListener("scroll", fade, { passive: true });
  new ResizeObserver(fade).observe(strip);
  const off = subscribe((what) => {
    if (what?.finished?.kind === kind) {
      const j = what.finished;
      if (j.outputs.length && (j.state === "done" || selected.id === j.id))  // land on the image that just finished
        selected = { id: j.id, i: selected.id === j.id ? j.outputs.length - 1 : 0, live: false };
      else if (failedRun(j) && selected.id !== j.id) { // watching another run: say so, its card is one click away
        const { line, reason } = didntFinish(j);
        toast(reason ? `${line}. ${reason}` : line, true, { label: "Show", run: () => { selected = { id: j.id, i: 0, live: false }; render(); } });
      }
    }
    for (const j of jobsOf(kind))  // a run that starts: watch it at once (live preview, then each image), stop it early if you like
      if (j.state === "running" && !started.has(j.id)) {
        started.add(j.id);
        selected = { id: j.id, i: j.outputs.length, live: hasLive(j) };
        liveImg.classList.remove("ready");
      }
    if (what === "jobs" || what?.finished || (what === "models" && look.empty)) render(); // a model installed: the stage drops its card
  });
  render();
  const tick = setInterval(render, 60000); // the strip's "2 min" ages move on
  if (opened) onReuse?.(opened.job);
  if (input) onInput?.(input); // no toast: the photo well shows it (R4 #34)
  const root = h("div", { class: `studio studio-${kind}` }, controls, h("section", { class: "canvas" }, stage, prog, bar, strip, overlay));
  root.cleanup = () => { off(); cleanup?.(); clearInterval(tick); document.removeEventListener("keydown", keys); };
  root.render = render; // a screen redraws after a change only it knows of (a run being removed, R2 V1)
  return root;
}
// A run that didn't finish (r4 #28, as Video's R2 V1): its tile, and its frame with the card centred on it
const failPic = (j) => { const p = j.params, f = p.image || p.edit_image || (j.kind === "faceswap" && !isVideo(p.target || "") && p.target); return f ? `/uploads/${encodeURIComponent(f)}` : null; };
function defaultFailTile(j, { sel, pick }) {
  const why = didntFinish(j), what = plainPrompt(j.params) || kindLabel(j.kind), src = failPic(j);
  return h("div", { class: `thumb fail${sel ? " sel" : ""}`, role: "option", "aria-selected": String(sel), "data-id": j.id, onclick: pick,
    title: `${why.line} · ${what}`, "aria-label": `Didn't finish · ${what}` },
    src && h("img", { src, alt: "", onerror: (e) => e.target.remove() }),
    sel && h("span", { class: "check", "aria-label": "Shown" }),
    h("span", { class: "fail-mark" }, icon("alert"), "Didn't finish"));
}
const frames = new Map(); // job id -> its frame, kept across renders (no flicker on every tick)
function failFrame(j) {
  if (frames.has(j.id)) return frames.get(j.id);
  const { width = 4, height = 3 } = j.params, src = failPic(j);
  return frames.set(j.id, h("figure", { class: "busy-frame failed", "data-notes": "", style: `--ar:${width / height}` }, src && h("img", { src, alt: "", onerror: (e) => e.target.remove() }))).get(j.id);
}
const withNote = (card, note) => { if (note) card.children[1].append(note); return card; }; // under the reason

const WEAK = 0.6; // the avatar card's own threshold (avatars.WEAK)
// The strip's label for a result: Edited, or the avatar in it with its likeness (face match 0-1, >0.5 = same person)
export function badge(j) {
  const p = j.params, team = teamOf(p);
  const stopped = /^Stopped\b/.test(p.long_note || ""); // a long video stopped early (R2 pill set)
  if (stopped && !team.length) return h("span", { class: "badge", title: p.long_note }, "Stopped");
  if (!team.length) return p.edit_image ? h("span", { class: "badge" }, "Edited") : p.extend ? h("span", { class: "badge", title: p.prompt || "" }, "Extended")
    : j.kind === "upscale" ? h("span", { class: "badge" }, `Upscaled ×${p.scale_used || p.scale || 2}`)
    : j.kind === "remove_background" ? h("span", { class: "badge badge-ic", title: "No background", "aria-label": "No background" }, icon("cutout")) : null;
  // each avatar with its lowest likeness over the run's outputs, in words: "Mira · Strong match"; the numbers in the tooltip
  const low = (id) => Math.min(...(j.outputs.length ? j.outputs : [0]).map((_, i) => likeness(p, i)[id]).filter((x) => x != null));
  // amber with ⚠ when a picture's face was not locked or looks weak (under WEAK), so the bad one is found from the strip;
  // not locked says so instead of a likeness word, which would read as "the face is right" (r4 #29)
  const skipped = j.state === "done" && j.outputs.some((_, i) => faceLockNote(j, i)), weak = team.some((id) => low(id) < WEAK);
  const said = team.map((id) => [avatarOf(id)?.name || "Avatar", skipped ? { word: "Not locked", tone: "warn" } : Number.isFinite(low(id)) ? inWords(low(id)) : null]);
  const tip = [stopped && p.long_note, ...team.map((id, i) => `${said[i][0]}: ${Number.isFinite(low(id)) ? inWords(low(id)).title : "no likeness measured"}`),
    skipped && `Face not locked on ${j.outputs.length > 1 ? "a picture of this run" : "this picture"}`].filter(Boolean).join("\n");
  // a face and one coloured dot per person (green strong, amber partly, red not alike): words and names in the tooltip (R4 #33);
  // a long video stopped early keeps its "Stopped" word in front (r4 #5)
  return h("span", { class: `badge badge-people${skipped || weak ? " badge-warn" : ""}`, title: tip,
    "aria-label": [stopped && "Stopped", ...said.map(([n, w]) => `${n}${w ? ` ${w.word.toLowerCase()}` : ""}`)].filter(Boolean).join(", ") },
    stopped && "Stopped", icon((skipped || weak) ? "alert" : "face"), said.map(([, w]) => h("i", { class: `lk-dot lk-${w ? w.tone : "neutral"}` })));
}

// A1: a picture (or clip) of an avatar whose face was not locked says so under it, with why and a way out; the likeness
// gets its own line, about the picture as drawn (r4 #29). Older runs have one note for the whole run (face_lock_note).
export function lockCard(job, index) {
  if (!teamOf(job.params).length || (job.state !== "done" && job.state !== "cancelled")) return null; // every skipped lock gets this one card (R4 #37)
  const note = lockSentence(job, index);
  if (!note) return null;
  const what = job.kind === "video" ? "clip" : "picture";
  const team = teamOf(job.params), score = team.length === 1 ? likeness(job.params, index)[team[0]] : null;
  const look = score != null && inWords(score);
  const who = avatarOf(team[0])?.name || "The avatar";
  const retry = button("secondary", "Try again", { icon: "reuse", compact: true, title: `Draw this ${what} again with a new seed and lock the face`, attrs: { "data-act": "lock-retry" },
    onClick: async () => {
      const drop = ["seed", ...(job.params.start_drawn ? ["image", "start_drawn"] : [])]; // a start frame the run drew is drawn again too
      const params = Object.fromEntries(Object.entries(job.params).filter(([k]) => !RETRY_DROP.includes(k) && !drop.includes(k)));
      try { await api.submit(job.kind, job.model, job.kind === "image" ? { ...params, count: 1 } : params); toast(`Drawing the ${what} again`); } catch (e) { toast(e.message, true); }
    } });
  const log = button("quiet", "Show log", { compact: true, title: "Open this job in Monitor", attrs: { "data-act": "lock-log" }, onClick: () => showInMonitor(job.id) });
  return h("div", { class: "lock-card", role: "note" }, icon("alert"),
    h("p", {}, h("b", {}, note), look && h("span", { class: "lock-look", title: look.title }, `Looks like ${who}: `, h("span", { class: `lk lk-${look.tone}` }, look.word))),
    h("span", { class: "lock-acts" }, retry, log));
}

// Monitor's jobs list, scrolled to this job's row (its own Show log / details are there)
function showInMonitor(id) {
  location.hash = "monitor";
  let tries = 0;
  const find = () => {
    const row = document.querySelector(`.mon-jobs tr[data-id="${id}"]`);
    if (row) { row.scrollIntoView({ block: "center" }); row.classList.add("flash"); (row.querySelector("button, a") || row).focus?.(); }
    else if (tries++ < 20) setTimeout(find, 100);
  };
  setTimeout(find, 100);
}

// "People": put up to MAX_TEAM of the same people in the picture (Avatars screen), in the order picked: their faces with
// the name under them, a check on who is in (click again to remove), "+ New" for the New avatar sheet. With FaceFusion
// installed, each one's face is locked on afterwards (the switch under them).
const PICK_CHECK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 5 5 9-10"/></svg>';
const INFO = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M12 11v5M12 8h.01"/></svg>';
// A4: avatars still drawing or waiting for a check show dimmed with one word ("Drawing", "Check"); a click explains
// instead of picking (tip), and they become pickable in place when ready
let tipFor = null;
export function avatarPicker(form, rebuild, unit = "picture") { // unit: what one output is called on this screen ("clip" on Video, R4 #79)
  const ready = state.avatars.filter((a) => a.state === "ready");
  const waiting = state.avatars.filter((a) => a.state === "creating" || a.state === "draft");
  form.avatars = (form.avatars || []).filter((id) => ready.some((a) => a.id === id));
  if (!waiting.some((a) => a.id === tipFor)) tipFor = null;
  const n = form.avatars.length, full = n >= MAX_TEAM;
  const again = (id) => { rebuild(); document.querySelector(`.av-pick[data-id="${id}"]`)?.focus(); }; // keyboard stays on the face
  const face = (a) => {
    const on = form.avatars.includes(a.id);
    return h("button", { type: "button", class: `av-pick${on ? " on" : ""}`, "aria-pressed": String(on), "data-id": a.id, disabled: !on && full,
      title: !on && full ? `${MAX_TEAM} at most` : a.description || a.name,
      onclick: () => { tipFor = null; form.avatars = on ? form.avatars.filter((x) => x !== a.id) : [...form.avatars, a.id]; again(a.id); } },
    h("span", { class: "av-pick-f" }, h("img", { src: a.face_url || a.urls[0], alt: "" }), on && h("span", { class: "av-check", html: PICK_CHECK })),
    h("span", { class: "av-pick-n" }, a.name));
  };
  const notYet = (a) => {
    const drawing = a.state === "creating", src = a.face_url || a.urls[0];
    return h("button", { type: "button", class: `av-pick wait${drawing ? " drawing" : " check"}${tipFor === a.id ? " tip-on" : ""}`, "data-id": a.id,
      "aria-expanded": String(tipFor === a.id), "aria-controls": "av-pick-tip", "aria-label": `${a.name}, ${drawing ? "still being drawn" : "needs your check"}`,
      onclick: () => { tipFor = tipFor === a.id ? null : a.id; again(a.id); },
      onkeydown: (e) => { if (e.key === "Escape" && tipFor === a.id) { e.preventDefault(); e.stopPropagation(); tipFor = null; again(a.id); } } },
    h("span", { class: "av-pick-f" }, src ? h("img", { src, alt: "" }) : h("span", { class: "av-pick-init" }, a.name[0] || "?"), !drawing && h("span", { class: "av-dot" })),
    h("span", { class: "av-pick-n" }, a.name), h("span", { class: "av-pick-s" }, drawing ? "Drawing" : "Check"));
  };
  const tipA = waiting.find((a) => a.id === tipFor);
  const tip = tipA && h("div", { class: "av-pick-tip", id: "av-pick-tip", role: "note" },
    h("b", {}, tipA.state === "creating" ? `${tipA.name} is still being drawn.` : `${tipA.name} needs your check first.`), " ",
    tipA.state === "creating" ? `They show up here, ready to pick, when the pictures are ${tipA.source === "photos" ? "cut out and you have kept them" : "drawn"}. `
      : `Open Avatars to keep ${tipA.name}, then they can be picked here. `,
    h("a", { href: "#avatars", onclick: (e) => { e.preventDefault(); tipFor = null; showAvatar(tipA.id); } }, "Open Avatars ›"));
  const add = h("button", { type: "button", class: "av-pick add", "data-id": "new", title: "Make a new avatar", onclick: () => newAvatar(ready.length ? "describe" : undefined) },
    h("span", { class: "av-pick-f", html: ICONS.plus }), h("span", { class: "av-pick-n" }, "New"));
  const ff = state.models.find((m) => m.id === "facefusion")?.status.state === "installed";
  const word = n > 1 ? "Lock the faces" : "Lock the face";
  let lock = null;
  if (n > 0 && state.features?.face_lock !== false) {
    if (ff) {
      const box = h("input", { type: "checkbox", role: "switch", checked: form.face_lock !== false, "aria-label": word });
      box.onchange = () => (form.face_lock = box.checked);
      lock = h("label", { class: "av-lock" }, h("span", { class: "av-lock-t" }, word,
        h("span", { class: "av-tip", title: "FaceFusion puts each avatar's face onto its person in the result: the closest likeness, a few seconds more", html: INFO })),
      h("span", { class: "switch" }, box, h("i")));
    } else lock = h("div", { class: "av-lock" }, h("span", { class: "av-lock-t" }, word), h("a", { href: "#models" }, "Install FaceFusion for the closest likeness"));
  }
  // one avatar: each picture its own expression (on unless switched off) and, if asked, its own hairstyle; switches that
  // say what they do (A4), hidden with two or three people
  const mix = n === 1 && !form.edit_image && h("div", { class: "av-vary", role: "group", "aria-label": `Vary in each ${unit}` },
    switchRow({ label: "Vary expression", effect: `Each ${unit}: a different expression and head angle`, checked: form.vary_expression !== false, key: "vary_expression",
      onChange: (on) => (form.vary_expression = on) }),
    switchRow({ label: "Vary hairstyle", effect: `Each ${unit}: a different hairstyle, same hair colour`, checked: !!form.vary_hair, key: "vary_hair",
      onChange: (on) => (form.vary_hair = on) }));
  return h("div", { class: "avatar-pick" },
    h("div", { class: "av-lbl" }, h("span", {}, form.edit_image ? "Avatars to put in (optional)" : "People"), // a photo to put them into (r4 #72)
      (n || !form.edit_image) && h("small", {}, n ? `${n} of ${MAX_TEAM} · click again to remove` : ready.length ? `up to ${MAX_TEAM}, 2 work best` : `the same person in every ${unit}`)),
    // one row that scrolls sideways, "+ New" pinned at its end (R4 #80)
    h("div", { class: "av-picks", role: "group", "aria-label": "People" }, ready.map(face), waiting.map(notYet), add),
    tip, mix, lock);
}

// The scene with the picked people as name tokens at its start, so the prompt and the people stay in step
export function withPeople(form, field) {
  const team = (form.avatars || []).map(avatarOf).filter(Boolean);
  if (!team.length) return field;
  return h("div", { class: "scene-well" },
    h("div", { class: "scene-tokens", "aria-label": `In this scene: ${teamNames(form.avatars)}` },
      team.map((a) => h("span", { class: "token", title: a.name }, h("img", { src: a.face_url || a.urls[0], alt: "" }), h("span", {}, a.name)))), field);
}

// "Mira", "Mira and Tomas", "Mira, Tomas and Kofi"
export const teamNames = (ids) => {
  const n = ids.map((id) => avatarOf(id)?.name || "Avatar");
  return n.length > 1 ? `${n.slice(0, -1).join(", ")} and ${n.at(-1)}` : n[0] || "";
};

// What a waiting job will make: "2 images", "Video", "Upscale"
const waitingWhat = (j) => (j.kind === "image" && (j.params.count || 1) > 1 ? `${j.params.count} images` : kindLabel(j.kind));

// "Loading model · 12 of 66 GB": the model is being read from disk (engines.read_ahead) -> 12/66, else null
const loading = (job) => { const m = /(\d+) of (\d+) GB/.exec(job.stage || ""); return m ? m[1] / m[2] : job.stage?.startsWith("Loading model") ? 0 : null; };

// The running (or next) job: pill, one status line, Queue and Stop (a red ■, the same word everywhere), the bar
function progressCard(job, others = 0, position = 1) {
  const load = job.state === "running" ? loading(job) : null;
  const frac = load ?? job.progress;
  const info = [job.state === "running" && load == null && pct(job.progress), job.state === "running" && duration(job), others > 0 && `${others} waiting in Queue`].filter(Boolean).join(" · ");
  return h("div", { class: "progress-card" },
    h("div", { class: "top" },
      pill(job), statusLine(job), info && h("span", { class: "info" }, info),
      button("quiet", "Queue", { icon: "queue", compact: true, title: "Open the queue: reorder or stop jobs", onClick: () => openQueue(), attrs: { "data-act": "queue" } }),
      stopButton(job, { attrs: { "data-act": "stop" } })),
    h("div", { class: `bar${load != null ? " load" : ""}` }, h("i", { style: `width:${pct(frac)}` })));
}

// Style chips (Image) and "Try" chips under a prompt. A style appends its tested suffix (atelier/prompts.json "styles")
// to the prompt sent, one at a time; the prompt box keeps your own text. A Try chip fills in an example's prompt and
// settings (atelier/prompts.json, then yours).
let styles = []; // [{label, suffix}], once loaded
let videoChips = {}; // Video's Camera and Motion without the helper: {camera: [{value, label, suffix}], motion: [...]}
let allExamples = false; // "More…" open, across rebuilds
api.prompts().then((all) => { styles = all.styles || []; videoChips = all.video_chips || {}; }, () => {});
export const withStyle = (prompt, style) => prompt + (styles.find((s) => s.label === style)?.suffix || "");
export const chipSuffix = (key, value) => videoChips[key]?.find((c) => c.value === value)?.suffix || "";
// Video: the chosen camera, then motion, appended to the prompt sent (as a style on Image)
export const withChips = (prompt, { camera, motion }) => prompt + chipSuffix("camera", camera) + chipSuffix("motion", motion);
// A job's prompt without its style or Camera / Motion suffixes (what you typed)
export const plainPrompt = (p) => {
  let text = p.prompt || "";
  for (const sfx of [styles.find((s) => s.label === p.style)?.suffix, chipSuffix("motion", p.motion), chipSuffix("camera", p.camera)])
    if (sfx && text.endsWith(sfx)) text = text.slice(0, -sfx.length);
  return text;
};

export function promptChips(kind, form, sizes, rebuild, { style = true, tries = true } = {}) {
  const box = h("div", { class: "prompt-chips" });
  api.prompts().then((all) => {
    const list = all[kind] || [];
    const row = (name, chips) => h("div", { class: "chip-row" }, h("span", { class: "chip-row-label" }, name), chips);
    const styleChip = (s) => h("button", { class: `chip sm${form.style === s.label ? " on" : ""}`, "aria-pressed": String(form.style === s.label), title: `Adds “${s.suffix.slice(2)}”`,
      onclick: () => { form.style = form.style === s.label ? "" : s.label; rebuild(); } }, s.label);
    const shown = allExamples ? list : list.slice(0, 4);
    box.replaceChildren(...[
      style && styles.length && row("Style", styles.map(styleChip)),
      tries && list.length && row("Try", [
        ...shown.map((e) => h("button", { class: "chip sm", title: e.prompt, onclick: () => {
          restore(form, { ...e.params, prompt: e.prompt, negative_prompt: e.negative_prompt, style: "" }, sizes);
          rebuild();
        } }, e.label)),
        list.length > 4 && h("button", { class: "link-btn", "aria-expanded": String(allExamples), onclick: () => { allExamples = !allExamples; rebuild(); } }, allExamples ? "Fewer" : "More…")]),
    ].filter(Boolean));
    if (all.error) box.title = `Your prompts file has an error: ${all.error}`;
  }, () => {});
  return box;
}

// The Generate button's label, with its shortcut inside
export const goLabel = (btn, text) => { btn.replaceChildren(text, h("kbd", { "aria-hidden": "true" }, "⌘↩")); btn.setAttribute("aria-keyshortcuts", "Meta+Enter"); };

const ago = (t) => { const s = Date.now() / 1000 - t; return s < 60 ? "now" : s < 3600 ? `${(s / 60) | 0} min` : s < 86400 ? `${(s / 3600) | 0} h` : `${(s / 86400) | 0} d`; };
export { ago };

// Under Generate: your last prompts on this screen (click: its settings come back) and your saved presets.
// `settings()` returns the screen's settings to save with a preset.
export function recentPanel(kind, form, sizes, { reuse, rebuild, settings }) {
  const list = h("div", { class: "recent-list" });
  const menu = h("div", { class: "preset-menu", hidden: true, role: "menu" });
  const toggle = h("button", { class: "link-btn muted", "aria-haspopup": "menu", "aria-expanded": "false", onclick: () => open(menu.hidden) }, "Presets ▾");
  const open = (on) => { menu.hidden = !on; toggle.setAttribute("aria-expanded", String(on)); if (on) fillMenu(); };
  const shape = (p) => Object.keys(sizes).find((r) => sizes[r][0] === p.width && sizes[r][1] === p.height) || (p.width ? `${p.width}×${p.height}` : "");
  const fillMenu = async () => {
    let presets = [];
    try { presets = (await api.prompts(true)).presets?.[kind] || []; } catch {}
    const name = h("input", { type: "text", placeholder: "Name this preset", maxlength: 80, "aria-label": "Preset name" });
    const save = async () => {
      if (!name.value.trim() || !form.prompt.trim()) return toast(form.prompt.trim() ? "Give the preset a name" : "Write a prompt first", true);
      try { await api.savePreset({ kind, label: name.value.trim(), prompt: form.prompt, negative_prompt: form.negative_prompt, params: settings() }); toast(`Saved “${name.value.trim()}”`); fillMenu(); }
      catch (e) { toast(e.message, true); }
    };
    name.onkeydown = (e) => { if (e.key === "Enter") save(); if (e.key === "Escape") open(false); };
    menu.replaceChildren(
      ...presets.map((e) => h("div", { class: "preset-item" },
        h("button", { role: "menuitem", title: e.prompt, onclick: () => { restore(form, { style: "", ...e.params, prompt: e.prompt, negative_prompt: e.negative_prompt }, sizes); open(false); rebuild(); } }, e.label),
        h("button", { class: "x", title: `Delete the preset “${e.label}”`, "aria-label": `Delete the preset ${e.label}`, onclick: async () => {
          try { await api.deletePreset(kind, e.label); fillMenu(); } catch (err) { toast(err.message, true); } } }, "×"))),
      presets.length ? h("p", { class: "muted small" }, "Save this screen's prompt and settings:") : h("p", { class: "muted small" }, "No presets yet. Save this screen's prompt and settings:"),
      h("div", { class: "preset-save" }, name, h("button", { class: "btn", onclick: save }, "Save")));
    setTimeout(() => name.focus());
  };
  const render = () => {
    const seen = new Set();
    const jobs = jobsOf(kind).filter((j) => j.kind === kind && j.outputs.length && j.params.prompt && !seen.has(plainPrompt(j.params)) && seen.add(plainPrompt(j.params))).slice(0, 3);
    list.replaceChildren(...jobs.map((j) => {
      const p = j.params;
      return h("button", { class: "recent-item", title: `Use again: ${plainPrompt(p)}`, onclick: () => { reuse(j); } },
        h("span", { class: "recent-thumb" }, media(j.outputs[0])),
        h("span", { class: "recent-text" }, h("span", {}, plainPrompt(p)), h("small", {}, [p.style, kind === "video" && p.frames && `${Math.round((p.frames - 1) / p.fps)} s`, shape(p)].filter(Boolean).join(" · "))),
        h("span", { class: "recent-icon", "aria-hidden": "true", html: '<svg viewBox="0 0 24 24"><path d="M4 12a8 8 0 1 0 3-6.2M4 4v4h4"/><path d="M12 8v4l3 2"/></svg>' }));
    }), ...(jobs.length ? [] : [h("p", { class: "muted small" }, "Your last prompts show here.")]));
  };
  const off = subscribe((w) => (w === "jobs" || w === "settings" || w === "avatars") && render());
  const outside = (e) => { if (!menu.hidden && !root.contains(e.target)) open(false); };
  document.addEventListener("click", outside);
  render();
  const root = h("div", { class: "recent" },
    h("div", { class: "recent-head" }, h("span", { class: "label" }, "Recent prompts"), h("span", { class: "preset-wrap" }, toggle, menu)), list);
  root.cleanup = () => { off(); document.removeEventListener("click", outside); };
  return root;
}

// Model picker shared by the views. Shows only installed models and points to the Models screen otherwise.
export function modelPicker(kind, form) {
  const installed = state.models.filter((m) => m.kind === kind && m.status.state === "installed");
  if (!installed.length)
    return h("div", { class: "card" }, h("p", {}, "No model installed for this yet."), h("a", { class: "btn", href: "#models" }, "Open Models"));
  if (!installed.some((m) => m.id === form.model)) form.model = installed[0].id;
  if (installed.length === 1) return null;
  const chips = installed.map((m) =>
    h("button", { class: `chip${m.id === form.model ? " on" : ""}`, onclick: (e) => {
      form.model = m.id;
      Object.assign(form, m.defaults);
      chips.forEach((c) => c.classList.toggle("on", c === e.currentTarget));
      form.onModel?.();
    } }, m.name));
  return h("div", { class: "field" }, h("label", {}, "Model"), h("div", { class: "chips" }, chips));
}

export async function generate(kind, form, params, button) {
  button.disabled = true; // no double submit; the label never changes (R2 Make button): the strip shows the new tile
  button.setAttribute("aria-busy", "true"); // keeps the Make gradient: busy, not unavailable
  try {
    const job = await api.submit(kind, form.model, params);
    const busy = [...state.jobs.values()].some((j) => j.id !== job.id && (j.state === "running" || j.state === "queued"));
    if (busy && job.state === "queued") toast(`Joins the queue · Waiting #${waitingIndex(job) || [...state.jobs.values()].filter((j) => j.id !== job.id && j.state === "queued").length + 1}`); // the place the tile shows
  } catch (e) {
    toast(e.message, true);
  } finally {
    setTimeout(() => { button.removeAttribute("aria-busy"); button.disabled = false; button.dispatchEvent(new Event("make-ready")); }, 400); // make-ready: a view whose button can be off re-checks why
  }
}
