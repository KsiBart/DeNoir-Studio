import { api, jobsOf, state, subscribe } from "../store.js";
import { button, fmt, icon, kindLabel, makeRow, missingModel, modelName, openMenu, stopButton, timeLeft, waitingIndex } from "../kit.js";
import { duration, h, hasGallery, isVideo, lightbox, mediaUrl, pct, pickFromGallery, toast } from "../ui.js";
import { openQueue } from "./queue.js";
import { ago, generate, modelPicker, restore, studio } from "./studio.js";

const form = { model: "facefusion", source: null, target: null, enhance: true };
// upload name -> {label: the file's own name or the example's label, size: bytes, sample: example file}; also sent with
// the job (source_name, target_name), so a run keeps its names after a restart and in the strip
const names = {};
let samples = []; // assets/samples/index.json: fictional people and scenes
const loaded = fetch("assets/samples/index.json").then((r) => (r.ok ? r.json() : [])).catch(() => []).then((list) => (samples = list));

const CHEVRONS = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 6-5 6 5 6M15 6l5 6-5 6"/></svg>';
const ARROW = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>';
const SWAP = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7h11l-3-3M17 17H6l3 3"/></svg>';

const size = (b) => fmt.bytes(b);

// The face check (GET /api/uploads/{name}/faces, FaceFusion's own detector): upload name -> null while it runs, then
// {checked, video, faces, box, sampled}. Uploads never change, so each is checked once.
const checks = new Map();
function check(name) {
  if (!name || checks.has(name) || !installed()) return;
  checks.set(name, null);
  api.faces(name).catch(() => ({ checked: false })).then((r) => { checks.set(name, r); if (controls.isConnected) build(); });
}
const noFace = (name) => checks.get(name)?.checked && !checks.get(name).video && checks.get(name).faces === 0;
// The line under a card: [tone, words]; dot = word + colour, never colour alone
function verdict(key, name) {
  if (!checks.has(name)) return null;
  const c = checks.get(name);
  if (!c) return ["busy", key === "source" ? "Looking for a face…" : "Looking for faces…"];
  if (!c.checked) return null;
  if (c.video) return c.faces ? ["ok", `Face in ${c.faces} of ${c.sampled} frames checked`] : ["warn", `No face in the ${c.sampled} frames checked`];
  if (key === "source") return c.faces === 0 ? ["err", "No face found · pick a photo of one person facing you"]
    : c.faces === 1 ? ["ok", "1 face found"] : ["warn", `${c.faces} faces · the largest one is used`];
  return c.faces === 0 ? ["warn", "No face found · nothing to replace"]
    : c.faces === 1 ? ["ok", "1 face · gets the new face"] : ["warn", `${c.faces} faces · the largest gets the new face`];
}
// The face that will be replaced, over a picture shown with object-fit: cover (the SVG's "slice" crops the same way)
function faceBox(img, box) {
  const el = h("span", { class: "fs-facebox", "aria-hidden": "true" });
  const place = () => {
    const [x1, y1, x2, y2] = box;
    el.innerHTML = `<svg viewBox="0 0 ${img.naturalWidth} ${img.naturalHeight}" preserveAspectRatio="xMidYMid slice"><rect x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="${Math.max(4, (x2 - x1) / 12)}"/></svg>`;
  };
  if (img.complete && img.naturalWidth) place(); else img.addEventListener("load", place, { once: true });
  return el;
}
const kindOf = (name) => (isVideo(name) ? "Video" : "Photo");
const stem = (s) => (s || "").replace(/\.[a-z0-9]{1,5}$/i, ""); // "IMG_4821.jpg" -> "IMG_4821": names, never extensions
export const nameOf = (name) => stem(names[name]?.label);

// Face or Target: the picture, its name and kind, "Change" to pick another; drop a file on it too.
function pickCard({ label, key, accept, empty }) {
  const input = h("input", { type: "file", accept, hidden: true });
  const choose = () => input.click();
  const take = async (file) => {
    if (!file) return;
    if (key === "source" && !file.type.startsWith("image/")) return toast("The face needs to be a photo", true);
    show(URL.createObjectURL(file), file.type.startsWith("video/"), "Uploading…");
    try {
      const { name } = await api.upload(file);
      names[name] = { label: stem(file.name), size: file.size };
      form[key] = name;
    } catch (e) {
      toast(`Upload failed: ${e.message}`, true);
    }
    build();
  };
  input.onchange = () => take(input.files[0]);
  const thumb = h("button", { type: "button", class: "fs-thumb", "data-k": `${key}-pick`, "aria-label": `${form[key] ? "Change" : "Choose"} the ${label.toLowerCase()}`, onclick: choose });
  const name = h("span", { class: "fs-name" });
  const show = (url, video, text, meta) => {
    thumb.replaceChildren(video ? h("video", { src: `${url}#t=0.1`, muted: true, playsinline: true, preload: "metadata" }) : h("img", { src: url, alt: "" }));
    name.replaceChildren(text, meta ? h("small", {}, meta) : "");
    name.title = text; // a long file name is cut short beside Change
  };
  const n = form[key];
  if (n) show(`/uploads/${encodeURIComponent(n)}`, isVideo(n), nameOf(n) || `Your ${kindOf(n).toLowerCase()}`, [kindOf(n), names[n]?.size && size(names[n].size)].filter(Boolean).join(" · "));
  else {
    thumb.append(h("span", { class: "fs-empty" }, icon("plus"), h("span", {}, empty), h("small", {}, "Drop a file or click")));
    name.append("Nothing chosen");
    name.classList.add("none");
  }
  const im = n && key === "target" && !names[n]?.size && thumb.querySelector("img"); // "Photo · 1360×768": the size it keeps
  if (im) im.addEventListener("load", () => { const m = name.querySelector("small"); if (m) m.textContent = `Photo · ${im.naturalWidth}×${im.naturalHeight}`; }, { once: true });
  const c = n && checks.get(n), said = n && verdict(key, n);
  if (key === "target" && c?.box && c.faces > 0 && thumb.firstChild?.tagName === "IMG") thumb.append(faceBox(thumb.firstChild, c.box));
  // a result instead of a file (the target may be one of your videos too): "Gallery…" while empty, in Change's menu after
  const video = key === "target", fromGallery = hasGallery(video) && (async () => {
    const [g] = await pickFromGallery({ video });
    if (g) { names[g] = { label: "From the Gallery" }; form[key] = g; build(); }
  });
  const gallery = !n && fromGallery && h("button", { type: "button", class: "fs-link", "data-k": `${key}-gallery`, "aria-haspopup": "dialog",
    "aria-label": `Pick the ${label.toLowerCase()} from the Gallery`, onclick: fromGallery }, "Gallery…");
  if (gallery) name.replaceChildren(); // the empty card says it; "Nothing chosen" would only be cut short beside Gallery…
  const change = n && h("button", { type: "button", class: "fs-link", "data-k": `${key}-change`, "aria-label": `Change the ${label.toLowerCase()}`, "aria-haspopup": fromGallery ? "menu" : null,
    onclick: () => (fromGallery ? openMenu(change, [{ label: "Choose a file…", run: choose }, { label: "Pick from Gallery…", run: fromGallery }]) : choose()) }, "Change");
  const card = h("div", { class: "fs-card", "data-card": key },
    h("div", { class: "fs-label" }, label), input, thumb,
    h("div", { class: "fs-foot" }, name, gallery, change),
    said && h("div", { class: `fs-chk ${said[0]}`, role: "status" }, h("i", { "aria-hidden": "true" }), said[1]));
  if (said?.[0] === "err") card.classList.add("bad");
  card.ondragover = (e) => (e.preventDefault(), card.classList.add("over"));
  card.ondragleave = () => card.classList.remove("over");
  card.ondrop = (e) => { e.preventDefault(); card.classList.remove("over"); take(e.dataTransfer.files[0]); };
  return card;
}

// A ready-made input: a face fills Face, a scene fills Target
async function useSample(x, key) {
  try {
    const { name } = await api.useSample(x.file);
    names[name] = { label: x.label, sample: x.file };
    form[key] = name;
    build();
  } catch (e) { toast(e.message, true); }
}

// Examples in two labelled rows, each picture with its caption
function exampleRows() {
  const row = (title, use, key) => {
    const list = samples.filter((x) => x.use.includes(use));
    return list.length > 0 && h("div", { class: "fs-ex-row", role: "group", "aria-label": `Example ${title.toLowerCase()}` },
      h("span", { class: "fs-ex-k", "aria-hidden": "true" }, title),
      list.map((x) => {
        const on = names[form[key]]?.sample === x.file;
        return h("button", { type: "button", class: `fs-ex${on ? " on" : ""}`, "aria-pressed": String(on), "data-k": `ex-${x.file}`,
          title: `Use ${x.label} as the ${key === "source" ? "face" : "target"}`, onclick: () => useSample(x, key) },
          h("img", { src: `assets/samples/${x.file}`, alt: "", loading: "lazy" }), h("span", {}, x.label));
      }));
  };
  return [row("Faces", "face", "source"), row("Scenes", "target", "target")];
}

// Recent (R2 F3): the last distinct faces and targets of your swaps whose uploads are still there, newest first, 4 each.
// No new storage: they come from the jobs. Shown once you have swapped a picture of your own; the examples then fold.
const isExample = (label) => samples.some((x) => x.label === label);
const own = () => jobsOf("faceswap").some((j) => j.state === "done" && [j.params.source_name, j.params.target_name].some((n) => !isExample(n)));
function used(key) {
  const seen = new Set(), out = [];
  for (const j of jobsOf("faceswap")) {
    const up = j.params[key], label = stem(j.params[`${key}_name`]) || (key === "source" ? "Your face" : `Your ${kindOf(up || "").toLowerCase()}`);
    const id = isExample(label) ? label : up; // one tile per picture: an example used twice is still one, two own "IMG_0001" are two
    if (!up || j.state === "error" || seen.has(id) || out.length >= 8) continue; // a failed swap's input may be why it failed; 8: CSS shows 4, spares for gone uploads
    seen.add(id);
    out.push({ up, label });
  }
  return out;
}
function recentRows() {
  const row = (title, key) => {
    const list = used(key);
    return list.length > 0 && h("div", { class: "fs-ex-row fs-recent", role: "group", "aria-label": `Recent ${title.toLowerCase()}` },
      h("span", { class: "fs-ex-k", "aria-hidden": "true" }, title),
      list.map(({ up, label }) => {
        const on = form[key] === up || (nameOf(form[key]) === label && isExample(label));
        const pic = isVideo(up) ? h("video", { src: `${upload(up)}#t=0.1`, muted: true, playsinline: true, preload: "metadata" }) : h("img", { src: upload(up), alt: "", loading: "lazy" });
        const b = h("button", { type: "button", class: `fs-ex${key === "source" ? " round" : ""}${on ? " on" : ""}`, "aria-pressed": String(on), "data-k": `re-${key}-${up}`,
          title: `Use ${label} as the ${key === "source" ? "face" : "target"} again`,
          onclick: () => { names[up] = { label, sample: samples.find((x) => x.label === label)?.file }; form[key] = up; build(); } }, pic, h("span", {}, label));
        pic.onerror = () => b.remove(); // its upload is gone
        return b;
      }));
  };
  return [row("Faces", "source"), row("Targets", "target")];
}

let foldOpen = false; // the folded examples, opened for this window
function examples() {
  if (!samples.length) return null;
  if (!own()) return h("div", { class: "fs-examples" }, h("div", { class: "fs-sec" }, "Examples · fictional people"), exampleRows());
  const fold = h("button", { type: "button", class: "fs-fold", "aria-expanded": String(foldOpen), "data-k": "fold",
    onclick: () => { foldOpen = !foldOpen; build(); } }, icon("chevron"), "Examples · fictional people");
  return h("div", { class: "fs-examples" },
    h("div", { class: "fs-sec fs-sec-row" }, h("span", {}, "Recent"), h("span", { class: "fs-sec-note" }, "from your swaps")),
    recentRows(), fold, foldOpen && exampleRows());
}

const installed = () => state.models.find((m) => m.id === form.model)?.status.state === "installed";
const setup = () => (installed() ? "ready" : state.models.some((m) => m.id === form.model) ? "missing" : ""); // "": models not loaded yet

// "About 20 s": the last swaps of the same kind on this Mac, else a typical time
function estimate(video) {
  const past = jobsOf("faceswap").filter((j) => j.state === "done" && j.started && j.finished && isVideo(j.params.target || "") === video && j.params.enhance === form.enhance).slice(0, 5);
  const s = past.length ? past.reduce((a, j) => a + j.finished - j.started, 0) / past.length : video ? 90 : form.enhance ? 20 : 15;
  return s < 60 ? `${Math.max(5, Math.round(s / 5) * 5)} s` : `${Math.round(s / 60)} min`;
}

// What Swap face will do, or why it can't yet: [line, disabled]
function why() {
  const ff = state.models.find((m) => m.id === form.model);
  const both = form.source && form.target;
  if (!installed()) return [ff?.status.state === "downloading" ? `FaceFusion is downloading.${both ? "" : " Add a face and a picture meanwhile."}` : `Install FaceFusion first${both ? "." : ", then add a face and a picture."}`, true];
  if (!form.source && !form.target) return ["Add a face and a photo or video", true];
  if (noFace(form.source)) return ["The face photo has no face FaceFusion can find", true, true];
  if (!form.source) return ["Add a face", true];
  if (!form.target) return ["Add a photo or video to put the face in", true];
  const busy = [...state.jobs.values()].filter((j) => j.state === "running" || j.state === "queued");
  if (busy.length === 1 && busy[0].state === "running") return [`One ${busy[0].kind === "faceswap" ? "swap" : "job"} is running · this one joins the queue`, false];
  if (busy.length) return [`${busy.length} ${busy.length === 1 ? "job" : "jobs"} ahead · this one joins the queue`, false];
  const video = isVideo(form.target);
  return [`About ${estimate(video)} · ${video ? "video" : "photo"} · the result goes to Gallery`, false];
}

const go = button("make", "Swap face", { kbd: "⌘↩" });
const goRow = makeRow(go);
goRow.classList.add("fs-go");
const controls = h("div", { class: "controls fs-controls" });
// the line under Swap face; red when the inputs themselves are the problem
function reason() {
  const [text, off, bad] = why();
  goRow.setReason(text, off);
  goRow.querySelector(".make-why").classList.toggle("err", !!bad);
}
function build() {
  check(form.source);
  check(form.target);
  const back = document.activeElement?.dataset?.k; // a rebuild keeps keyboard focus on the same control
  const enhance = h("input", { type: "checkbox", checked: form.enhance, "data-k": "enhance" });
  enhance.onchange = () => { form.enhance = enhance.checked; reason(); };
  const flip = !form.source && !form.target ? "Add a face or a target first" : isVideo(form.target || "") ? "A video can't be the face" : "";
  controls.replaceChildren(...[
    h("h1", {}, "Face Swap"),
    h("p", { class: "sub" }, "Put a face onto a photo or video. Use your own face or people who agreed to it."),
    setup() === "ready" && modelPicker("faceswap", form),
    setup() === "missing" && missingModel({ screen: "Face Swap", model: form.model, name: "FaceFusion", text: "One 2 GB download. It runs on this Mac only; pictures never leave it." }),
    h("div", { class: "fs-pair" },
      pickCard({ label: "Face", key: "source", accept: "image/*", empty: "A clear, front-facing photo" }),
      h("button", { type: "button", class: "fs-swap", html: SWAP, "data-k": "flip", title: flip || "Swap Face and Target", "aria-label": "Swap Face and Target", disabled: !!flip,
        onclick: () => { [form.source, form.target] = [form.target, form.source]; build(); } }),
      pickCard({ label: "Target", key: "target", accept: "image/*,video/*", empty: "A photo or video" })),
    examples(),
    h("label", { class: "fs-toggle" }, enhance, h("span", {}, "Enhance face detail", h("small", {}, "Sharper skin and eyes, about 5 s more"))),
    goRow,
  ].filter(Boolean));
  reason();
  if (back && !controls.contains(document.activeElement)) controls.querySelector(`[data-k="${back}"]`)?.focus();
}
go.onclick = () => {
  const [text, off] = why();
  if (off) return toast(text, true);
  const p = { source: form.source, target: form.target, enhance: form.enhance };
  generate("faceswap", form, { ...p, source_name: nameOf(p.source) || null, target_name: nameOf(p.target) || null }, go);
};

// A run's names come back with it (Reuse, a strip click)
function remember(p) {
  for (const k of ["source", "target"]) if (p[k] && p[`${k}_name`] && !names[p[k]])
    names[p[k]] = { label: p[`${k}_name`], sample: samples.find((x) => x.label === p[`${k}_name`])?.file };
}

const upload = (name) => `/uploads/${encodeURIComponent(name)}`;

// ---- the result ------------------------------------------------------------------------------------------------
let current = null; // the result on the canvas and its toolbar: {job, index}

// "768×571": a result's size, read from the file (a swap keeps its target's size)
const sizes = new Map();
function dims(path) {
  const el = h("span", {}, sizes.get(path) || "");
  const done = (w, hh) => { if (w) { sizes.set(path, `${w}×${hh}`); el.textContent = sizes.get(path); } };
  if (!sizes.has(path)) {
    if (isVideo(path)) { const v = h("video", { preload: "metadata", muted: true }); v.onloadedmetadata = () => done(v.videoWidth, v.videoHeight); v.src = mediaUrl(path); }
    else { const im = new Image(); im.onload = () => done(im.naturalWidth, im.naturalHeight); im.src = mediaUrl(path); }
  }
  return el;
}

// Copy a picture result to the clipboard (as PNG, the one picture type every app pastes)
async function copyImage(job, index) {
  const png = fetch(mediaUrl(job.outputs[index])).then((r) => r.blob()).then(async (blob) => {
    if (blob.type === "image/png") return blob;
    const bmp = await createImageBitmap(blob);
    const c = new OffscreenCanvas(bmp.width, bmp.height);
    c.getContext("2d").drawImage(bmp, 0, 0);
    return c.convertToBlob({ type: "image/png" });
  });
  try {
    await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
    toast("Copied");
  } catch (e) { toast(`Couldn't copy: ${e.message}`, true); }
}

// The result toolbar (R2 F2): two hand-offs, the rest in ⋯ (Open large first, Move to Trash last), Download far right.
// No "Refine in Image": it redraws from the prompt, and a swap has none. `a`: the shared actions (studio.js resultActions).
function actions(job, index, a) {
  current = { job, index };
  const large = { label: "Open large", icon: "fullscreen", kbd: "Space", title: "The result large, with its details",
    run: () => lightbox(job, { index, onReuse: a.reuse && (() => a.reuse.run()) }) };
  const finder = { ...a.finder, kbd: "⌥⌘R" }, reuse = a.reuse && { ...a.reuse, kbd: "⌘↑" };
  if (isVideo(job.outputs[index] || "")) return { buttons: [a.swap], more: [large, "-", a.fav, finder, "-", reuse] };
  const [extend, pop] = a.extend();
  return { buttons: [a.animate, a.edit], after: [pop], // the shared order (R4 #8): Open large, hand-offs, Favourite · Show in Finder
    more: [large, "-", a.swap, a.up2, a.up4, a.bg, { label: "Extend…", icon: "extend", run: () => extend.openFrom(document.querySelector(".canvas .result-bar [aria-haspopup=menu]")) }, "-",
      a.fav, { label: "Copy", icon: "copy", kbd: "⌘C", run: () => copyImage(job, index) }, finder, reuse] };
}

// The caption over the toolbar (R2 F2): the face used, "Woman, 30s → Rainy street", then model · size · time
const fromOf = (p) => stem(p.source_name) || "Your face";
const intoOf = (p) => stem(p.target_name) || `Your ${kindOf(p.target || "").toLowerCase()}`;
function caption(job, index) {
  const p = job.params;
  const who = h("span", { class: "fs-who" },
    p.source && h("img", { class: "fs-av", src: upload(p.source), alt: "", onerror: (e) => e.target.remove() }),
    h("span", { class: "fs-who-names" }, fromOf(p), h("span", { class: "fs-arrow", "aria-label": "into" }, " → "), intoOf(p)));
  return [who, modelName(job.model), dims(job.outputs[index]), duration(job)].filter(Boolean);
}

// A strip tile: the face used, "Man, 20s → Hiker" and when, under the picture
function tile(j) {
  const p = j.params, busy = j.state === "running" || j.state === "queued";
  const from = fromOf(p), into = intoOf(p);
  const age = ago(j.finished || j.created), when = busy ? (j.state === "queued" ? "Waiting…" : "Swapping…") : age === "now" ? "Just now" : `${age} ago`;
  return { label: `${from} into ${into} · ${when}`, info: [
    !busy && p.source && h("img", { class: "fs-face", src: upload(p.source), alt: "", onerror: (e) => e.target.remove() }),
    h("span", { class: "fs-cap" }, busy ? h("b", {}, when) : [h("b", {}, from), ` → ${into}`, h("br"), when])] };
}

// A stopped swap's way out on its error card (UX rule R2 "Failures"): pick another target, or another face
const choose = (key) => () => controls.querySelector(`[data-k="${key}-pick"]`)?.click();
function failure(job) {
  if (/content check/i.test(job.error || "")) return [button("primary", "Choose another target", { compact: true, onClick: choose("target"), attrs: { "data-act": "fs-other-target" } })];
  if (/no face found/i.test(job.error || "")) return [button("primary", "Choose another face", { compact: true, onClick: choose("source"), attrs: { "data-act": "fs-other-face" } })];
  return null;
}

// ---- before the first result: a worked example in plain words ------------------------------------------------------
async function tryPair() {
  const [face, scene] = pair();
  await useSample(face, "source");
  await useSample(scene, "target");
}
const pair = () => [samples.find((x) => x.use.includes("face")) || { file: "face-1.jpg", label: "Woman, 30s" },
  samples.find((x) => x.use.includes("target")) || { file: "target-1.jpg", label: "Rainy street" }];
function emptyStage() {
  const [face, scene] = pair();
  const fig = (x, cls, caption) => h("figure", {}, h("img", { class: cls, src: `assets/samples/${x.file}`, alt: "" }), h("figcaption", {}, caption));
  return h("div", { class: "fs-teach" },
    h("div", { class: "fs-teach-pair" }, fig(face, "face", "Face"), h("span", { class: "fs-teach-arrow", html: ARROW }), fig(scene, "scene", "Target: a photo or video")),
    h("h2", {}, "Put one face into another picture"),
    h("p", {}, "Pick a clear, front-facing face, then the photo or video to put it in. Drop files on either card, or start with an example."),
    button("secondary", "Try an example pair", { onClick: tryPair, attrs: { "data-act": "fs-try" } }));
}

// ---- running and waiting ---------------------------------------------------------------------------------------
const swapName = (p) => `${stem(p.source_name) || "the face"} into ${stem(p.target_name) || `the ${kindOf(p.target || "").toLowerCase()}`}`;
const stop = (job, act) => stopButton(job, { title: job.state === "queued" ? "Take this swap out of the queue" : "Stop this swap", attrs: { "data-act": act } });

// A waiting job's place in line (every screen's jobs) and the job just ahead of it
// n is kit's waitingIndex (the server's order); "after" and "starts in" still order by creation time
function place(job) {
  const busy = [...state.jobs.values()].filter((j) => j.state === "running" || j.state === "queued")
    .sort((a, b) => (b.state === "running") - (a.state === "running") || a.created - b.created);
  const i = busy.findIndex((j) => j.id === job.id), ahead = busy.slice(0, Math.max(0, i));
  const last = ahead.at(-1);
  const of = last && last.state === "running" && (last.params?.count || 1) > 1 ? ` ${Math.min(last.outputs.length + 1, last.params.count)}/${last.params.count}` : "";
  const engine = ahead.filter((j) => j.model === job.model); // it starts when the swap ahead of it is done
  const left = engine.length === 1 && engine[0].state === "running" ? timeLeft(engine[0]).replace(/^~(.*) left$/, "starts in about $1") : "";
  return { n: waitingIndex(job), after: last ? `after ${kindLabel(last.kind)}${of}` : "", left }; // n: among the waiting jobs only
}

// The stage while a swap runs or waits: the target dimmed, face → target, the progress and Stop inside the picture
const busyEls = new Map(); // job id -> {el, update}: kept across redraws so the pictures don't flicker
function busy(job) {
  let v = busyEls.get(job.id);
  if (!v) {
    const p = job.params, video = isVideo(p.target || "");
    const pic = (cls) => video ? h("video", { class: cls, src: `${upload(p.target)}#t=0.1`, muted: true, playsinline: true, preload: "metadata" }) : h("img", { class: cls, src: upload(p.target), alt: "" });
    const title = h("b", { class: "fs-busy-title" }), fill = h("i"), bar = h("div", { class: "fs-busy-bar" }, fill);
    const left = h("span"), right = h("span"), slot = h("span", { style: "display:contents" });
    const el = h("div", { class: "fs-busy", role: "status" }, pic("result fs-busy-bg"),
      h("div", { class: "fs-busy-over" },
        h("div", { class: "fs-busy-pair", "aria-hidden": "true" }, h("img", { class: "fs-busy-face", src: upload(p.source), alt: "" }), h("span", { html: ARROW }), pic("fs-busy-target")),
        title, bar, h("div", { class: "fs-busy-meta" }, left, right), slot));
    v = { el, update: (j) => {
      const waiting = j.state === "queued", at = waiting ? place(j) : null;
      title.textContent = `${waiting ? "Waiting to swap" : "Swapping"} ${swapName(j.params)}`;
      bar.hidden = waiting;
      fill.style.width = pct(j.progress || 0);
      left.textContent = waiting ? [`Waiting #${at.n}`, at.after].filter(Boolean).join(" · ") : j.stage || "Starting";
      right.textContent = waiting ? at.left : timeLeft(j).replace(/^~/, "about ");
      if (slot.dataset.state !== j.state) { slot.dataset.state = j.state; slot.replaceChildren(stop(j, "fs-stop")); }
    } };
    busyEls.set(job.id, v);
  }
  v.update(job);
  return v.el;
}

// Under the picture: the next swap in line (or the one running while you look at an older result), never over it
function line({ sel, running, waiting }) {
  const onStage = sel && !sel.outputs.length && (sel.state === "running" || sel.state === "queued");
  const job = onStage ? waiting.filter((j) => j.id !== sel.id).at(-1) : running;
  if (!job) return null;
  const at = job.state === "queued" ? place(job) : null;
  const text = at ? [h("b", {}, `Next swap · Waiting #${at.n}`), h("span", { class: "fs-line-meta" }, [at.after, at.left].filter(Boolean).join(" · "))]
    : [h("b", {}, `Swapping ${swapName(job.params)}`), h("span", { class: "fs-line-meta" }, [pct(job.progress || 0), timeLeft(job)].filter(Boolean).join(" · "))];
  return h("div", { class: "fs-line", role: "status" }, h("i", { class: `fs-dot${at ? "" : " run"}`, "aria-hidden": "true" }), text, h("span", { class: "grow" }),
    button("quiet", "Queue", { compact: true, title: "Open the queue: reorder or stop jobs", onClick: () => openQueue(), attrs: { "data-act": "fs-queue" } }),
    stop(job, "fs-line-stop"));
}

// Before/after on a picture result: the target as it was under the result, a handle to drag (or arrow keys).
// The canvas belongs to studio.js and redraws itself, so the result is wrapped again whenever it lands back on the stage.
const wrapped = new WeakMap();
function beforeAfter(stage) {
  const img = [...stage.children].find((el) => el.matches("img.result:not(.live)"));
  if (!img) return;
  let wrap = wrapped.get(img);
  if (!wrap) {
    const path = decodeURIComponent(new URL(img.src).pathname.replace(/^\/outputs\//, ""));
    const job = jobsOf("faceswap").find((j) => j.outputs.includes(path));
    const target = job?.params.target;
    if (!target || isVideo(target)) return;
    const range = h("input", { type: "range", min: 0, max: 100, value: 50, "aria-label": "Before and after", title: "Drag, or ← → to compare; Space flips Before / After",
      "aria-keyshortcuts": "ArrowLeft ArrowRight Space" });
    wrap = h("div", { class: "before-after", style: "--pos:50%" },
      h("img", { class: "before", src: upload(target), alt: "Before", onerror: () => wrap.classList.add("no-before") }),
      h("span", { class: "ba-line", "aria-hidden": "true" }, h("i", { html: CHEVRONS })),
      h("span", { class: "ba-tag left" }, "Before"), h("span", { class: "ba-tag right" }, "After"),
      range);
    const move = (v) => { range.value = v; range.oninput(); };
    range.oninput = () => { wrap.style.setProperty("--pos", `${range.value}%`); range.setAttribute("aria-valuetext", `${range.value}% before`); };
    range.onkeydown = (e) => { // ← → in steps of 5; Space: all Before, again: all After
      const step = { ArrowLeft: -5, ArrowRight: 5 }[e.key];
      if (step) { e.preventDefault(); move(Math.max(0, Math.min(100, +range.value + step))); }
      if (e.key === " ") { e.preventDefault(); move(+range.value === 100 ? 0 : 100); }
    };
    range.ondblclick = () => img.dispatchEvent(new MouseEvent("dblclick")); // the full-size preview, as on other results
    wrapped.set(img, wrap);
  }
  img.replaceWith(wrap);
  wrap.prepend(img);
}

export function faceswapView() {
  build();
  loaded.then(() => controls.isConnected && !controls.querySelector(".fs-examples") && build());
  const root = studio("faceswap", controls, {
    onReuse: (job) => { restore(form, job.params); remember(job.params); build(); },
    onInput: (p) => { form.target = p.target; build(); },
    actions, tile, busy, line, empty: emptyStage, failure, look: { caption },
  });
  root.classList.add("fs-studio");
  const stage = root.querySelector(".stage");
  const watch = new MutationObserver(() => beforeAfter(stage));
  watch.observe(stage, { childList: true });
  beforeAfter(stage);
  // Recent as shown: rebuilt when a swap adds a face or target to it (or the first own swap folds the examples)
  const recent = () => (own() ? [used("source"), used("target")].flat().map((x) => x.up).join() : "");
  let was = setup(), mine = recent();
  const off = subscribe((what) => {
    if (what === "models" && setup() !== was) { was = setup(); build(); }
    else if (what === "jobs" && recent() !== mine) { mine = recent(); build(); }
    else if (what === "jobs" || what === "models") reason();
  });
  const keys = (e) => { // ⌘↩ swaps from anywhere on this screen; ⌘C and ⌥⌘R act on the result shown
    if (document.querySelector("dialog[open], .menu, .lightbox") || !e.metaKey) return;
    if (e.key === "Enter") { e.preventDefault(); go.click(); return; }
    const shown = current && root.querySelector(".result-bar") && !e.target.closest?.("textarea, select, input:not([type=range])");
    const letter = /^Key[A-Z]$/.test(e.code) ? e.code[3].toLowerCase() : e.key.toLowerCase(); // ⌥ changes e.key ("®")
    if (shown && e.altKey && letter === "r") { e.preventDefault(); api.reveal(current.job.id).catch((err) => toast(err.message, true)); }
    else if (shown && !e.altKey && letter === "c" && !getSelection().toString() && !isVideo(current.job.outputs[current.index] || "")) { e.preventDefault(); copyImage(current.job, current.index); }
  };
  document.addEventListener("keydown", keys);
  const cleanup = root.cleanup;
  root.cleanup = () => { watch.disconnect(); off(); document.removeEventListener("keydown", keys); cleanup?.(); };
  return root;
}
