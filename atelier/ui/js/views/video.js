import { chooseLine, dropZone, h, toast } from "../ui.js";
import { ago, aspectOf, avatarPicker, fit, generate, modelPicker, plainPrompt, promptChips, recentPanel, restore, RETRY_DROP, studio, teamNames, withChips, withPeople } from "./studio.js";
import { api, jobsOf, setting, state, subscribe, teamOf } from "../store.js";
import { button, didntFinish, fmt, icon, makeRow, missingModel, modelName, queueLine, rovingFocus, statusText, stopButton, waitingIndex } from "../kit.js";
import { openQueue } from "./queue.js";
import { enhancer, hint as chips } from "./enhance.js";

const SIZES = { "16:9": [1280, 704], "9:16": [704, 1280], "1:1": [960, 960], "3:2": [768, 512] };
// seconds, one row for every length (r4 #26): past the model's longest clip it is one job of joined clips (long_video.py)
const LENGTHS = [3, 5, 10, 15, 30, 60, 90];
const form = { model: null, prompt: "", negative_prompt: "", ratio: "16:9", width: 1280, height: 704, seconds: 5, fps: 24, seed: "", image: null, aspect: null, fast: false, avatars: [], face_lock: true, vary_expression: true, vary_hair: false,
  from: null }; // from: the start image is a frame of a clip (R2 V4): {label: "Last frame", prompt, ratio}
// "Original": the start image's shape at the pixel count of the model's default size, on LTX's grid (engines.GRID)
const PIXELS = 1280 * 704, GRID = [64, 256, 1920];
const original = () => { form.ratio = "Original"; [form.width, form.height] = fit(form.aspect, PIXELS, GRID); };

// ---- how long a clip takes: the last runs on this Mac, per mode, scaled by frames × pixels ----------------------
// shortcut: linear in frames × pixels and blind to model loading; good to "about N min", fit a curve if it is off
const BASE = 121 * 1280 * 704, DEFAULT_SECONDS = { best: 360, fast: 120 }; // 5 s at 16:9 on an M3 Ultra, before any run
const videoModel = () => state.models.find((m) => m.kind === "video" && m.status.state === "installed");
const lowMemory = () => !!videoModel()?.low_memory; // docs/LOW_MEMORY.md
const clipMax = () => videoModel()?.clip_seconds || 10; // the longest single clip
// frames of each clip a length is made of: long_video.plan on the server, kept in step
const clipsOf = (seconds, fps) => {
  const frames = seconds * fps + 1, longest = Math.floor((clipMax() * fps) / 8) * 8 + 1;
  if (frames <= longest) return [frames];
  const n = Math.ceil((frames - 1) / (longest - 1));
  return Array(n).fill(Math.max(8, Math.round((frames - 1) / n / 8) * 8) + 1);
};
const rateRuns = (fast, low) => jobsOf("video").filter((j) => j.kind === "video" && j.state === "done" && j.started && j.finished && !!j.params.fast === fast && j.params.frames && j.params.width && !!j.params.low_memory === low).slice(0, 5);
function rate(fast, other = true) {
  const low = lowMemory(); // low-memory runs are slower: only runs in the same mode count
  const runs = rateRuns(fast, low);
  const first = videoModel()?.estimate_s; // the server's guess for this Mac and mode: {best, fast} seconds for 5 s at 16:9
  const guess = (f) => (first?.[f ? "fast" : "best"] ?? DEFAULT_SECONDS[f ? "fast" : "best"]) / BASE;
  // no run in this mode yet: the other mode's runs scaled by the guessed ratio, so Fast never just repeats Best (r4 #26)
  if (!runs.length) return other !== false && rateRuns(!fast, low).length ? rate(!fast, false) * (guess(fast) / guess(!fast)) : guess(fast);
  return runs.reduce((s, j) => s + (j.finished - j.started) / (j.params.frames * j.params.width * j.params.height), 0) / runs.length;
}
// a long video: its clips one after another, each estimated as a single clip
const timeOf = (fast) => rate(fast) * clipsOf(form.seconds, form.fps).reduce((a, f) => a + f, 0) * form.width * form.height + (form.avatars?.length && !form.image ? 60 : 0);
const estimate = (fast) => (fast ? Math.min(timeOf(true), timeOf(false)) : timeOf(false)); // a few slow Fast runs never make Fast read longer than Best
const about = (s) => (s < 60 ? "under a minute" : `about ${Math.round(s / 60)} min`);
const approx = (s) => (s < 60 ? "<1 min" : `~${Math.round(s / 60)} min`);
const clock = (s) => { const t = Math.max(0, Math.floor(s)); return `${(t / 60) | 0}:${String(t % 60).padStart(2, "0")}`; };

// ---- a clip's facts: "5 s", "16:9" -------------------------------------------------------------------------------
const RATIOS = [["16:9", 16 / 9], ["9:16", 9 / 16], ["1:1", 1], ["3:2", 3 / 2], ["2:3", 2 / 3], ["4:3", 4 / 3], ["3:4", 3 / 4]];
const shapeOf = (p) => {
  if (!p.width || !p.height) return "";
  const r = p.width / p.height, near = RATIOS.find(([, x]) => Math.abs(x - r) / x < 0.03);
  return near ? near[0] : `${p.width}×${p.height}`;
};
const secondsOf = (p) => Math.round(p.duration ?? ((p.frames || 1) - 1) / (p.fps || 24));
const since = (j) => { const a = ago(j.finished || j.created); return a === "now" ? "just now" : `${a} ago`; };

// ---- a run's phases, from the engine's stage text (engines/ltx_video.py, avatars.py) -------------------------------
const ORDER = ["wait", "load", "frame", "draft", "pass", "upscale", "refine", "encode"];
const clipOf = (job) => /^Clip (\d+) of (\d+)/.exec(job.stage || ""); // a long video's "Clip 2 of 6 · Draft · step 3/8"
function phaseOf(job) {
  const s = (job.stage || "").replace(/^Clip \d+ of \d+( · )?/, "");
  if (job.state === "queued") return "wait";
  if (/^Loading|\d+ of \d+ GB/.test(s)) return "load";
  if (/^Start frame/.test(s)) return "frame";
  if (/^Draft/.test(s)) return "draft";
  if (/^Upscaling/.test(s)) return "upscale";
  if (/^Refine/.test(s)) return "refine";
  if (/^(Encoding|Locking|Measuring|Joining)/.test(s)) return "encode";
  if (/^step/.test(s)) return "pass";
  return "load";
}
const draftReady = (job) => !job.params.fast && ["upscale", "refine", "encode"].includes(phaseOf(job));
// the picture of a run before it has a clip: the draft's first frame (server PREVIEWS), else the start image
const previewOf = (job) => draftReady(job) ? `/api/jobs/${job.id}/preview?s=draft`
  : job.params.image ? `/uploads/${encodeURIComponent(job.params.image)}` : null;

const marks = new Map(); // job id (and clip) -> {phase: when first seen}, for "Draft ✓ 0:41"
function mark(job) {
  const key = `${job.id}/${clipOf(job)?.[1] || ""}`; // each clip of a long video has its own steps
  const m = marks.get(key) || marks.set(key, {}).get(key);
  m[phaseOf(job)] ??= Date.now() / 1000;
  return m;
}


// The running or waiting card (ux2 board 2, v6 + v7): what it does in the mode you picked, time so far and left, Stop
function progressCard(job, { others }) {
  const stop = stopButton(job, { title: job.state === "queued" ? "Take this video out of the queue" : "Stop this video", attrs: { "data-act": "stop" } });
  const queue = (label) => h("button", { class: "link-btn", "data-act": "queue", title: "Open the queue: reorder or stop jobs", onclick: () => openQueue() }, label);
  if (job.state === "queued")
    return h("div", { class: "progress-card vcard", role: "status" },
      h("div", { class: "vcard-head" },
        h("div", {}, h("h3", {}, `Waiting #${waitingIndex(job)}`), h("p", {}, startsAfter(job))),
        stop),
      queue("Queue ›"));
  const m = mark(job), phase = phaseOf(job), now = Date.now() / 1000;
  const elapsed = job.started ? now - job.started : 0;
  const p = job.progress || 0;
  const left = leftOf(job);
  // loading says only loading (R2 V2): how much of the model is in memory, no steps that all read "next"
  if (phase === "load") {
    const gb = /(\d+) of (\d+) GB/.exec(job.stage || "");
    return h("div", { class: "progress-card vcard", role: "status" },
      h("div", { class: "vcard-head" },
        h("div", {}, h("h3", {}, `Loading ${modelName(job.model)}`),
          h("p", {}, gb ? `${gb[1]} of ${gb[2]} GB into memory · the first run after a restart takes longer` : "Reading the model into memory")),
        others > 0 && queue(`${others} waiting ›`), stop),
      h("div", { class: "bar load" }, h("i", { style: `width:${gb ? Math.round((gb[1] / gb[2]) * 100) : 0}%` })));
  }
  const steps = job.params.fast ? [["One pass", ["pass"]], ["Save", ["encode"]]]
    : [["Draft", ["draft"]], ["Upscale", ["upscale"]], ["Refine", ["refine", "encode"]]];
  if (teamOf(job.params).length && !job.params.image) steps.unshift(["Start frame", ["frame"]]);
  const at = ORDER.indexOf(phase);
  const stepNo = /step (\d+)\s*\/\s*(\d+)/.exec(job.stage || "");
  const rows = steps.map(([name, phases], i) => {
    const first = ORDER.indexOf(phases[0]), last = ORDER.indexOf(phases.at(-1));
    const state_ = at > last ? "done" : at >= first ? "now" : "next";
    let sub;
    if (state_ === "done") {
      const t0 = m[phases[0]], t1 = steps[i + 1] && m[steps[i + 1][1][0]];
      sub = t0 && t1 ? fmt.duration(t1 - t0) : "Done";
    } else if (state_ === "now") {
      sub = phase === "encode" ? (job.stage?.startsWith("Encoding") ? "Saving the file" : job.stage) : stepNo ? `step ${stepNo[1]} of ${stepNo[2]}` : phase === "upscale" ? "a few seconds" : "starting";
    } else sub = i === steps.length - 1 && left != null ? about(left) : "next";
    return h("li", { class: `vstep ${state_}` }, h("span", { class: "dot", "aria-hidden": "true" }),
      h("div", {}, h("b", {}, name), h("small", {}, sub)), h("span", { class: "sr-only" }, state_ === "done" ? "done" : state_ === "now" ? "in progress" : "to do"));
  });
  return h("div", { class: "progress-card vcard", role: "status" },
    h("div", { class: "vcard-head" },
      h("div", {},
        h("h3", {}, statusText(job).split(" · ").slice(0, clipOf(job) ? 2 : 1).join(" · ")), // "Video · clip 2 of 4": the status line's words (the steps are below)
        h("p", {}, [elapsed >= 1 && `${clock(elapsed)} so far`, left != null && `${about(left)} left`].filter(Boolean).join(" · ") || "Starting")),
      others > 0 && queue(`${others} waiting ›`), stop),
    h("ol", { class: "vsteps" }, rows),
    h("div", { class: "bar" }, h("i", { style: `width:${Math.round(p * 100)}%` })));
}

// seconds left of a running job from its progress so far, or null (loading, too early to tell)
function leftOf(job) {
  const p = job.progress || 0, elapsed = job.started ? Date.now() / 1000 - job.started : 0;
  return phaseOf(job) !== "load" && p >= 0.03 && p < 1 ? (elapsed * (1 - p)) / p : null;
}
// "Starts after Image 1 of 3, in about 1 min": what runs first, and when this one starts if it is next
function startsAfter(job) {
  const all = [...state.jobs.values()];
  const first = all.find((j) => j.state === "running");
  const ahead = waitingIndex(job) > 1;
  const left = first && first.progress >= 0.03 && first.started ? ((Date.now() / 1000 - first.started) * (1 - first.progress)) / first.progress : null;
  return first ? `Starts after ${statusText(first).split(" · ")[0]}${!ahead && left != null ? `, in ${about(left)}` : ""}` : "Starts when the Mac has room";
}

// A video you are not watching (R2 V2): one slim line above the toolbar of the clip you are, never a card over it.
// The place in line is the tile's ("Waiting #2" there, "#2" here).
function slimLine(job) {
  const n = job.state === "queued" ? waitingIndex(job) : 0, load = job.state === "running" && phaseOf(job) === "load";
  const text = plainPrompt(job.params), short = text.length > 34 ? `${text.slice(0, 32).trimEnd()}…` : text;
  const left = leftOf(job);
  const sep = "\u00a0· "; // a no-break space before the dot: when the line wraps, the "·" stays at the end of the line above
  const head = n ? `Video${sep}Waiting #${n}` : load ? `Loading ${modelName(job.model)}` : clipOf(job) ? `Video${sep}clip ${clipOf(job)[1]} of ${clipOf(job)[2]}` : "Video";
  const tail = n ? startsAfter(job) : load ? "" : [`${Math.round((job.progress || 0) * 100)}%`, left != null && `${about(left)} left`].filter(Boolean).join(sep);
  return h("div", { class: "vline", role: "status" },
    h("span", { class: "vline-n", "aria-hidden": "true" }, n ? `#${n}` : icon("video")),
    // the tail's "·" is an item of its own: a tail that wraps to a second line leaves it behind
    h("p", {}, h("b", {}, head), short && h("span", { class: "vline-q" }, `${sep}“${short}”`), tail && h("span", { class: "vline-s" }, sep), tail && h("span", { class: "vline-t" }, tail)),
    h("button", { class: "link-btn", "data-act": "queue", title: "Open the queue: reorder or stop jobs", onclick: () => openQueue() }, "Queue ›"),
    stopButton(job, { title: n ? "Take this video out of the queue" : "Stop this video", attrs: { "data-act": "stop" } }));
}

// The stage while a run has no clip yet (v5): its draft frame or start image at the clip's shape, never the welcome.
// A run that didn't finish keeps the same frame, dimmed, with its error card on it (R2 V1).
let busyEl = null;
function busyStage(job) {
  const failed = job.state === "error";
  const src = failed ? (job.params.image ? `/uploads/${encodeURIComponent(job.params.image)}` : null) : previewOf(job), key = `${job.id}|${src}|${job.state}`;
  if (busyEl?.dataset.key === key) return busyEl;
  const { width = 1280, height = 704 } = job.params;
  const label = failed ? null : draftReady(job) ? `Draft preview · ${width / 2}×${height / 2}` : src ? "Start image" : job.state === "queued" ? "Waiting to start" : job.params.fast ? "The clip shows here when it is done" : "The draft frame shows here";
  busyEl = h("figure", { class: `busy-frame${failed ? " failed" : ""}`, "data-key": key, "data-notes": "", style: `--ar:${width / height}` },
    src && h("img", { src, alt: "", onerror: (e) => e.target.remove() }),
    !src && !failed && h("div", { class: "busy-shape" }, icon("video"), `${shapeOf(job.params)} · ${secondsOf(job.params)} s`),
    label && src && h("figcaption", {}, label));
  return busyEl;
}

// ---- a run that didn't finish (R2 V1): its own tile and frame, until you remove it -------------------------------
const removing = new Set(); // runs removed with Undo still possible: hidden here, deleted when the Undo toast goes
const failedRun = (j) => j.kind === "video" && j.state === "error" && !j.outputs.length && !removing.has(j.id) && !/^Stopped\b/.test(j.error || ""); // a stop is not a failure
function failTile(j, { sel, pick }) {
  const why = didntFinish(j), prompt = plainPrompt(j.params) || "Video";
  return h("div", { class: `thumb fail${sel ? " sel" : ""}`, role: "option", "aria-selected": String(sel), "data-id": j.id, onclick: pick,
    title: `${why.line} · ${prompt}`, "aria-label": `Didn't finish · ${prompt}` },
    j.params.image && h("img", { src: `/uploads/${encodeURIComponent(j.params.image)}`, alt: "", onerror: (e) => e.target.remove() }),
    sel && h("span", { class: "check", "aria-label": "Shown" }),
    h("span", { class: "fail-mark" }, icon("alert"), "Didn't finish"));
}
// Out of memory while another model of this app still holds memory: name it, with the Monitor's own Unload
const engineModel = (name) => {
  const ids = state.models.filter((m) => m.engine === name).map((m) => m.id);
  const last = [...state.jobs.values()].filter((j) => ids.includes(j.model)).sort((a, b) => (b.started || 0) - (a.started || 0))[0];
  return modelName(last?.model || ids[0]) || name;
};
function stillLoaded(job) {
  if (!/memory/i.test(job.error || "")) return null;
  const mine = state.models.find((m) => m.id === job.model)?.engine;
  const others = (state.system?.engines || []).filter((e) => e.name !== mine);
  if (!others.length) return null;
  return h("div", { class: "still-loaded" }, others.map((e) => {
    const name = engineModel(e.name);
    const row = h("p", {}, h("span", {}, "Still loaded: "), h("b", {}, [name, e.memory && fmt.bytes(e.memory, { memory: true })].filter(Boolean).join(" · ")),
      button("secondary", "Unload", { compact: true, title: `Free the memory ${name} holds (as Monitor's Unload)`,
        onClick: () => api.unloadEngine(e.name).then(() => { toast(`${name} unloaded`); row.remove(); }, (err) => toast(`Couldn't unload ${name}: ${err.message}`, true)) }));
    return row;
  }));
}

// The toolbar under a run without a clip (running, waiting or didn't finish): what it is, Reuse settings, Remove
function runBar(job, { reuse, remove }) {
  const when = job.state === "error" ? `failed ${since(job)}` : job.state === "queued" ? "waiting" : job.started ? `started ${since({ finished: job.started })}` : "starting";
  const [first, ...rest] = [plainPrompt(job.params) || "Video", `${secondsOf(job.params)} s`, shapeOf(job.params), job.params.fast ? "Fast" : "Best", modelName(job.model), when].filter(Boolean);
  return h("div", { class: "result-bar", role: "group", "aria-label": "Run" },
    h("p", { class: "result-caption", title: job.params.prompt || null }, h("b", {}, first), h("span", { class: "cap-meta" }, rest.join(" · "))),
    h("div", { class: "result-acts" },
      button("secondary", "Reuse settings", { icon: "reuse", title: "Put this run's prompt and settings back on the left", onClick: () => reuse(job) }),
      job.state === "error" && button("secondary", "Remove", { icon: "trash", title: "Remove this run from the strip (Undo in the message)", onClick: () => remove(job) })));
}

// ⋯ and toolbar icons of a clip (R2 V4): every menu row has one
const TILES = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5"/></svg>';
const NEXT = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12h15M13 6l6 6-6 6"/></svg>';
const FRAME = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2.5"/><path d="M3 9h18"/></svg>';
const short = (text, n = 26) => (text.length > n ? `${text.slice(0, n - 2).trimEnd()}…` : text);

const installedVideo = () => state.models.filter((m) => m.kind === "video" && m.status.state === "installed");

export function videoView() {
  const go = button("make", "Generate video", { kbd: "⌘↩", cls: "go" });
  const foot = makeRow(go);
  const body = h("div", { class: "composer-body" });
  const controls = h("div", { class: "controls pinned vcomposer" }, body, h("div", { class: "composer-foot" }, foot));
  let missing = null, missingTop = null; // the missing-model cards (stage, composer), kept so download progress and focus survive redraws
  // clips already made: the stage shows them, so the composer offers the install instead (a removed model, not only first run)
  const hasClips = () => jobsOf("video").some((j) => j.kind === "video" && j.outputs.length);
  let clipsShown = hasClips();
  const reuse = (job) => {
    form.from = null;
    restore(form, { ...job.params, prompt: plainPrompt(job.params), avatars: teamOf(job.params), model: job.model, seconds: Math.round((job.params.frames - 1) / job.params.fps) }, SIZES);
    if (!setting("prompt_helper")) Object.assign(chips, { camera: job.params.camera ?? null, motion: job.params.motion ?? null }); // its chips come back too
    if (form.ratio !== "Original") form.aspect = null; // another image: measure it, so Original can be offered
    const img = form.image;
    if (img && !form.aspect) aspectOf(img).then((a) => { if (form.image === img) { form.aspect = a; build(); } }, () => {});
    build();
  };
  const recent = recentPanel("video", form, SIZES, { reuse, rebuild: () => build(),
    settings: () => ({ width: form.width, height: form.height, seconds: form.seconds, fps: form.fps, fast: form.fast }) });

  // the line under Generate video: what you get and about how long it takes (v2), or why it is off (v13)
  const why = foot.querySelector(".make-why");
  const showFoot = () => {
    if (!installedVideo().length) return foot.setReason("Install a video model first", true);
    const empty = !form.prompt.trim(); // a start image may go without a prompt (owner, 2026-12-06); without one a prompt is needed
    if (empty && !form.image) return foot.setReason("Write a prompt, or add a start image", true);
    if (!go.hasAttribute("aria-busy")) go.disabled = false; // not while generate() adds it to the queue
    const busy = queueLine();
    const cont = form.image && form.from; // one line: the size makes way for the queue or the continued clip
    const chipped = !setting("prompt_helper") && (chips.camera || chips.motion);
    const clips = clipsOf(form.seconds, form.fps).length; // a long video says how it is made
    why.replaceChildren(empty ? `No prompt: the photo moves ${chipped ? "as Camera and Motion say" : "naturally"} · ` : "",
      `${fmt.duration(form.seconds)} · ${form.ratio || shapeOf(form)} · ${busy || cont || empty || clips > 1 ? "" : `${form.width}×${form.height} · `}${form.fast ? "Fast" : "Best"} · `,
      h("b", {}, about(estimate(form.fast))), ...(cont ? [" · continues a clip"] : busy ? [` · ${busy}`] : lowMemory() ? [" · ", h("span", { class: "nowrap" }, "Low-memory mode")] : [])); // the server is this Mac: no "on this Mac" (r4 #11)
  };

  // a segmented control: one tab stop, arrows move, ↩ / Space pick
  const seg = (name, options, value, pick) => {
    const g = h("div", { class: "seg vseg", role: "radiogroup", "aria-label": name }, options.map(([v, label, small, title]) =>
      h("button", { type: "button", role: "radio", "aria-checked": String(v === value), class: v === value ? "on" : "", title: title || null, "data-k": `${name}:${v}`, onclick: () => pick(v) },
        label, small && h("small", {}, small))));
    rovingFocus(g, "button");
    g.querySelectorAll("button").forEach((b) => (b.tabIndex = b.classList.contains("on") || (!g.querySelector(".on") && b === g.firstChild) ? 0 : -1));
    return h("div", { class: "clip-row" }, h("span", { class: "clip-label" }, name), g);
  };

  const startImage = (pickImage) => {
    const zone = dropZone({ label: icon("plus"), value: form.image, onChange: pickImage });
    zone.setAttribute("aria-label", form.image ? "Start image: click to replace" : "Start image: drop an image or click to choose");
    zone.setAttribute("role", "button");
    zone.onkeydown = (e) => { if ((e.key === "Enter" || e.key === " ") && e.target === zone) { e.preventDefault(); zone.click(); } };
    const examples = h("div", { class: "start-examples" });
    // "scene": example start images without people (index.json); Image keeps its own "start" row
    fetch("assets/samples/index.json").then((r) => (r.ok ? r.json() : [])).catch(() => []).then((list) =>
      examples.replaceChildren(...list.filter((x) => x.use.includes("scene")).slice(0, 4).map((x) =>
        h("button", { type: "button", title: x.label, "aria-label": `Use the example ${x.label}`, onclick: async () => {
          try { pickImage((await api.useSample(x.file)).name); } catch (e) { toast(e.message, true); }
        } }, h("img", { src: `assets/samples/${x.file}`, alt: "", loading: "lazy" })))));
    if (form.image && form.from) // a frame of a clip: say which, and that its shape is kept (R2 V4)
      return h("div", { class: "start-slot from" }, zone,
        h("div", { class: "start-side" },
          h("span", {}, h("b", {}, form.from.label), ` of “${short(form.from.prompt)}”`),
          h("span", { class: "start-kept" }, form.ratio === "Original" || form.ratio === form.from.ratio ? `${form.ratio === "Original" ? "Its shape" : form.ratio} kept · `
            : `${form.ratio}, not the clip's shape · `,
            h("button", { type: "button", class: "link-btn", onclick: () => pickImage(null) }, "Remove"))));
    return h("div", { class: "start-slot" }, zone,
      h("div", { class: "start-side" },
        chooseLine(form.image ? "Drop another image" : "Drop an image", () => zone.click(), ([n]) => pickImage(n)),
        examples));
  };

  // Camera and Motion without the helper (with it they sit on the Enhance card): Auto first (r4 #21), one of each, a second click goes back to Auto;
  // Generate appends the words to the prompt it sends, the box keeps yours (as Image's Style chips)
  let chipFocus = null; // the chip just clicked: focused again once the rows, filled after the rebuild, are back
  const chipRows = () => {
    const box = h("div", { class: "prompt-chips" });
    api.prompts().then((all) => { box.replaceChildren(...[["camera", "Camera"], ["motion", "Motion"]].filter(([k]) => all.video_chips?.[k]?.length).map(([k, name]) =>
      h("div", { class: "chip-row", role: "group", "aria-label": name }, h("span", { class: "chip-row-label", "aria-hidden": "true" }, name),
        [{ value: null, label: "Auto", suffix: "" }, ...all.video_chips[k]].map((c) => h("button", { type: "button", class: `chip sm${chips[k] === c.value ? " on" : ""}`, "aria-pressed": String(chips[k] === c.value), "data-k": `${k}:${c.value}`,
          title: c.value == null ? "Leave it to your prompt" : `Adds “${c.suffix.slice(2)}”`, onclick: () => { chips[k] = chips[k] === c.value ? null : c.value; chipFocus = `${k}:${c.value}`; build(); } }, c.label)))));
      if (chipFocus) box.querySelector(`[data-k="${CSS.escape(chipFocus)}"]`)?.focus();
      chipFocus = null;
    }, () => {});
    return box;
  };
  const enh = enhancer("video", { get: () => form.prompt, model: () => form.model, hidden: () => !installedVideo().length,
    set: (text) => { form.prompt = text; build(); controls.querySelector("textarea")?.focus(); } });
  const build = () => {
    const focusKey = controls.contains(document.activeElement) ? document.activeElement.dataset.k : null;
    const ready = installedVideo().length > 0;
    clipsShown = hasClips();
    const model = !ready && clipsShown && state.models.find((x) => x.kind === "video");
    const av = form.avatars?.length ? teamNames(form.avatars) : "";
    const prompt = h("textarea", { "data-k": "prompt", "aria-label": "Prompt", placeholder: av ? `Where ${av} ${form.avatars.length > 1 ? "are" : "is"} and what happens: "${form.avatars.length > 1 ? "they walk along the shore at sunset, talking" : "walks along the shore at sunset, waves, wind"}"…` : form.image ? "Optional: what happens in the picture, the camera, sounds. Leave it empty and the photo moves naturally." : "Describe the scene, the motion and the camera. Mention sounds and speech too." }, form.prompt);
    prompt.oninput = () => { const was = !form.prompt.trim(); form.prompt = prompt.value; if (was !== !form.prompt.trim()) showFoot(); };
    prompt.onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) go.click(); }; // a handler that returns false cancels the key
    const neg = h("input", { type: "text", placeholder: "Things to avoid (optional)", value: form.negative_prompt, "aria-label": "Things to avoid" });
    neg.oninput = () => (form.negative_prompt = neg.value);
    const seed = h("input", { type: "number", placeholder: "Random", value: form.seed, "aria-label": "Seed" });
    seed.oninput = () => (form.seed = seed.value);
    const fps = h("input", { type: "range", min: 12, max: 30, step: 1, value: form.fps, "aria-label": "Frame rate" });
    const fpsOut = h("output", {}, `${form.fps} fps`);
    fps.oninput = () => { form.fps = Number(fps.value); fpsOut.textContent = `${form.fps} fps`; showFoot(); };
    // a new start image switches to its own shape; removing it brings back 16:9 if Original was on
    const pickImage = async (n) => {
      form.image = n;
      form.from = null;
      if (!n && form.ratio === "Original") { form.ratio = "16:9"; [form.width, form.height] = SIZES["16:9"]; }
      if (n) try { form.aspect = await aspectOf(n); original(); } catch { form.aspect = null; } // unreadable here: keep the shape
      if (form.image === n) build();
    };
    const shapes = [form.image && form.aspect && "Original", ...Object.keys(SIZES)].filter(Boolean);
    const lengths = LENGTHS.includes(form.seconds) ? LENGTHS : [...LENGTHS, form.seconds].sort((a, b) => a - b); // a reused 8 s clip keeps its length
    const joined = clipsOf(form.seconds, form.fps).length;
    const people = avatarPicker(form, build);
    const hint = people.querySelector?.(".av-lbl small"); // v14: this screen makes clips, not pictures
    if (hint) hint.textContent = hint.textContent.replace("every picture", "every clip");
    body.replaceChildren(...[
      h("header", {}, h("h1", {}, "Video"),
        h("p", { class: "sub" }, av && !form.image ? `${av} in a short clip with sound. A start frame of them in the scene is drawn first (about a minute).` : "Short clips with sound, from a prompt or a start image.")),
      model && (missingTop ??= missingModel({ screen: "Video", model, text: "Your clips stay here. Install the model again to make new ones." })),
      h("div", { class: "vform", inert: !ready, "aria-disabled": String(!ready) },
        ready && modelPicker("video", Object.assign(form, { onModel: build })),
        h("div", { class: "field" }, h("div", { class: "label-row" }, h("label", {}, "Prompt"), enh.button), withPeople(form, prompt), !setting("prompt_helper") && chipRows(), promptChips("video", form, SIZES, build, { style: false })),
        h("div", { class: "field" }, h("label", {}, "Start image", h("span", { class: "opt" }, "optional")), startImage(pickImage)),
        people,
        h("div", { class: "field clip" }, h("label", {}, "Clip"),
          seg("Shape", shapes.map((r) => [r, r, null, r === "Original" ? "The start image's own shape" : null]), form.ratio, (r) => {
            if (r === "Original") original(); else { form.ratio = r; [form.width, form.height] = SIZES[r]; }
            build();
          }),
          seg("Length", lengths.map((s) => [s, fmt.duration(s), null, clipsOf(s, form.fps).length > 1 ? `${clipsOf(s, form.fps).length} clips, each starting from the last frame of the one before, joined into one video` : null]),
            form.seconds, (s) => { form.seconds = s; build(); }),
          joined > 1 && h("p", { class: "clip-note" }, `Joined from ${joined} clips`),
          seg("Quality", [[false, "Best", approx(estimate(false)), "Draft at half size, upscale, then refine at full size"], [true, "Fast", approx(estimate(true)), "One pass at full size: quicker, a little less detail"]],
            form.fast, (f) => { form.fast = f; build(); })),
        h("details", {}, h("summary", {}, "Advanced: avoid, frame rate, seed"), h("div", {},
          h("div", { class: "field" }, h("label", {}, "Things to avoid"), neg),
          h("div", { class: "field" }, h("label", {}, "Frame rate", fpsOut), fps),
          h("div", { class: "field" }, h("label", {}, "Seed"), seed))),
        recent),
    ].filter(Boolean));
    showFoot();
    enh.refresh();
    if (focusKey) controls.querySelector(`[data-k="${CSS.escape(focusKey)}"]`)?.focus();
  };
  go.onclick = () => {
    if (go.disabled) return;
    const { negative_prompt, width, height, seconds, fps, seed, image, fast } = form;
    const camera = setting("prompt_helper") ? null : chips.camera, motion = setting("prompt_helper") ? null : chips.motion; // the helper's own chips go into its rewrite
    const prompt = withChips(form.prompt, { camera, motion });
    const avatars = form.avatars?.length ? form.avatars : null;
    const shape = image && form.ratio === "Original" ? "original" : null; // the server sizes it from the image
    generate("video", form, { prompt, negative_prompt, width, height, shape, fps, frames: seconds * fps + 1, seed: seed === "" ? null : Number(seed), image, fast, camera, motion, avatars, face_lock: avatars ? form.face_lock : null, ...(avatars?.length === 1 && { vary_expression: form.vary_expression !== false, vary_hair: !!form.vary_hair }) }, go);
  };
  build();
  // a model installed (or removed) here or in Models, avatars loaded after the screen opened; the queue moves the foot
  let had = installedVideo().length, helperOn = !!setting("prompt_helper");
  const off = subscribe((w) => {
    if (w === "models" && installedVideo().length !== had) { had = installedVideo().length; build(); }
    else if (w === "avatars" || (w === "settings" && helperOn !== !!setting("prompt_helper"))) { helperOn = !!setting("prompt_helper"); build(); } // the chips move to or from the Enhance card
    else if (w === "jobs" || w?.finished) { showFoot(); if (!had && hasClips() !== clipsShown) build(); }
  });
  // Continue clip (R2 V4): a frame of the clip becomes the start image at the clip's shape; its prompt comes back,
  // selected, for you to change
  const playhead = () => document.querySelector(".studio-video .stage video")?.currentTime || 0;
  const continueFrom = async (job, index, at) => {
    try {
      const { name } = await api.frameOf(job.id, index, at === "last" ? "last" : at.toFixed(2));
      const p = job.params, ratio = Object.keys(SIZES).find((r) => SIZES[r][0] === p.width && SIZES[r][1] === p.height);
      Object.assign(form, { image: name, aspect: p.width / p.height, prompt: plainPrompt(p), ratio: ratio || "Original",
        from: { label: at === "last" ? "Last frame" : `Frame at ${clock(at)}`, prompt: plainPrompt(p) || "your clip", ratio: ratio || "Original" } });
      [form.width, form.height] = ratio ? SIZES[ratio] : [p.width, p.height];
      build();
      const box = controls.querySelector("textarea");
      box?.focus();
      box?.select();
    } catch (e) { toast(e.message, true); }
  };
  // a long video that stopped early (r4 #25): the missing clips, from its last frame, as one new job
  const rest = (job) => {
    const p = job.params, left = p.kept_clips != null && p.segments - p.kept_clips;
    if (!(left > 0)) return null;
    const seconds = Math.round((p.frames - 1) / p.fps) - Math.round(p.duration ?? 0);
    return { label: `Make the rest · ${left} ${left === 1 ? "clip" : "clips"}`, icon: NEXT, title: `Make the missing ${seconds} s from this video's last frame, with the same prompt and seed`,
      run: async () => {
        try {
          const { name } = await api.frameOf(job.id, 0, "last");
          const params = Object.fromEntries(Object.entries(p).filter(([k]) => !RETRY_DROP.includes(k) && k !== "shape"));
          await api.submit("video", job.model, { ...params, image: name, frames: seconds * p.fps + 1 });
          toast(`Making the rest · ${left} ${left === 1 ? "clip" : "clips"}`);
        } catch (e) { toast(e.message, true); }
      } };
  };
  const clipActions = (job, index, a) => ({
    buttons: [rest(job) || { label: "Continue clip", icon: NEXT, title: "Start the next clip from this one's last frame; its prompt comes back for you to change", run: () => continueFrom(job, index, "last") }, a.reuse,
      a.swap && button("secondary", a.swap.label, { icon: a.swap.icon, title: a.swap.title, onClick: a.swap.run, cls: "bt-squeeze" })], // icon only on a narrow canvas
    more: () => [
      { label: "Use this frame as start image", icon: FRAME, kbd: clock(playhead()), title: "The frame at the playhead becomes the start image", run: () => continueFrom(job, index, playhead()) },
      { label: "Continue from the last frame", icon: NEXT, run: () => continueFrom(job, index, "last") },
      "-", { label: "Show in Gallery", icon: TILES, href: "#gallery" }, a.copy, a.finder],
  });
  const root = studio("video", controls, {
    onReuse: reuse,
    actions: clipActions,
    cleanup: () => { off(); recent.cleanup(); enh.cleanup(); },
    overlay: enh.card,
    onInput: (p) => {  // a start image from another screen keeps its own shape
      Object.assign(form, { image: p.image, aspect: p.aspect, from: null });
      original();
      build();
    },
    look: {
      failed: failedRun,
      failTile,
      errorNote: stillLoaded,
      bar: (j) => runBar(j, { reuse, remove: removeRun }),
      slim: (j) => (j.kind === "video" ? slimLine(j) : null), // another screen's job keeps the card
      empty: () => {
        if (installedVideo().length) return null;
        const m = state.models.find((x) => x.kind === "video");
        return m && (missing ??= h("div", { class: "vmissing" }, missingModel({ screen: "Video", model: m, text: "It runs on this Mac. Install it once, then make clips offline." })));
      },
      busy: busyStage,
      progress: progressCard,
      preview: previewOf,
      meta: (j) => `▶ ${secondsOf(j.params)} s · ${shapeOf(j.params)}`,
      caption: (j) => [plainPrompt(j.params) || "Video", `${secondsOf(j.params)} s`, shapeOf(j.params), j.params.fast ? "Fast" : "Best", modelName(j.model), since(j)],
      player: true,
      // its own line under the caption: "Stopped · 15 s kept (1 of 2 clips) · during clip 2 of 2"
      note: (j) => j.params.long_note ? h("p", { class: "lock-note", role: "note" }, icon("alert"),
        h("span", {}, j.params.long_note, /^Stopped\b/.test(j.params.long_note) && j.params.kept_clips != null ? ` · during clip ${j.params.kept_clips + 1} of ${j.params.segments}` : "")) : null,
      stripEmpty: "Your videos will line up here.",
    },
  });
  root.classList.add("studio-video");
  // Remove a run that didn't finish: gone from the strip at once, deleted when the Undo toast has gone
  // shortcut: a window closed within those 8 s keeps the run; a server-side undo would need the job record kept
  function removeRun(job) {
    removing.add(job.id);
    root.render();
    root.querySelector(".strip .thumb[tabindex='0']")?.focus(); // the button pressed has gone: the keyboard stays in the strip
    const timer = setTimeout(() => { if (removing.delete(job.id)) api.remove(job.id).catch((e) => toast(e.message, true)); }, 8200);
    toast("Run removed", false, { label: "Undo", run: () => { clearTimeout(timer); removing.delete(job.id); root.render(); } });
  }
  return root;
}

// Avatars → "Use in Video": a clip of that person (a start frame is drawn first)
export function useAvatarInVideo(id) {
  Object.assign(form, { avatars: [id], image: null, prompt: "", from: null });
  if (form.ratio === "Original") { form.ratio = "16:9"; [form.width, form.height] = SIZES["16:9"]; }
  location.hash = "video";
}
