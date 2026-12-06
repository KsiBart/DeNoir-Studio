// The prompt helper on Image and Video (board "Proposed v2 · Prompt helper", backend prompt_helper.py): a quiet Improve prompt
// button on the Prompt label row (⌘E), shown only while Settings › Prompt helper is on, and one compare card over the
// canvas: yours, unchanged, beside the helper's version with the words it added underlined. Only "Use improved" (⌘↩)
// writes into the prompt box, with Undo; Keep mine (Esc) and every failure leave the box as it was.
//
//   enhancer(kind, {get, set, model, hidden, off}) -> {button, card, note, refresh, cleanup}
//     get() the prompt in the box; set(text) puts text in the box (and focuses it); model() the model id the prompt is
//     for; hidden() true where there is nothing to enhance with (no model); off() a reason the button is disabled ("" when
//     it isn't, e.g. an edit instruction). button (with its reason) goes on the label row; note and card go in the
//     composer under the prompt (R4 #31, #34); call refresh() after each rebuild and on each keystroke, cleanup() at close.

import { brandName, setting, subscribe } from "../store.js";
import { button, fmt, icon, modelName, pill, rovingFocus } from "../kit.js";
import { h, toast } from "../ui.js";
import { openSettings } from "./settings.js";

// The helper's words as runs [{text, added}]: added = not part of the longest common word sequence with yours
// (case and punctuation ignored), so the underline shows exactly what the helper put in.
export function diffWords(mine, theirs) {
  const key = (w) => w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  const a = mine.split(/\s+/).filter(Boolean).map(key), b = theirs.split(/\s+/).filter(Boolean), bk = b.map(key);
  const L = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--) L[i][j] = a[i] && a[i] === bk[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const runs = [];
  const push = (text, added) => { const last = runs.at(-1); if (last && last.added === added) last.text += ` ${text}`; else runs.push({ text, added }); };
  for (let i = 0, j = 0; j < b.length;) {
    if (i < a.length && a[i] && a[i] === bk[j]) { push(b[j], false); i++; j++; }
    else if (i < a.length && L[i + 1][j] >= L[i][j + 1]) i++;
    else { push(b[j], !!bk[j]); j++; } // a lone dash or quote is not "added"
  }
  return runs;
}
console.assert(JSON.stringify(diffWords("a cat, sleeping", "A ginger cat sleeping soundly.")) ===
  '[{"text":"A","added":false},{"text":"ginger","added":true},{"text":"cat sleeping","added":false},{"text":"soundly.","added":true}]', "diffWords");

// "Kept from yours / Dropped" (R2 V3): your own words, in phrases, that the helper's version still has or lost.
// Loose on purpose: "slow" survives as "slowly", order and small words (a, by, the) don't count.
const SMALL = new Set("a an the and or of in on at to by with for from into onto over under its it is are this that".split(" "));
const stem = (w) => { const k = w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, ""), s = k.replace(/(?:ly|ing|ed|es|s)$/, ""); return s.length >= 3 ? s : k; };
export function keptDropped(mine, theirs) {
  const there = new Set(theirs.split(/\s+/).map(stem));
  const out = { kept: [], dropped: [] };
  let run = null;
  for (const w of mine.split(/\s+/)) {
    const word = w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
    if (!word || SMALL.has(word.toLowerCase())) { run = null; continue; }
    const side = there.has(stem(word)) ? "kept" : "dropped";
    if (run?.side === side) run.words.push(word); else out[side].push((run = { side, words: [word] }).words);
    if (/[,.;:!?]$/.test(w)) run = null; // "wall, slow camera": two phrases
  }
  return { kept: out.kept.map((x) => x.join(" ")), dropped: out.dropped.map((x) => x.join(" ")) };
}
console.assert(JSON.stringify(keptDropped("a red bicycle by a stone wall, slow camera", "A bright red bicycle leans on an old stone wall. The camera pushes in slowly.")) ===
  '{"kept":["red bicycle","stone wall","slow camera"],"dropped":[]}', "keptDropped");

// Video's chips (R2 V3): how the camera moves, how much moves, what you hear. Sent as `hint` (prompt_helper.HINTS);
// null = Auto (your prompt decides). Remembered while the app runs; with the helper off Video's composer shows Camera and Motion itself
// and appends them to the prompt it sends (studio.withChips).
const CHIPS = [
  ["camera", "Camera", [[null, "Auto"], ["still", "Still"], ["slow push-in", "Slow push-in"], ["pan", "Pan"], ["orbit", "Orbit"], ["handheld", "Handheld"]]],
  ["motion", "Motion", [[null, "Auto"], ["subtle", "Subtle"], ["natural", "Natural"], ["lively", "Lively"]]],
  ["sound", "Sound", [["ambient", "Ambient"], ["speech", "Speech"], ["music", "Music"], ["silent", "Silent"]]],
];
export const hint = { camera: null, motion: null, sound: null };
// A camera move in your words that the helper dropped -> the Camera chip that says it (r4 #21): "slow camera" -> slow push-in
export function cameraChip(phrase) {
  const w = phrase.toLowerCase();
  return /\b(?:still|static|locked)\b/.test(w) ? "still" : /\bpush|\bdolly|\bzoom|\bslow\b.*\b(?:camera|move)/.test(w) ? "slow push-in"
    : /\bpan/.test(w) ? "pan" : /\borbit|\bcircl/.test(w) ? "orbit" : /\bhand-?held|\bshak/.test(w) ? "handheld" : null;
}
console.assert(cameraChip("slow camera") === "slow push-in" && cameraChip("panning") === "pan" && cameraChip("red bicycle") === null, "cameraChip");

const MAX_PROMPT = 4000; // prompt_helper.MAX_PROMPT
const hostOf = (url) => { try { return new URL(url).hostname; } catch { return url || ""; } };
const wait = (s) => (s >= 120 && s % 60 === 0 ? `${s / 60} min` : `${s} s`);
// what each answer looks like: title, pill [word, tone], the buttons' order (the first one is the primary)
const STATES = {
  no_model: { title: "No model loaded", pill: ["No model", "warn"], acts: ["again", "settings"] },
  unreachable: { title: "Can't reach the helper", pill: ["Unreachable", "err"], acts: ["again", "settings"] },
  // timeout: the wait the server used, sent with its answer (this page's copy of the setting can be stale)
  timeout: { title: (s) => `No answer in ${wait(s.wait ?? setting("prompt_helper_timeout"))}`, pill: ["Timed out", "err"], acts: ["again", "keep"] },
  blocked: { title: "Not used", pill: ["Blocked", "err"], acts: ["keep", "again"] },
  off: { title: "The prompt helper is off", pill: ["Off", "neutral"], acts: ["settings", "keep"] },
  error: { title: "The helper's answer can't be used", pill: ["Error", "err"], acts: ["again", "settings"] },
};

export function enhancer(kind, { get, set, model, hidden = () => false, off = () => "" }) {
  const btn = button("quiet", "Improve prompt", { icon: "sparkle", compact: true, cls: "bt-enhance", title: "Rewrite the prompt with the prompt helper (⌘E)",
    attrs: { "aria-keyshortcuts": "Meta+E" }, onClick: () => run() });
  const why = h("small", { class: "enh-why", id: `enh-why-${kind}` }); // a disabled Improve prompt says why, beside it (R2)
  btn.setAttribute("aria-describedby", why.id);
  const wrap = h("span", { class: "enh-wrap" }, why, btn);
  const note = h("p", { class: "enh-inline", role: "status", "aria-live": "polite" }); // a passing note under the prompt, not a toast (R4 #34)
  let noteTimer = null;
  const say = (text) => { note.textContent = text; clearTimeout(noteTimer); noteTimer = setTimeout(() => (note.textContent = ""), 4000); };
  const card = h("section", { class: "enh-card", hidden: true, "aria-label": "Prompt helper" });
  const said = h("span", { class: "sr-only", role: "status" }); // announces each new state once
  let ctrl = null, now = null, sent = "", tick = null; // the request in flight, what the card shows, the prompt sent
  let chipFocus = null; // the chip just picked, focused again after the card redraws

  const refresh = () => {
    btn.hidden = wrap.hidden = !setting("prompt_helper") || hidden();
    const reason = off() || (get().trim().length > MAX_PROMPT ? `Over ${MAX_PROMPT} characters` : ""); // the helper is never asked
    btn.disabled = !!reason;
    why.textContent = reason;
    if ((btn.hidden || reason) && !card.hidden) close(false);
  };
  const close = (refocus = true) => {
    ctrl?.abort();
    ctrl = null; now = null;
    clearInterval(tick);
    const inside = card.contains(document.activeElement);
    card.hidden = true;
    card.replaceChildren();
    if (refocus && inside) set(get()); // focus back in the prompt box, its text as it is
  };
  const use = () => {
    const before = get(), text = now.enhanced;
    close(false);
    set(text);
    toast("Improved prompt in the box", false, { label: "Undo", run: () => {
      if (get() === text) set(before);
      else say("You edited the prompt since, so Undo left it as it is."); // never throw away what was typed after Use
    } });
  };

  async function run() {
    if (btn.hidden || btn.disabled) return;
    const text = get().trim();
    if (!text) return say("Write a prompt first, then Improve prompt rewrites it.");
    const focusIn = card.contains(document.activeElement) || document.activeElement === btn;
    ctrl?.abort();
    const me = (ctrl = new AbortController());
    sent = text;
    const t0 = Date.now();
    draw({ state: "loading" }, focusIn);
    clearInterval(tick);
    tick = setInterval(() => { const s = card.querySelector(".enh-secs"); if (s) s.textContent = `${Math.round((Date.now() - t0) / 1000)} s`; }, 1000);
    let body;
    try {
      const res = await fetch("/api/prompts/enhance", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, prompt: text, ...(kind === "video" && { hint }) }), signal: me.signal });
      body = await res.json().catch(() => ({ detail: res.statusText }));
    } catch (e) {
      if (me.signal.aborted) return; // Stop, Keep mine or a new try
      body = { state: "error", detail: `The app's server did not answer (${e.message}). Your prompt is unchanged.` };
    }
    if (ctrl !== me) return;
    ctrl = null;
    clearInterval(tick);
    const again = card.contains(document.activeElement) || document.activeElement === btn || document.activeElement === document.body;
    // the card comes from `state`, never the status code; no state and no text (a bad request) is an error
    draw(body.state || typeof body.enhanced !== "string" ? { state: STATES[body.state] ? body.state : "error", detail: body.detail || "No answer.", wait: body.wait } : { state: "done", ...body }, again);
  }

  function draw(s, focusIn) {
    now = s;
    const address = setting("prompt_helper_url");
    const st = STATES[s.state];
    const act = {
      again: (primary) => button(primary ? "primary" : "quiet", "Try again", { icon: "reuse", onClick: () => run(), attrs: { "data-act": "again" } }),
      settings: (primary) => button(primary ? "primary" : "quiet", "Open Settings", { onClick: () => { close(false); openSettings("helper"); } }),
      keep: (primary) => button(primary ? "secondary" : "quiet", "Keep mine", { onClick: () => close() }),
    };
    let head, body, foot;
    // a chip changed with the card open asks again; Motion and Sound go back to "as written" on a second click
    const chipRows = () => kind === "video" && ["loading", "done"].includes(s.state) && h("div", { class: "enh-chips" }, CHIPS.map(([key, name, opts]) => {
      const row = h("div", { class: "enh-chip-row", role: "group", "aria-label": name }, h("span", { class: "enh-chip-label", "aria-hidden": "true" }, name),
        opts.map(([v, label]) => h("button", { type: "button", class: `chip sm${hint[key] === v ? " on" : ""}`, "aria-pressed": String(hint[key] === v), "data-chip": `${key}:${v}`,
          title: v == null ? "Leave it to your prompt" : hint[key] === v && key === "sound" ? "Click again to leave it to your prompt" : null,
          onclick: () => { hint[key] = hint[key] === v && key === "sound" ? null : v; chipFocus = `${key}:${v}`; run(); } }, label)));
      rovingFocus(row, "button");
      return row;
    }));
    if (s.state === "loading") {
      head = ["Improving…", null, [setting("prompt_helper_model"), h("span", { class: "enh-secs" }, "0 s")]];
      body = h("div", { class: "enh-body" }, h("p", { class: "enh-yours" }, `Yours: ${sent}`),
        h("div", { class: "enh-skel", "aria-hidden": "true" }, h("i"), h("i"), h("i"), h("i")));
      foot = [button("secondary", "Stop", { icon: "stop", title: "Stop asking the helper", onClick: () => close() }), h("span", { class: "enh-note" }, "Your text stays in the box while it works")];
    } else if (s.state === "done") {
      const words = s.enhanced.split(/\s+/).filter(Boolean).length;
      const kd = kind === "video" && keptDropped(sent, s.enhanced);
      // a dropped camera move picks its chip (only when Camera is still Auto), and says so in green
      const moved = kd && hint.camera == null ? kd.dropped.map((d) => [d, cameraChip(d)]).find(([, c]) => c) : null;
      if (moved) { hint.camera = moved[1]; kd.dropped = kd.dropped.filter((d) => d !== moved[0]); }
      const chipName = moved && CHIPS[0][2].find(([v]) => v === moved[1])[1];
      head = ["Improved prompt", !s.local && ["Remote", "warn"], [s.local && s.model, s.local ? "on this Mac" : hostOf(s.address), fmt.duration(s.ms / 1000)]];
      body = h("div", { class: "enh-body" },
        (s.warnings || []).map((w) => h("p", { class: "enh-warn" }, icon("alert"), h("span", {}, w))),
        h("div", { class: "enh-cols" },
          h("div", { class: "enh-col" }, h("div", { class: "enh-label" }, "Yours · unchanged"), h("p", {}, sent)),
          h("div", { class: "enh-col" }, h("div", { class: "enh-label" }, h("span", {}, `Improved for ${modelName(model()) || (kind === "video" ? "video" : "images")}`), h("span", {}, `${words} words`)),
            h("p", { class: "enh-text" }, diffWords(sent, s.enhanced).flatMap((r, i) => [i ? " " : "", r.added ? h("u", {}, r.text) : r.text])),
            kd && kd.kept.length + kd.dropped.length + (moved ? 1 : 0) > 0 && h("p", { class: "enh-kept" },
              kd.kept.length > 0 && h("span", { class: "ok" }, `✓ Kept from yours: ${kd.kept.join(", ")}`), kd.kept.length > 0 && (moved || kd.dropped.length > 0) && " · ",
              moved && h("span", { class: "ok" }, `${moved[0]} → ${chipName}`), moved && kd.dropped.length > 0 && " · ",
              kd.dropped.length > 0 && h("span", { class: "warn" }, `Dropped: ${kd.dropped.join(", ")}`)))));
      foot = [button("primary", "Use improved", { kbd: "⌘↩", onClick: use, attrs: { "data-act": "use" } }), act.keep(true),
        kind === "video" ? button("quiet", "Try again with these", { icon: "reuse", onClick: () => run(), attrs: { "data-act": "again" } }) : act.again(false),
        h("span", { class: "enh-note" }, "⌘↩ use · Esc keep mine")];
    } else {
      head = [typeof st.title === "function" ? st.title(s) : st.title, st.pill, [hostOf(address)]];
      body = h("div", { class: "enh-body" }, h("p", {}, s.detail),
        s.state === "no_model" && h("p", { class: "enh-note" }, `${brandName()} never loads or unloads models in the helper.`));
      foot = st.acts.map((a, i) => act[a](i === 0));
    }
    const [title, p, meta] = head;
    card.replaceChildren(
      h("header", { class: "enh-head" }, icon("sparkle"), h("h3", {}, title), p && pill(null, { label: p[0], tone: p[1] }),
        h("span", { class: "enh-meta", title: s.model ? `Model: ${s.model}` : null }, meta.filter(Boolean).flatMap((m, i) => [i ? " · " : "", m])),
        button("quiet", "", { icon: "close", compact: true, title: s.state === "loading" ? "Stop (esc)" : "Keep mine (esc)", onClick: () => close() })),
      body, chipRows() || "", h("footer", { class: "enh-foot" }, foot), said); // native replaceChildren prints false: only video has chip rows
    card.dataset.state = s.state;
    card.hidden = false;
    said.textContent = s.state === "loading" ? "" : title;
    const chip = chipFocus && card.querySelector(`[data-chip="${CSS.escape(chipFocus)}"]`);
    if (chip) { chip.closest(".enh-chip-row").querySelectorAll("button").forEach((b) => (b.tabIndex = b === chip ? 0 : -1)); chip.focus({ preventScroll: true }); } // the keyboard stays on the chip
    else if (focusIn) card.querySelector(".enh-foot .bt")?.focus({ preventScroll: true });
    // in the prompt column (1280, 1440) the column scrolls: show the card from its header, never scrolled to its foot (r4)
    const col = card.closest(".composer-body, .controls");
    if (col && s.state !== "loading") card.scrollIntoView({ block: card.offsetHeight > col.clientHeight ? "start" : "nearest" });
    if (s.state !== "loading") chipFocus = null;
  }

  // ⌘E asks (also from the prompt box); with the card open Esc keeps yours and ⌘↩ uses the helper's (before Generate's ⌘↩)
  const keys = (e) => {
    if (!btn.isConnected || document.querySelector(".lightbox, .menu, dialog[open], .extend-pop") || e.target.closest?.(".preset-menu")) return;
    if (e.metaKey && !e.shiftKey && !e.altKey && !e.ctrlKey && e.key.toLowerCase() === "e") {
      if (btn.hidden) return;
      e.preventDefault(); e.stopPropagation(); run();
    } else if (!card.hidden && e.key === "Escape") {
      e.preventDefault(); e.stopPropagation(); close();
    } else if (!card.hidden && now?.state === "done" && e.key === "Enter" && e.metaKey) {
      e.preventDefault(); e.stopPropagation(); use();
    }
  };
  document.addEventListener("keydown", keys, true);
  const unsub = subscribe((w) => w === "settings" && refresh());
  refresh();
  return { button: wrap, card, note, refresh, cleanup: () => { close(false); unsub(); clearTimeout(noteTimer); document.removeEventListener("keydown", keys, true); } };
}
