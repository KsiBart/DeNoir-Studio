// Image (R2 board I1): the composer with Generate pinned at the bottom and its why-line under it, Model / Shape / Images
// as segmented controls like Video's, and one "Start from a photo" well: Edit it (an instruction, the rest stays) or
// Redraw it (image to image, "How much changes"). Refine in Image lands in that well, visible.
import { api, jobsOf, state, subscribe, teamOf } from "../store.js";
import { chooseLine, dropZone, h, slider, toast } from "../ui.js";
import { button, icon, makeRow, missingModel, rovingFocus } from "../kit.js";
import { aspectOf, avatarPicker, fit, generate, plainPrompt, promptChips, recentPanel, restore, studio, teamNames, withPeople, withStyle } from "./studio.js";
import { enhancer } from "./enhance.js";

const SIZES = { "1:1": [1024, 1024], "4:3": [1184, 880], "3:4": [880, 1184], "16:9": [1360, 768], "9:16": [768, 1360], "2K": [2048, 2048] };

// Kept across tab switches so the prompt is never lost.
const form = { model: null, prompt: "", negative_prompt: "", ratio: "1:1", width: 1024, height: 1024, steps: 40, guidance: 1, seed: "", count: 1, image: null, aspect: null, strength: 0.6, edit_image: null, avatars: [], face_lock: true, vary_expression: true, vary_hair: false, style: "" };
// "Original": the start image's shape at the model's default ~1 MP, on Qwen-Image's grid (engines.GRID)
const PIXELS = 1024 * 1024, GRID = [16, 256, 2048];
const original = () => { form.ratio = "Original"; [form.width, form.height] = fit(form.aspect, PIXELS, GRID); };
const COUNTS = [1, 2, 3, 4, 8]; // images per run (8 at most, as before)
const MODEL_WORDS = { "qwen-image-2.1": ["Qwen-Image 2.1", "best"], "qwen-image-2.1-turbo": ["Turbo", "~4× faster"] }; // what the difference buys
let advanced = false; // the Advanced section stays open across rebuilds

// After a reuse: measure the start image, so Original can be offered for it.
const measure = (build) => {
  if (form.ratio !== "Original") form.aspect = null;
  const img = form.image;
  if (img && !form.aspect) aspectOf(img).then((a) => { if (form.image === img) { form.aspect = a; build(); } }, () => {});
};

// ---- how long a run takes: the last runs of this model on this Mac, per image, megapixel and step --------------------
// shortcut: linear in images × pixels × steps and counts the model load into the first runs; fit a curve if it is off
const FIRST_GUESS = { "qwen-image-2.1-turbo": 10 }; // seconds for one 1 MP image at the model's own steps, before any run (else 40)
const mp = (p) => ((p.width || 1024) * (p.height || 1024)) / 1048576;
const lowMemory = () => !!state.models.find((m) => m.id === form.model)?.low_memory; // docs/LOW_MEMORY.md
function estimate() {
  const low = lowMemory(); // low-memory runs are slower: only runs in the same mode count
  const runs = jobsOf("image").filter((j) => j.kind === "image" && j.model === form.model && j.state === "done" && j.started && j.finished && j.outputs.length && j.params.steps && !!j.params.low_memory === low).slice(0, 5);
  const size = form.edit_image ? 1 : mp(form), n = form.count || 1;
  if (runs.length) return n * size * form.steps * runs.reduce((s, j) => s + (j.finished - j.started) / (j.outputs.length * mp(j.params) * j.params.steps), 0) / runs.length;
  const steps = state.models.find((m) => m.id === form.model)?.defaults?.steps || 40;
  return n * size * (state.models.find((m) => m.id === form.model)?.estimate_s ?? FIRST_GUESS[form.model] ?? 40) * (form.steps / steps);
}
const about = (s) => (s < 60 ? `about ${Math.max(5, Math.round(s / 5) * 5)} s` : `about ${Math.round(s / 60)} min`);

// a segmented control (as on Video): one tab stop, arrows move, ↩ / Space pick
function seg(name, options, value, pick) {
  const g = h("div", { class: "seg vseg", role: "radiogroup", "aria-label": name }, options.map(([v, label, small, title]) =>
    h("button", { type: "button", role: "radio", "aria-checked": String(v === value), class: v === value ? "on" : "", title: title || null, "data-k": `${name}:${v}`, onclick: () => pick(v) },
      label, small && h("small", {}, small))));
  rovingFocus(g, "button");
  g.querySelectorAll("button").forEach((b) => (b.tabIndex = b.classList.contains("on") || (!g.querySelector(".on") && b === g.firstChild) ? 0 : -1));
  return g;
}
// a label and its control on one line; `stack`: the control on its own full-width line (Shape with Original: 7 options)
const row = (name, stack, control) => h("div", { class: `clip-row${stack ? " stack" : ""}` }, h("span", { class: "clip-label" }, name), control);

const installed = () => state.models.filter((m) => m.kind === "image" && m.status.state === "installed");

export function imageView() {
  const go = button("make", "Generate", { kbd: "⌘↩", cls: "go" }); // its label never changes (R2 Make button)
  const foot = makeRow(go);
  const why = foot.querySelector(".make-why");
  const body = h("div", { class: "composer-body" });
  const controls = h("div", { class: "controls pinned icomposer" }, body, h("div", { class: "composer-foot" }, foot));
  let missing = null; // the stage's missing-model card, kept so download progress and focus survive redraws
  const reuse = (job) => { if (job.kind !== "image" || job.params.extend) return; // a derived result leaves the prompt box alone (R4 #84)
    restore(form, { edit_image: null, style: "", ...job.params, prompt: plainPrompt(job.params), ...((job.params.extend || job.kind !== "image") && { image: null }), avatars: teamOf(job.params), model: job.model }, SIZES); measure(build); build(); }; // an extend's, upscale's or cut-out's input is not a photo to redraw
  const recent = recentPanel("image", form, SIZES, { reuse, rebuild: () => build(),
    settings: () => ({ width: form.width, height: form.height, count: form.count, steps: form.steps, guidance: form.guidance, style: form.style || null }) });
  const ready = () => installed().length > 0;
  const enh = enhancer("image", { get: () => form.prompt, model: () => form.model, hidden: () => !ready(),
    off: () => (form.edit_image ? "Works on new pictures, not edits" : ""), // shown with its reason, never gone without a word (R4 #81)
    set: (text) => { form.prompt = text; build(); controls.querySelector("textarea")?.focus(); } });

  // the line under Generate: what a click makes and about how long, its place in the queue, or why it is off
  const showFoot = () => {
    if (!ready()) { go.disabled = true; why.replaceChildren("Install an image model first · ", h("a", { href: "#models", class: "link-btn" }, "Open Models")); return; }
    if (go.hasAttribute("aria-busy")) return; // generate() gives it back
    const edit = !!form.edit_image, av = form.avatars?.length > 0;
    if (!form.prompt.trim() && !av) { go.disabled = true; why.textContent = edit ? "Say what to change in the photo" : "Write a prompt, or pick one under Try"; return; }
    go.disabled = false;
    const n = form.count || 1, ahead = [...state.jobs.values()].filter((j) => j.state === "running" || j.state === "queued").length;
    const shape = edit ? "the photo's shape" : form.ratio || `${form.width}×${form.height}`;
    why.replaceChildren(h("b", {}, `${n} ${n === 1 ? "image" : "images"}`), ` · ${shape} · `,
      ...(ahead ? [`joins the queue · ${ahead} ahead`] : [edit ? "" : `${form.width}×${form.height} · `, h("b", {}, about(estimate())), lowMemory() ? " on this Mac · low-memory mode" : " on this Mac"]));
  };
  go.addEventListener("make-ready", showFoot);

  // one photo: Edit it (params.edit_image) or Redraw it (params.image, image to image); with people it is the photo they go into
  const setPhoto = async (n) => {
    const redraw = !form.edit_image && !!form.image && !form.avatars?.length;
    if (!n) {
      Object.assign(form, { image: null, edit_image: null });
      if (form.ratio === "Original") { form.ratio = "1:1"; [form.width, form.height] = SIZES["1:1"]; }
      return build();
    }
    if (!redraw) { Object.assign(form, { edit_image: n, image: null }); return build(); }
    form.image = n;
    try { form.aspect = await aspectOf(n); original(); } catch { form.aspect = null; } // a new start image keeps its own shape (no squashing)
    if (form.image === n) build();
  };
  const setMode = async (mode) => {
    const n = form.edit_image || form.image;
    if (mode === "edit") { Object.assign(form, { edit_image: n, image: null }); if (form.ratio === "Original") { form.ratio = "1:1"; [form.width, form.height] = SIZES["1:1"]; } return build(); }
    Object.assign(form, { image: n, edit_image: null });
    try { form.aspect = await aspectOf(n); original(); } catch { form.aspect = null; }
    build();
  };
  const photoWell = (av) => {
    const name = form.edit_image || form.image, redraw = !form.edit_image && !!form.image;
    const zone = dropZone({ label: icon("plus"), value: name, onChange: setPhoto });
    zone.setAttribute("aria-label", name ? "Photo: click to replace" : "Photo: drop one or click to choose");
    zone.setAttribute("role", "button");
    zone.dataset.k = "photo";
    zone.onkeydown = (e) => { if ((e.key === "Enter" || e.key === " ") && e.target === zone) { e.preventDefault(); zone.click(); } };
    let side;
    if (!name) {
      const examples = h("div", { class: "start-examples" });
      if (!av) fetch("assets/samples/index.json").then((r) => (r.ok ? r.json() : [])).catch(() => []).then((list) =>
        examples.replaceChildren(...list.filter((x) => x.use.includes("start")).slice(0, 4).map((x) =>
          h("button", { type: "button", title: x.label, "aria-label": `Use the example ${x.label}`, onclick: async () => {
            try { setPhoto((await api.useSample(x.file)).name); } catch (e) { toast(e.message, true); }
          } }, h("img", { src: `assets/samples/${x.file}`, alt: "", loading: "lazy" })))));
      side = [chooseLine("Drop a photo", () => zone.click(), ([n]) => setPhoto(n)),
        h("small", {}, av ? `${teamNames(form.avatars)} go into it; the place and anyone in it stay` : "Edit it, or redraw it in your prompt's style"), examples];
    } else if (av) side = [h("small", {}, `Puts ${teamNames(form.avatars)} into this photo; the place and anyone in it stay.`)];
    else side = [seg("Photo", [["edit", "Edit it"], ["redraw", "Redraw it"]], redraw ? "redraw" : "edit", setMode),
      redraw ? slider("How much changes", form, "strength", { min: 0.1, max: 1, step: 0.05, fmt: (v) => `${Math.round(v * 100)}%` })
        : h("small", {}, "Say what to change; the person, pose and background stay.")];
    return h("div", { class: `start-slot photo-well${name ? " has" : ""}` }, zone, h("div", { class: "start-side" }, ...side));
  };

  const build = () => {
    const focusKey = controls.contains(document.activeElement) ? document.activeElement.dataset.k : null;
    const models = installed();
    if (!models.some((m) => m.id === form.model)) form.model = models[0]?.id ?? null;
    const m = state.models.find((x) => x.id === form.model);
    if (form.avatars?.length && form.image && !form.edit_image) Object.assign(form, { edit_image: form.image, image: null }); // people go into a photo; they are not redrawn
    // avatars: the prompt is the scene (or, with a photo, what to do in it); the people come from the avatars
    const av = form.avatars?.length ? teamNames(form.avatars) : "";
    const edit = !!form.edit_image; // with a photo to edit the prompt is an instruction and the job edits that photo
    const many = form.avatars?.length > 1;
    const prompt = h("textarea", { "data-k": "prompt", "aria-label": edit ? "What to change" : av ? "Scene" : "Prompt", placeholder: edit && av ? `Put ${av} into the photo: "${many ? "they sit on the bench, talking" : "sitting on the bench, reading"}"…`
      : edit ? "Say what to change, e.g. make it dusk…" : many ? `${av} play chess in a café, autumn light…` : av ? "On a beach at sunset, white linen shirt, waist-up…" : "A cinematic portrait of…" }, form.prompt);
    prompt.oninput = () => { form.prompt = prompt.value; showFoot(); enh.refresh(); };
    prompt.onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) go.click(); }; // a handler that returns false cancels the key
    const neg = h("input", { type: "text", placeholder: "Things to avoid (optional)", value: form.negative_prompt, "aria-label": "Things to avoid" });
    neg.oninput = () => (form.negative_prompt = neg.value);
    const seed = h("input", { type: "number", placeholder: "Random", value: form.seed, "aria-label": "Seed" });
    seed.oninput = () => (form.seed = seed.value);
    const shapes = [form.image && form.aspect && "Original", ...Object.keys(SIZES)].filter(Boolean);
    const counts = COUNTS.includes(form.count) ? COUNTS : [...COUNTS, form.count].sort((a, b) => a - b); // a reused 6 keeps its count
    const adv = h("details", { class: "adv", open: advanced },
      h("summary", { "data-k": "adv" }, h("span", {}, "Advanced"),
        h("small", {}, [`${form.steps} steps`, form.guidance > 1 && `guidance ${form.guidance}`, form.seed === "" ? "random seed" : `seed ${form.seed}`, form.negative_prompt && "avoids some things"].filter(Boolean).join(" · "))),
      h("div", { class: "advanced" },
        h("div", { class: "field" }, h("label", {}, "Things to avoid"), neg),
        slider("Steps", form, "steps", { min: 4, max: 80 }),
        slider("Guidance", form, "guidance", { min: 1, max: 8, step: 0.5, fmt: (v) => (v === 1 ? "off" : v) }),
        h("div", { class: "field" }, h("label", {}, "Seed"), seed)));
    adv.ontoggle = () => { advanced = adv.open; };
    adv.querySelector(".advanced").addEventListener("input", () => { adv.querySelector("summary small").textContent = [`${form.steps} steps`, form.guidance > 1 && `guidance ${form.guidance}`, form.seed === "" ? "random seed" : `seed ${form.seed}`, form.negative_prompt && "avoids some things"].filter(Boolean).join(" · "); showFoot(); });
    body.replaceChildren(...[
      h("header", {}, h("h1", {}, "Image"),
        h("p", { class: "sub" }, edit && av ? `Puts ${av} into your photo; the place and anyone in it stay.` : edit ? "Edits your photo: the person, pose and background stay as they are."
          : av ? `${av} in any scene: describe where, what they wear and do.` : m ? m.description : "Text to image")),
      models.length > 1 && h("div", { class: "field" }, h("label", {}, "Model"),
        seg("Model", models.map((x) => [x.id, ...(MODEL_WORDS[x.id] || [x.name])]), form.model, (id) => {
          const d = state.models.find((x) => x.id === id)?.defaults || {};
          Object.assign(form, { model: id }, d.steps && { steps: d.steps }, d.guidance && { guidance: d.guidance }); // the shape stays yours
          build();
        })),
      avatarPicker(form, build),
      h("div", { class: "field" }, h("div", { class: "label-row" }, h("label", {}, edit ? "What to change" : av ? "Scene" : "Prompt"), enh.button), withPeople(form, prompt),
        enh.note, enh.card, // the helper's card opens here, under the prompt it changes, never over the picture (R4 #31)
        !edit && promptChips("image", form, SIZES, build, { tries: !av })),
      h("div", { class: "field" }, h("label", {}, av ? "Into a photo" : "Start from a photo", !(form.edit_image || form.image) && h("span", { class: "opt" }, "optional")), photoWell(av)),
      h("div", { class: "field clip" },
        !edit && row("Shape", shapes.length > 6, seg("Shape", shapes.map((r) => [r, r, null, r === "Original" ? "The photo's own shape" : null]), form.ratio, (r) => {
          if (r === "Original") original(); else { form.ratio = r; [form.width, form.height] = SIZES[r]; }
          build();
        })),
        row("Images", false, seg("Images", counts.map((n) => [n, String(n)]), form.count, (n) => { form.count = n; build(); })),
        adv),
      recent,
    ].filter(Boolean));
    showFoot();
    enh.refresh();
    if (focusKey) controls.querySelector(`[data-k="${CSS.escape(focusKey)}"]`)?.focus();
  };
  go.onclick = () => {
    if (go.disabled) return;
    const { negative_prompt, width, height, steps, guidance, seed, count, strength, edit_image } = form;
    const style = !edit_image && form.style ? form.style : null; // an edit is an instruction: no style suffix
    const prompt = style ? withStyle(form.prompt, style) : form.prompt;
    const avatars = form.avatars?.length ? form.avatars : null;
    const image = edit_image || avatars ? null : form.image; // an edit starts from the photo alone
    const shape = image && form.ratio === "Original" ? "original" : null; // the server sizes it from the image
    generate("image", form, { prompt, style, negative_prompt, width, height, shape, steps, guidance, seed: seed === "" ? null : Number(seed), count, image, strength: image ? strength : null, edit_image, avatars, face_lock: avatars ? form.face_lock : null, ...(avatars?.length === 1 && { vary_expression: form.vary_expression !== false, vary_hair: !!form.vary_hair }) }, go);
  };
  build();
  // 1280×800: the one-line Try row shows only chips that fit whole before More… (no sliver, and no hidden chip in the Tab order)
  const short = matchMedia("(max-height: 860px)");
  const fitTry = () => {
    const row = body.querySelector(".chip-row:has(> .link-btn[aria-expanded=false])");
    if (!row) return;
    const chips = [...row.querySelectorAll(":scope > .chip")];
    chips.forEach((c) => (c.style.display = ""));
    if (!short.matches || !row.offsetWidth) return; // not on screen yet: the ResizeObserver comes back
    const end = row.getBoundingClientRect().right - row.querySelector(":scope > .link-btn").offsetWidth - 8;
    const cut = chips.findIndex((c) => c.getBoundingClientRect().right > end);
    if (cut >= 0) chips.slice(cut).forEach((c) => (c.style.display = "none"));
  };
  const watch = new MutationObserver(fitTry); // the chips arrive after build (api.prompts)
  watch.observe(body, { childList: true, subtree: true });
  const sized = new ResizeObserver(fitTry); // on screen, and a window resized across 860 px high
  sized.observe(body);
  // a model installed or removed here or in Models, avatars loaded after the screen opened; the queue moves the foot
  let had = installed().length;
  const off = subscribe((w) => {
    if (w === "models" && installed().length !== had) { had = installed().length; build(); }
    else if (w === "avatars") build();
    else if (w === "jobs" || w?.finished) showFoot();
  });
  const root = studio("image", controls, {
    onReuse: reuse,
    cleanup: () => { off(); watch.disconnect(); sized.disconnect(); recent.cleanup(); enh.cleanup(); },
    onInput: (p) => { // Refine in Image (the photo well in Redraw it) or Edit in Image (the result as the photo to edit)
      restore(form, { edit_image: null, avatars: [], ...p }, SIZES); measure(build); build();
      if (p.edit_image) setTimeout(() => controls.querySelector("textarea")?.focus()); // once on screen: type what to change
    },
    look: {
      empty: () => { // no image model: the stage says so instead of "press Generate"
        if (ready()) return null;
        const mdl = state.models.find((x) => x.id === "qwen-image-2.1") || state.models.find((x) => x.kind === "image");
        return mdl && (missing ??= h("div", { class: "vmissing" }, missingModel({ screen: "Image", model: mdl, text: "It runs on this Mac. Install it once, then make pictures offline." })));
      },
    },
  });
  return root;
}

// Avatars → "Use in Image": a new picture of that person
export function useAvatarInImage(id) {
  Object.assign(form, { avatars: [id], edit_image: null, image: null, prompt: "" });
  if (form.ratio === "Original") { form.ratio = "3:4"; [form.width, form.height] = SIZES["3:4"]; }
  location.hash = "image";
}
