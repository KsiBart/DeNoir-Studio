// Settings screen. Each control saves on change; folder and port changes ask for a restart.

import { api, brandName, state, subscribe } from "../store.js";
import { h, toast } from "../ui.js";
import { button, fmt, pill, savedTick } from "../kit.js";

const LABELS = {
  bf16: "Full", 8: "8-bit", 4: "4-bit", coreml: "Neural Engine", cpu: "CPU", auto: "Auto", on: "On", off: "Off",
  system: "System", dark: "Dark", light: "Light",
  image: "Image", video: "Video", faceswap: "Face Swap", gallery: "Gallery", monitor: "Monitor",
  hyperswap_1a_256: "HyperSwap 1a · 256 px", hyperswap_1b_256: "HyperSwap 1b · 256 px", hyperswap_1c_256: "HyperSwap 1c · 256 px",
  inswapper_128: "inswapper · 128 px", inswapper_128_fp16: "inswapper · 128 px, half precision",
  simswap_unofficial_512: "SimSwap · 512 px", simswap_256: "SimSwap · 256 px", ghost_3_256: "Ghost 3 · 256 px",
  uniface_256: "UniFace · 256 px", blendswap_256: "BlendSwap · 256 px",
};
const label = (v) => LABELS[v] ?? String(v).replaceAll("_", " ");

// A change that worked shows "✓ Saved" on its row (rule R2 "Feedback"); errors still toast and put the control back.
let saved = null; // {key, until}: the tick survives the re-renders that follow a save
const tickSaved = (quiet) => {
  if (!saved || Date.now() > saved.until) return;
  const at = document.activeElement?.closest?.(".settings-body .set-row") && document.activeElement; // a control saving another key (Auto port)
  const el = document.querySelector(`.settings-body [data-fk="${saved.key}"]`) || at;
  // beside the control, first in its column (where the eye already is): savedTick reuses the slot it finds there
  const ctl = el?.closest(".ctl");
  if (ctl && !ctl.querySelector(":scope > .saved-tick")) ctl.prepend(h("span", { class: "saved-tick", role: "status", "aria-live": "polite" }, quiet ? "✓ Saved" : ""));
  savedTick(ctl || el?.closest(".set-row")?.querySelector(".name") || el, { quiet, ms: saved.until - Date.now() });
};
async function save(values) {
  try {
    saved = { key: Object.keys(values)[0], until: Date.now() + 2000 };
    await api.saveSettings(values);
    tickSaved(false);
  } catch (e) {
    saved = null;
    toast(e.message, true);
    await api.settings(); // put the controls back to the stored value
  }
}

// One list per topic (as in macOS System Settings): an optional heading, then rows with the text left and the
// controls in one 290 px column next to it. Controls carry data-fk so focus comes back to them after a re-render.
const group = (title, ...rows) => [title && h("h3", { class: "set-gh" }, title), h("div", { class: "set-group" }, rows)];
const row = (name, hint, ...ctl) =>
  h("div", { class: "set-row" }, h("div", {}, h("div", { class: "name" }, name), hint && h("div", { class: "hint" }, hint)), h("div", { class: "ctl" }, ctl));
const fullRow = (...children) => h("div", { class: "set-row full set-sub" }, children);

// Keys that follow this Mac unless the user changed them: a quiet "Auto" tag, or "Custom" with a full-size way back
const autoKeys = () => [...Object.keys(state.settings.tier.recommended), "parallel_jobs", "low_memory"]; // low_memory: "auto" unless set (R4 #42)
const custom = (key) => state.settings.overridden.includes(key);
const autoTag = (key) => custom(key) ? h("span", { class: "set-tag custom" }, "Custom") : h("span", { class: "set-tag", title: "Picked for this Mac" }, "Auto");
const resetLink = (key) => custom(key) && h("button", { class: "set-link", "data-fk": `reset-${key}`, onclick: () => save({ [key]: null }) }, "Reset to Auto");
const tuned = (name, hint, key, ctl) => row(h("span", {}, name, " ", autoTag(key)), hint, resetLink(key), ctl);

function toggle(key, name) {
  const input = h("input", { type: "checkbox", role: "switch", checked: state.settings.values[key], "aria-label": name, "data-fk": key });
  input.onchange = () => save({ [key]: input.checked });
  return h("label", { class: "switch" }, input, h("i"));
}

// A radio group: one tab stop, arrows pick the next value (as macOS segmented controls do)
function segmented(key, name, values = state.settings.choices[key], { disabled = () => false, title = () => null, text = label } = {}) {
  const cur = state.settings.values[key];
  const pick = (v) => v !== state.settings.values[key] && save({ [key]: v });
  const btns = values.map((v) => h("button", {
    type: "button", role: "radio", class: cur === v ? "on" : "", "aria-checked": String(cur === v), tabindex: cur === v ? 0 : -1,
    disabled: disabled(v), title: title(v), "data-fk": cur === v ? key : null, onclick: () => pick(v) }, text(v)));
  const seg = h("div", { class: "seg", role: "radiogroup", "aria-label": name }, btns);
  seg.onkeydown = (e) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const ok = values.filter((v) => !disabled(v));
    pick(ok[(ok.indexOf(cur) + step + ok.length) % ok.length]);
  };
  const off = values.filter((v) => disabled(v) && title(v)); // disabled choices say why in words, not only on hover (rule R2)
  return off.length ? h("div", { class: "seg-wrap" }, seg, h("small", { class: "ctl-why" }, `${off.map(text).join(", ")}: ${title(off[0])}`)) : seg;
}

function select(key, name) {
  const el = h("select", { "aria-label": name, "data-fk": key }, state.settings.choices[key].map((v) =>
    h("option", { value: v, selected: state.settings.values[key] === v }, label(v))));
  el.onchange = () => save({ [key]: el.value });
  return el;
}

// Restart-only settings: a notice under the row that needs it, not a hint nobody reads
const restartNow = () => api.restart().then(() => setTimeout(() => location.reload(), 2500)).catch((e) => toast(e.message, true));
const pending = (...keys) => keys.some((k) => state.settings.restart_pending?.includes(k));
const restartNotice = (text) => h("div", { class: "banner" }, h("span", {}, text), button("secondary", "Restart now", { onClick: restartNow, attrs: { "data-fk": "restart" } }));

// Disk sizes as Models and Monitor show them (decimal, as Finder): "812 GB", "2.4 GB", "1.6 TB"
const size = (bytes) => fmt.bytes(bytes);
const ICON_FOLDER = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>';
const ICON_DRIVE = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="7" width="18" height="10" rx="2"/><path d="M7 12h.01"/></svg>';
let storageInfo = null; // GET /api/storage, fetched when Settings opens and after a folder changes

// A folder as Finder shows it: the drive, the folders on it, then what it holds and the space left on that drive
function folder(key, title, hint, what) {
  const s = state.settings, f = storageInfo?.[what === "models" ? "models" : "data"];
  const isCustom = !!s.values[key];
  const where = h("div", { class: "set-path", title: f?.path ?? s.paths[what] });
  if (f) {
    const mid = f.folders.slice(0, -1);
    where.append(h("span", { class: `set-path-ic${f.external ? " ext" : ""}`, html: f.external ? ICON_DRIVE : ICON_FOLDER }),
      h("span", { class: "set-path-drive" }, f.drive), h("span", { class: "set-path-mid" }, ["", ...mid].join(" › ") + " ›"),
      h("span", { class: "set-path-end" }, f.folders.at(-1) ?? ""));
  } else where.append(h("span", { class: "set-path-mid" }, s.paths[what]));
  // No folder dialog outside the app window: type the path instead
  const typePath = () => {
    const shown = [...where.childNodes]; // put back when the path is left as it was
    const input = h("input", { type: "text", value: s.values[key] || f?.path || "", "aria-label": `${title} path`, spellcheck: false });
    input.onkeydown = (e) => { if (e.key === "Enter") input.blur(); if (e.key === "Escape") { input.value = s.values[key] || f?.path || ""; input.blur(); document.querySelector(`[data-fk="change-${key}"]`)?.focus(); } };
    input.onblur = () => { const v = input.value.trim(); if (v && v !== (s.values[key] || f?.path)) save({ [key]: v }); else where.replaceChildren(...shown); };
    where.replaceChildren(input);
    input.focus();
    input.select();
  };
  const change = async () => {
    if (!s.can_pick_folder) return typePath();
    const path = await api.pickFolder().catch((e) => toast(e.message, true));
    if (path) save({ [key]: path });
  };
  const used = what === "models" ? state.models.filter((m) => m.status?.state === "installed").reduce((n, m) => n + m.size_gb * 1e9, 0) : f?.used;
  const tone = what === "models" ? "var(--accent)" : "var(--accent-2)";
  return h("div", { class: "set-row full" },
    h("div", { class: "set-folder-head" },
      h("div", {}, h("div", { class: "name" }, title, " ", isCustom ? h("span", { class: "set-tag custom" }, "Custom") : h("span", { class: "set-tag" }, "Default")),
        h("div", { class: "hint" }, hint)),
      h("div", { class: "ctl" },
        isCustom && h("button", { class: "set-link", "data-fk": `default-${key}`, onclick: () => save({ [key]: null }) }, "Use default"),
        button("secondary", "Change…", { onClick: change, attrs: { "data-fk": `change-${key}` } }),
        button("secondary", "Show in Finder", { onClick: () => api.open(what), attrs: { "data-fk": `show-${key}` } }))),
    where,
    // the bar's legend, colour by colour (R4 #90): "147 GB models · 606 GB other · 242 GB free"
    f && h("div", { class: "set-usage" },
      h("span", { class: "set-legend" },
        used != null && [h("i", { style: `background:${tone}` }), h("b", {}, size(used)), ` ${what === "models" ? "models" : "results"}`],
        h("i", { class: "other" }), `${size(Math.max(0, f.total - f.free - (used || 0)))} other`,
        h("i", { class: "free" }), `${size(f.free)} free`),
      h("span", {}, `of ${size(f.total)} on ${f.drive}`)),
    f && h("div", { class: "set-bar", role: "img", "aria-label": `${size(f.total - f.free)} of ${size(f.total)} used on ${f.drive}` },
      h("i", { style: `width:${Math.min(100, (used || 0) / f.total * 100)}%;background:${tone}` }),
      h("i", { class: "other", style: `width:${Math.max(0, (f.total - f.free - (used || 0)) / f.total * 100)}%` })),
    pending(key) && restartNotice("Takes effect after a restart. Files already in the old folder stay there; move them in Finder to keep them together."));
}

function storageBody() {
  const s = state.settings;
  const missing = ["models", "data"].map((k) => [k, storageInfo?.[k]?.missing]).filter(([, d]) => d);
  return [
    s.paths.warning && !missing.length && h("div", { class: "banner" }, s.paths.warning),
    h("div", { class: "set-group" },
      folder("models_dir", "Models folder", "Model weights and engines. Tens to hundreds of GB, so use a fast drive.", "models"),
      folder("data_dir", "Data folder", "Your outputs, uploads, history and logs.", "data")),
    ...(missing.length ? group("If a drive is missing", missing.map(([k, drive]) =>
      row(h("span", { class: "set-err" }, `${drive} is not connected`),
        k === "models" ? "Models load from the default folder until you connect it again." : "Results save to the default folder until you connect it again.",
        button("secondary", "Use default", { onClick: () => save({ [`${k}_dir`]: null }), attrs: { "data-fk": `missing-${k}` } })))) : []),
  ];
}

// Hugging Face: say whether you are signed in first; the token field only when you are not
let hfUser; // undefined while checking, null when signed out
function hfGroup(rerender) {
  if (hfUser === undefined) return group("Hugging Face", row("Account", "Checking…"));
  if (hfUser) return group("Hugging Face", row(`Signed in as ${hfUser}`, "Gated models such as LTX-2.5 download with this account.",
    button("secondary", "Sign out", { attrs: { "data-fk": "hf-out" }, onClick: async () => {
      try { hfUser = (await api.hfLogout()).user; rerender(); } catch (e) { toast(e.message, true); }
    } })));
  const token = h("input", { type: "password", class: "set-field", placeholder: "hf_…", autocomplete: "off", "aria-label": "Hugging Face read token", "data-fk": "hf-token" });
  const signIn = async () => {
    try { hfUser = (await api.hfLogin(token.value)).user; toast("Signed in to Hugging Face"); rerender(); }
    catch (e) { toast(e.message, true); }
  };
  token.onkeydown = (e) => e.key === "Enter" && signIn();
  return group("Hugging Face",
    row("Not signed in", "Needed only for gated models such as LTX-2.5. Paste a read token.", token, button("secondary", "Sign in", { onClick: signIn, attrs: { "data-fk": "hf-in" } })),
    fullRow(h("a", { class: "set-link", href: "https://huggingface.co/settings/tokens", target: "_blank", rel: "noopener" }, "Get a read token on huggingface.co ↗")));
}

const copy = (text, what) => navigator.clipboard.writeText(text).then(() => toast(`${what} copied`), () => toast(`Could not copy the ${what.toLowerCase()}`, true));

// Off by default: the server then answers this Mac only. On, the iPhone app (and anything on the Wi-Fi) can generate,
// watch and manage results, never change settings; with an access key set, only devices that know it.
// Sharing is the master switch: the connection rows show only while it is on.
function networkBody(rerender) {
  const s = state.settings, v = s.values, net = s.network || {};
  const sharing = group(null,
    row("Share with iPhone on this Wi-Fi", "The iPhone app can generate, watch and manage results. Settings can only be changed on this Mac.",
      toggle("share_on_network", "Share with iPhone on this Wi-Fi")),
    pending("share_on_network") && fullRow(restartNotice(v.share_on_network ? "Sharing starts after a restart." : "Sharing stops after a restart.")));
  if (!v.share_on_network) return [...sharing, ...hfGroup(rerender)];

  // The key is masked; focus shows it for editing (empty = no key)
  const mask = (k) => (k ? `•••• •••• ${k.slice(-4)}` : "");
  const key = h("input", { type: "text", class: "set-field set-key", value: mask(v.access_key), placeholder: "No key", spellcheck: false, autocomplete: "off",
    "aria-label": "Access key", "data-fk": "access_key" });
  key.onfocus = () => { key.value = v.access_key; key.select(); };
  key.onblur = () => { const k = key.value.trim(); if (k !== v.access_key) save({ access_key: k }); else key.value = mask(k); };
  key.onkeydown = (e) => { if (e.key === "Enter") key.blur(); if (e.key === "Escape") { key.value = v.access_key; key.blur(); } };
  const newKey = () => {
    const bytes = crypto.getRandomValues(new Uint8Array(18));
    save({ access_key: btoa(String.fromCharCode(...bytes)).replace(/[+/=]/g, "") });
  };

  const auto = v.port === 0;
  const port = h("input", { type: "number", class: "set-field set-port", min: 1024, max: 65535, value: v.port || net.port || "", disabled: auto, "aria-label": "Port", "data-fk": "port" });
  port.onchange = () => save({ port: Number(port.value) });
  const autoBox = h("input", { type: "checkbox", checked: auto, "data-fk": "port-auto" });
  autoBox.onchange = () => save({ port: autoBox.checked ? 0 : net.port || 7860 });
  const address = net.sharing && net.url && net.url.replace(/^https?:\/\//, "");

  return [...sharing,
    ...group("Connection",
      address && row("Address", "The iPhone app finds this Mac by itself; type this only if it does not.",
        h("code", { class: "set-code" }, address), button("secondary", "Copy", { icon: "copy", onClick: () => copy(address, "Address"), attrs: { "data-fk": "copy-address" } })),
      row("Access key", v.access_key ? "Other devices must enter it once. This Mac never needs it." : "Optional. Without a key, anything on this Wi-Fi can connect.",
        key, v.access_key && button("secondary", "Copy", { onClick: () => copy(v.access_key, "Access key"), attrs: { "data-fk": "copy-key" } }),
        button("secondary", "New key", { onClick: newKey, attrs: { "data-fk": "new-key" } })),
      row("Port", "Automatic picks a free port, so two copies of the app never clash.",
        h("label", { class: "set-check" }, autoBox, "Automatic"), port),
      pending("port") && fullRow(restartNotice("The new port applies after a restart."))),
    ...hfGroup(rerender)];
}

// Prompt helper (prompt_helper.py, board "Proposed v2 · Prompt helper"): off by default; an OpenAI-style server's address,
// Test connection (GET /api/prompts/helper: models loaded, no model loaded, or nothing answers), the model, the wait,
// and memory, which matters only for a helper on this Mac.
let helper = null, testing = false, tested = null; // the last test's answer; a test in flight; {text, ok, until}: its result, shown 5 s (R4 #43)
const hostOf = (url) => { try { return new URL(url).hostname; } catch { return ""; } };
const TESTED = { ok: ["Connected", "ok"], no_model: ["No model loaded", "warn"], unreachable: ["Unreachable", "err"], timeout: ["Timed out", "err"], error: ["Error", "err"] };
async function testHelper(rerender) {
  testing = true;
  rerender();
  const t0 = performance.now();
  try { helper = await api.promptHelper(); } catch (e) { helper = { state: "error", message: e.message, models: [] }; }
  testing = false;
  const ok = helper.state === "ok";
  tested = { ok, text: ok ? `✓ Answered in ${performance.now() - t0 < 100 ? "<0.1" : ((performance.now() - t0) / 1000).toFixed(1)} s` : `✗ ${TESTED[helper.state]?.[0] || "Error"}`, until: Date.now() + 5000 };
  setTimeout(() => { if (tested && Date.now() >= tested.until) { tested = null; rerender(); } }, 5100);
  rerender();
}

function helperBody(rerender) {
  const v = state.settings.values, host = hostOf(v.prompt_helper_url), local = state.settings.helper_local; // prompt_helper.is_local: this Mac's LAN address too
  const address = h("input", { type: "text", class: "set-field set-url", value: v.prompt_helper_url, spellcheck: false, autocomplete: "off",
    "aria-label": "Prompt helper address", "data-fk": "prompt_helper_url" });
  const saveAddress = async () => {
    const a = address.value.trim();
    if (a === v.prompt_helper_url) return;
    await save({ prompt_helper_url: a });
    if (state.settings.values.prompt_helper_url === a.replace(/\/+$/, "")) testHelper(rerender); // a new address: test it
  };
  address.onkeydown = (e) => { if (e.key === "Enter") address.blur(); if (e.key === "Escape") { address.value = v.prompt_helper_url; address.blur(); } };
  address.onblur = saveAddress;
  const [word, tone] = testing ? ["Testing…", "run"] : TESTED[helper?.state] || [];
  const models = helper?.models || [];
  const pick = h("select", { "aria-label": "Prompt helper model", "data-fk": "prompt_helper_model", disabled: !models.length && !v.prompt_helper_model },
    !models.length && !v.prompt_helper_model ? h("option", { value: "" }, "No models loaded")
      : [h("option", { value: "", selected: !v.prompt_helper_model }, models[0] ? `First loaded (${models[0]})` : "First loaded"),
        ...[...new Set([...models, v.prompt_helper_model].filter(Boolean))].map((m) => h("option", { value: m, selected: m === v.prompt_helper_model },
          models.includes(m) ? m : `${m} (not loaded)`))]);
  pick.onchange = () => save({ prompt_helper_model: pick.value });
  // memory: the server's check (prompt_helper.LOW_MEMORY after memory.RESERVE), from the live Monitor numbers
  const sys = state.system, GB = 2 ** 30;
  const free = sys ? sys.ram_total - sys.ram_used : null;
  const enough = free != null && free - Math.max(16 * GB, sys.ram_total * 0.1) >= 32 * GB;
  return [
    ...group(null, row("Improve prompts", `Adds an Improve prompt button by the prompt on Image and Video.${v.prompt_helper ? "" : " Off until you turn it on."}`, toggle("prompt_helper", "Improve prompts"))),
    ...group("Server",
      row("Address", "Any OpenAI-style server, such as Strata. 127.0.0.1 means this Mac.", address),
      !local && host && fullRow(h("div", { class: "banner set-remote", role: "note" }, h("span", {}, h("b", {}, "Remote address. "),
        `Prompts you improve will be sent to ${host}, another computer. Nothing else leaves this Mac. Use 127.0.0.1 to keep everything here.`))),
      row("Connection", testing ? "Asking the helper…" : helper?.message || "Not tested yet.",
        word && pill(null, { label: word, tone }),
        tested && Date.now() < tested.until && h("span", { class: `set-tested${tested.ok ? "" : " err"}`, role: "status", "aria-live": "polite" }, tested.text),
        button("secondary", "Test connection", { disabled: testing, onClick: () => testHelper(rerender), attrs: { "data-fk": "helper-test" } })),
      row("Model", "The models the server has loaded right now.", pick),
      row("Wait for an answer", "Large models think longer.",
        segmented("prompt_helper_timeout", "Wait for an answer", [30, 60, 120], { text: (s) => (s < 120 ? `${s} s` : `${s / 60} min`) }))),
    ...group("Memory", local
      ? row(free == null ? "Memory" : `${Math.round(free / GB)} GB free of ${Math.round(sys.ram_total / GB)} GB`,
        "A helper on this Mac shares memory with the image and video models. Improve prompt warns when less than 32 GB is free; it never loads or closes the helper's model.",
        free != null && pill(null, { label: enough ? "Enough" : "Low", tone: enough ? "ok" : "warn" }))
      : row("Not checked", `A remote helper uses the memory of ${host || "its own computer"}, not this Mac's.`)),
  ];
}

// Release notes as a short list: their bullet lines (markdown), at most five
const noteLines = (notes) => notes.split("\n").map((l) => l.trim()).filter((l) => /^[-*•] /.test(l)).map((l) => l.slice(2).replace(/\*\*|`/g, "")).slice(0, 5);

// One "About" section: the version and its update, the automatic checks, and help (logs, settings file, source)
function aboutBody() {
  const a = state.updates?.app, name = brandName();
  const logo = h("img", { class: "set-logo", src: "brand/logo-small.svg", alt: "" });
  let top;
  if (a?.updating) top = [row(h("span", { class: "set-big" }, "Updating…"), `Downloading the new version and its packages. ${name} restarts when done.`)];
  else if (a?.available) {
    const go = button("primary", "Update and Restart", { disabled: !!a.blocked, attrs: { "data-fk": "update" }, onClick: async () => {
      go.disabled = true; go.lastChild.textContent = "Updating…";
      try {
        await api.applyUpdate();
        toast("Updated. Restarting…");
        setTimeout(() => location.reload(), 6000);
      } catch (err) { toast(err.message, true); go.disabled = false; go.lastChild.textContent = "Update and Restart"; }
    } });
    const lines = noteLines(a.latest.notes || "");
    top = [row(h("span", { class: "set-big" }, `${name} ${a.latest.version} is available`),
      a.blocked || `You have ${a.current}. The update downloads from GitHub, then the app restarts. Your queue is kept.`, go),
    fullRow(h("div", { class: "set-notes" }, h("b", {}, "What's new"),
      lines.length ? h("ul", {}, lines.map((l) => h("li", {}, l))) : null,
      a.latest.url && h("a", { class: "set-link", href: a.latest.url, target: "_blank", rel: "noopener" }, "Full release notes ↗")))];
  } else top = [row(h("span", { class: "set-big" }, `${name} ${a?.current ?? ""}`), a?.error ? `${a.error.replace(/ \(\w+\)$/, "")}, so updates could not be checked. Try Check for updates when you are online.` : "Up to date.")];
  top[0].classList.add("set-hero");
  top[0].prepend(logo);

  // a button with the same name as on Models, not a link that reads as the switch's label
  const check = button("secondary", "Check for updates", { attrs: { "data-fk": "check-now" }, onClick: async (e) => {
    const b = e.currentTarget, label = b.lastChild;
    b.disabled = true; label.textContent = "Checking…";
    // a success re-renders the page; a failure puts the button back
    await api.checkUpdates().catch((err) => { toast(err.message, true); b.disabled = false; label.textContent = "Check for updates"; b.focus(); });
  } });
  return [
    h("div", { class: "set-group" }, top),
    ...group("Automatic checks",
      row("App updates", `On launch and every 6 hours. Nothing downloads until you choose Update.${a?.checked ? ` Last checked: ${fmt.date(a.checked)}.` : ""}`,
        check, toggle("check_updates", "Check for app updates")),
      row("Model news", "New weights for your models and new releases from their publishers, twice a day.", toggle("check_model_updates", "Check for model news"))),
    ...group("Help",
      row("Logs", "Runs, jobs and errors from the last 14 days. No prompts or pictures; nothing is sent anywhere.",
        button("secondary", "Show in Finder", { onClick: () => api.open("logs"), attrs: { "data-fk": "show-logs" } })),
      row("Settings file", "settings.json, kept on this Mac's internal disk.",
        button("secondary", "Show in Finder", { onClick: () => api.open("settings"), attrs: { "data-fk": "show-settings" } })),
      row("Source code", "Report a bug or read the code.",
        h("a", { class: "bt bt-secondary", href: `https://github.com/${state.brand.repo}`, target: "_blank", rel: "noopener" }, "GitHub ↗"))),
  ];
}

const SECTIONS = [
  ["storage", "Storage", () => "Where models and your results live."],
  ["performance", "Performance", (s) => `${s.tier.chip} · ${s.tier.ram_gb} GB unified memory. Settings marked Auto are picked for this Mac.`],
  ["network", "Network", () => `Use ${brandName()} from your iPhone on the same Wi-Fi.`],
  ["helper", "Prompt helper", () => "A language model rewrites your prompt for a cleaner picture or clip. You always see both versions."],
  ["appearance", "Appearance", () => "How the app looks and where it opens."],
  ["about", "About", () => "Version, updates and help."],
];
let section = "storage"; // the section shown, kept while the app runs
// Low-memory mode (docs/LOW_MEMORY.md): what it does, and which installed models use it on this Mac right now
function lowMemoryHint() {
  const using = state.models.filter((m) => m.low_memory && m.status.state === "installed").map((m) => m.name);
  return "Reads big models from the drive while they run, so they fit a Mac with little memory. Slower. Auto: only for models this Mac can't hold." +
    (using.length ? ` In use now: ${using.join(", ")}.` : "");
}
// Opens Settings at one section ("helper" from the Improve prompt card's Open Settings)
export const openSettings = (id) => { section = id; location.hash = "settings"; };
let whyOpen = false; // "Why up to 3 on this Mac" stays open across re-renders
const SEARCH_ICON = '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5"/></svg>';

// Each section's rows (the same controls as before, grouped by the index on the left)
function sectionBody(id, rerender) {
  const s = state.settings;
  const p = s.paths;
  switch (id) {
    case "storage": return storageBody();
    case "performance": {
      const e = s.parallel;
      const differs = autoKeys().filter(custom).length;
      return [
        differs > 0 && h("div", { class: "banner" }, h("span", {}, `${differs} setting${differs > 1 ? "s differ" : " differs"} from what is picked for this Mac.`),
          button("secondary", "Use recommended", { attrs: { "data-fk": "use-recommended" }, onClick: () => save(Object.fromEntries(autoKeys().map((k) => [k, null]))) })),
        ...group("Memory",
          tuned("Keep models loaded", "The next job starts instantly. Off frees memory when you switch between image, video and face swap.", "keep_models_loaded", toggle("keep_models_loaded", "Keep models loaded")),
          tuned("Image model precision", "Full is best quality; 8-bit and 4-bit use less memory.", "image_precision", segmented("image_precision", "Image model precision")),
          tuned("Video memory saver", "Moves idle parts of the video model off the GPU. Slower, needs far less memory.", "video_cpu_offload", toggle("video_cpu_offload", "Video memory saver")),
          tuned("Low-memory mode", lowMemoryHint(), "low_memory", segmented("low_memory", "Low-memory mode"))),
        ...group("Jobs",
          tuned("Jobs at once", h("span", {}, "1 runs jobs one after another. 2 or 3 let image, video and face swap overlap; each runs slower.",
            h("details", { class: "set-why", open: whyOpen, ontoggle: (ev) => (whyOpen = ev.target.open) }, h("summary", {}, e.max > 1 ? `Why up to ${e.max} on this Mac` : "Why only 1 on this Mac"),
              h("span", {}, `${e.usable_gb} GB of memory is free for jobs after macOS's share. At its peak video uses about ${e.peaks_gb.video} GB, ` +
                `image ${e.peaks_gb.image} GB and face swap ${e.peaks_gb["face swap"]} GB; two of the same kind never run together. ${e.cpu_cores} CPU cores.`))),
          "parallel_jobs", segmented("parallel_jobs", "Jobs at once", [1, 2, 3], { disabled: (n) => n > e.max, title: (n) => n > e.max ? "More than this Mac's memory holds" : null, text: String }))),
        ...group("Face swap",
          row("Runs on", "Neural Engine is about 3× faster. With “Sharpen face detail” on, the CPU is used instead.", segmented("face_swap_execution", "Face swap runs on")),
          row("Model", "HyperSwap looks most natural; inswapper is the classic. Downloads on first use.", select("face_swap_model", "Face swap model"))),
      ];
    }
    case "network": return networkBody(rerender);
    case "helper": return helperBody(rerender);
    case "appearance": return group(null,
      row("Theme", "Dark, light, or follow macOS.", segmented("theme", "Theme")),
      row("Open on", "The screen the app shows when it starts.", select("start_view", "Open on")),
      row("Example prompts", "Your own entries for the Examples menu on Image and Video, listed before the built-in ones.",
        button("secondary", "Show in Finder", { onClick: () => api.open("prompts") })));
    case "about": return aboutBody();
  }
}

export function settingsView() {
  const search = h("input", { type: "search", placeholder: "Search settings", "aria-label": "Search settings" });
  const none = h("p", { class: "sr-only", role: "status" }); // the match count, said once to screen readers
  const links = new Map(SECTIONS.map(([id, label]) => [id, h("button", { class: "settings-link", onclick: () => { clearSearch(); show(id); } }, label)]));
  const body = h("div", { class: "settings-body" });
  const index = h("nav", { class: "settings-index", "aria-label": "Settings sections" },
    h("h1", {}, "Settings"),
    h("label", { class: "search" }, h("span", { html: SEARCH_ICON }), search), none,
    [...links.values()]);
  const root = h("div", { class: "settings-layout" }, index, body);
  const rTitle = h("h2"), rSub = h("p", { class: "sub" });
  const results = h("div", { class: "settings-results", hidden: true }, rTitle, rSub);
  const panes = new Map();
  const render = () => {
    const s = state.settings;
    panes.clear();
    for (const [id, label, sub] of SECTIONS)
      panes.set(id, h("section", { class: "settings-pane", "aria-label": label, hidden: id !== section },
        h("h2", {}, label), h("p", { class: "sub" }, sub(s)),
        h("div", { class: "s-head" }, h("span", {}, label), h("button", { class: "set-link", onclick: () => { clearSearch(); show(id); } }, "Open section ›")),
        sectionBody(id, rerender)));
    body.replaceChildren(results, ...panes.values());
    badges();
    applySearch();
  };
  const show = (id) => {
    section = id;
    panes.forEach((el, k) => (el.hidden = k !== id));
    links.forEach((a, k) => { a.classList.toggle("on", k === id); a.toggleAttribute("aria-current", k === id); });
    body.scrollTop = 0;
    if (id === "helper" && !helper && !testing && state.settings.values.prompt_helper) testHelper(rerender); // tested when first shown while on: it asks the helper server
  };
  const badges = () => {
    const n = state.updates?.app?.available ? 1 : 0;
    const a = links.get("about");
    a.replaceChildren("About", n ? h("span", { class: "tag new" }, `${n} new`) : "");
  };
  // Search filters, it does not jump (board S3): every matching row in one list, grouped by section with the word marked;
  // the index counts the hits per section. A section's own name matches all its rows. Esc or a section clears it.
  const mark = (el, q) => {
    const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), found = [];
    while (walk.nextNode()) if (walk.currentNode.nodeValue.toLowerCase().includes(q)) found.push(walk.currentNode);
    for (const t of found) {
      const text = t.nodeValue, parts = [];
      let at = 0, k;
      while ((k = text.toLowerCase().indexOf(q, at)) >= 0) { parts.push(text.slice(at, k), h("mark", {}, text.slice(k, k + q.length))); at = k + q.length; }
      parts.push(text.slice(at));
      t.replaceWith(...parts.filter((x) => x !== ""));
    }
  };
  const applySearch = () => {
    const raw = search.value.trim(), q = raw.toLowerCase();
    body.classList.toggle("searching", !!q);
    index.classList.toggle("searching", !!q);
    results.hidden = !q;
    links.forEach((a) => { a.querySelector(".s-count")?.remove(); a.classList.remove("hit"); });
    if (!q) { none.textContent = ""; show(section); return; }
    const hit = [];
    for (const [id, pane] of panes) {
      const whole = pane.getAttribute("aria-label").toLowerCase().includes(q);
      let n = 0;
      for (const r of pane.querySelectorAll(".set-row")) {
        const sub = r.classList.contains("set-sub"); // a notice under a row follows that row
        const on = sub ? !r.previousElementSibling?.classList.contains("s-out") && !!r.previousElementSibling : whole || r.textContent.toLowerCase().includes(q);
        r.classList.toggle("s-out", !on);
        if (on && !sub) { n++; r.querySelectorAll(".name, .hint").forEach((x) => mark(x, q)); r.querySelectorAll("details:has(mark)").forEach((d) => (d.open = true)); } // a word found in a closed "Why…" shows
      }
      pane.querySelectorAll(".set-group").forEach((g) => g.classList.toggle("s-out", !g.querySelector(".set-row:not(.s-out)")));
      pane.querySelectorAll(".set-gh").forEach((t) => t.classList.toggle("s-out", !!t.nextElementSibling?.classList.contains("s-out")));
      pane.hidden = !n;
      const a = links.get(id);
      a.classList.remove("on"); a.removeAttribute("aria-current");
      if (n) { hit.push([id, n]); a.classList.add("hit"); a.append(h("span", { class: "s-count", "aria-label": `${n} ${n === 1 ? "match" : "matches"}` }, String(n))); }
    }
    const total = hit.reduce((x, [, n]) => x + n, 0), names = hit.map(([id]) => SECTIONS.find((x) => x[0] === id)[1]);
    rTitle.textContent = total ? `${total} ${total === 1 ? "setting matches" : "settings match"} “${raw}”` : `No setting matches “${raw}”`;
    rSub.textContent = total ? `${names.length > 1 ? "Across" : "In"} ${names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]}. Esc clears the search.` : "Try another word, or pick a section on the left. Esc clears the search.";
    none.textContent = rTitle.textContent;
    body.scrollTop = 0;
  };
  const clearSearch = () => { if (search.value) { search.value = ""; render(); } };
  search.oninput = () => render(); // fresh rows: the marks of the last query go
  body.addEventListener("keydown", (e) => { // Esc on a found control: back to the search, cleared (a text field's Esc is its own)
    if (e.key === "Escape" && search.value && !e.target.matches("input[type=text], input[type=number], input[type=password]")) { clearSearch(); search.focus(); }
  });
  search.onkeydown = (e) => {
    if (e.key === "Escape" && search.value) { e.preventDefault(); e.stopPropagation(); clearSearch(); }
    if (e.key === "Enter") body.querySelector(".settings-pane:not([hidden]) .set-row:not(.s-out) :is(input, select, button, a)")?.focus(); // to the first match
  };
  const rerender = () => {
    const keep = body.scrollTop, fk = document.activeElement?.dataset?.fk;
    render();
    tickSaved(true);
    body.scrollTop = keep;
    // the control the user was on, re-built; a link that went away (Reset to Auto, Use default) hands focus to its row
    const pane = () => body.querySelector(".settings-pane:not([hidden])");
    if (fk) (body.querySelector(`[data-fk="${fk}"]`) ?? body.querySelector(`[data-fk="${fk.replace(/^reset-/, "").replace(/^(?:default|missing)-(models|data)(?:_dir)?$/, "change-$1_dir")}"]`)
      ?? pane()?.querySelector("[data-fk]"))?.focus();
  };
  const off = subscribe((w) => {
    if (w === "settings") loadStorage();
    if (w === "settings" || w === "updates") rerender();
  });
  api.hf().then((r) => { hfUser = r.user; rerender(); }).catch(() => { hfUser = null; rerender(); }); // network call: never block the page on it
  const loadStorage = () => api.storage().then((r) => { storageInfo = r; rerender(); }).catch(() => {});
  render();
  show(section);
  loadStorage();
  root.cleanup = off;
  return root;
}
