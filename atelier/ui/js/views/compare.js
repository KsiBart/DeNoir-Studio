// Compare (G2): a run's images side by side, whole. 1–9 keep or drop one (keepers turn pink, the rest dim), Z zooms
// every image to the same spot at 100 % (the pointer moves the spot), ‹ Run 2 of 6 › (← →) pages through the screen's
// runs of several, "Move the other N to Trash" (red text, Undo in the toast) stays disabled with its reason in words
// until something is kept; once one is, the others carry a red "to Trash" tag (board A3). Close (esc) at the top left, as in Quick Look.

import { api, jobsOf, screenOf, state, subscribe } from "../store.js";
import { button, closeEsc, icon, modelName } from "../kit.js";
import { h, lightbox, media, toast } from "../ui.js";

const HEART = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20s-7.5-4.6-7.5-10.2A4.3 4.3 0 0 1 12 7.1a4.3 4.3 0 0 1 7.5 2.7C19.5 15.4 12 20 12 20z"/></svg>';
const ZOOM = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5M11 8v6M8 11h6"/></svg>';
const LEFT = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m15 6-6 6 6 6"/></svg>';
const RIGHT = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>';
// output n of a run is saved as <job id>-n.png (engines.output_path), so its seed stays right after others are deleted
const nth = (path) => Number(/-(\d+)\.\w+$/.exec(path)?.[1] || 0);
// "1", "1 and 3", "1, 2 and 4"
const and = (xs) => (xs.length < 2 ? String(xs[0] ?? "") : `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}`);

export function openCompare(job) {
  document.querySelector(".compare")?.close();
  const back = document.activeElement;
  let id = job.id, keep = new Set(), zoom = false;
  const stacks = () => jobsOf(screenOf(job.kind)).filter((j) => j.outputs.length > 1 && j.state !== "running" && j.state !== "queued");
  const box = h("div", { class: "compare", role: "dialog", "aria-modal": "true", "aria-labelledby": "compare-title", tabindex: -1 });
  const close = () => { off(); document.removeEventListener("keydown", keys, true); box.remove(); back?.focus?.(); };
  box.close = close;
  const toggle = (i) => { keep.has(i) ? keep.delete(i) : keep.add(i); render(); };
  const page = (d) => {
    const list = stacks(), at = list.findIndex((j) => j.id === id);
    if (list.length < 2) return;
    id = list[(at + d + list.length) % list.length].id;
    keep = new Set();
    render();
  };
  const setZoom = (on = !zoom) => { zoom = on; box.classList.toggle("zoom", zoom); render(); };
  // the spot every image shows at 100 %: where the pointer is, as a fraction of the picture
  const spot = (e) => {
    const f = e.target.closest?.("figure");
    if (!zoom || !f) return;
    const r = f.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
    box.style.setProperty("--zx", `${Math.round(Math.min(1, Math.max(0, x)) * 100)}%`);
    box.style.setProperty("--zy", `${Math.round(Math.min(1, Math.max(0, y)) * 100)}%`);
  };
  box.addEventListener("pointermove", spot);
  const remove = async () => {
    const j = state.jobs.get(id), drop = j.outputs.map((_, i) => i).filter((i) => !keep.has(i));
    try {
      const undo = await api.trash(id, drop);
      api.favourite(id, true).catch(() => {}); // the keepers' run becomes a favourite (the Gallery's heart, params.favourite)
      close();
      toast(`Moved ${drop.length} to the Trash`, false, { label: "Undo", run: () => api.untrash(id, undo).catch((e) => toast(e.message, true)) });
    } catch (e) { toast(e.message, true); }
  };
  const keys = (e) => {
    if (e.target.closest?.("input, textarea, select") || document.querySelector(".lightbox")) return;
    const n = state.jobs.get(id)?.outputs.length || 0;
    if (e.key === "Escape") close();
    else if (e.key === "ArrowLeft") page(-1);
    else if (e.key === "ArrowRight") page(1);
    else if (/^[1-9]$/.test(e.key) && Number(e.key) <= n) toggle(Number(e.key) - 1);
    else if (e.key.toLowerCase() === "z" && !e.metaKey && !e.ctrlKey && !e.altKey) setZoom();
    else if (e.key === "Tab") { // keep focus inside the dialog
      const f = [...box.querySelectorAll("button:not(:disabled)")];
      if (e.shiftKey ? document.activeElement === f[0] : document.activeElement === f.at(-1)) { e.preventDefault(); (e.shiftKey ? f.at(-1) : f[0]).focus(); }
      return;
    } else return;
    e.preventDefault();
    e.stopPropagation(); // the studio's own ← → must not flip the canvas underneath
  };
  const render = () => {
    const j = state.jobs.get(id);
    if (!j || j.outputs.length < 2) return close();
    const had = document.activeElement?.dataset?.f; // a re-render keeps the focused control focused
    const p = j.params, n = j.outputs.length, m = Math.min(n, 9);
    const seed = (path) => typeof p.seed === "number" && !p.extend ? p.seed + nth(path) : null;
    const seeds = j.outputs.map(seed).filter((s) => s != null);
    const others = n - keep.size, kept = [...keep].sort((a, b) => a - b).map((i) => i + 1);
    const list = stacks(), at = list.findIndex((x) => x.id === id);
    const zoomBtn = button("secondary", "Zoom all · Z", { icon: ZOOM, compact: true, title: "Every image at 100 %, at the same spot: move the pointer to look around",
      attrs: { "aria-pressed": String(zoom), "aria-keyshortcuts": "Z", "data-f": "zoom" }, onClick: () => setZoom() });
    const runs = list.length > 1 && h("div", { class: "cmp-runs", role: "group", "aria-label": "Runs" },
      button("quiet", "", { icon: LEFT, compact: true, title: "Previous run (←)", attrs: { "data-f": "prev" }, onClick: () => page(-1) }),
      h("span", { "aria-live": "polite" }, `Run ${at + 1} of ${list.length}`),
      button("quiet", "", { icon: RIGHT, compact: true, title: "Next run (→)", attrs: { "data-f": "next" }, onClick: () => page(1) }));
    const trash = button("danger", keep.size && others ? `Move the other ${others} to Trash` : "Move the others to Trash",
      { icon: "trash", cls: "cmp-trash", disabled: !keep.size || !others, attrs: { "data-f": "trash" }, onClick: remove });
    box.replaceChildren(
      h("header", {},
        closeEsc(close, { cls: "cmp-close" }),
        h("div", { class: "cmp-title" }, h("h2", { id: "compare-title" }, `Compare · ${n} images`),
          h("p", {}, [p.prompt, modelName(j.model), seeds.length && `seed${seeds.length > 1 ? `s ${Math.min(...seeds)}…${Math.max(...seeds)}` : ` ${seeds[0]}`}`].filter(Boolean).join(" · "))),
        zoomBtn, runs),
      h("div", { class: `compare-grid${n > 4 ? " wide" : ""}${keep.size ? " some" : ""}` }, j.outputs.map((path, i) => {
        const on = keep.has(i), s = seed(path);
        return h("figure", { class: on ? "on" : "", onclick: () => toggle(i), ondblclick: () => lightbox(j, { index: i }) },
          media(path),
          h("button", { type: "button", class: "keep", "aria-pressed": String(on), "aria-label": `Keep image ${i + 1}`, title: `Keep or drop (${i + 1})`, "data-f": `k${i}`,
            html: `${HEART}<span>Keep</span>${i < 9 ? `<kbd aria-hidden="true">${i + 1}</kbd>` : ""}`, onclick: (e) => { e.stopPropagation(); toggle(i); } }),
          h("figcaption", { class: "g-pill" }, `${i + 1}${s != null ? ` · seed ${s}` : ""}`),
          on && h("span", { class: "keeper" }, "Keeper"),
          !on && keep.size > 0 && h("span", { class: "to-trash" }, icon("trash"), "to Trash")); // what the red button does to it (board A3)
      })),
      h("footer", { class: "card" },
        h("span", { class: "cmp-heart", html: HEART }),
        // the reason the trash button is off, in words beside it (rule R2 "Disabled controls")
        h("span", { class: "cmp-say" }, h("b", {}, !keep.size ? `Pick the ones to keep (1–${m})` : others ? `Keeping ${and(kept)}` : `Keeping all ${n}`),
          h("span", { class: "hint" }, ` · 1–${m} keep or drop · Z zoom all to the same spot${list.length > 1 ? " · ← → other runs" : ""}`)),
        h("span", { class: "acts" },
          button("secondary", `Keep all ${n}`, { title: "Close and keep every image", attrs: { "data-f": "all" }, onClick: close }),
          trash)));
    const f = had && box.querySelector(`[data-f="${had}"]`);
    if (f && !f.disabled) f.focus();
    else if (had || document.activeElement === document.body) box.focus();
  };
  const off = subscribe((w) => w === "jobs" && box.isConnected && render());
  document.addEventListener("keydown", keys, true);
  render();
  document.body.append(box);
  box.focus();
}
