// Avatars: a person made once (from a description, or from your photos) and reused in Image and Video.

import { api, state, subscribe, teamOf } from "../store.js";
import { button, closeEsc, contextMenu, emptyState, fmt, friendlyError, icon, likeness as inWords, moreMenu, pill, rovingFocus, runName, stopButton, timeLeft } from "../kit.js";
import { galleryLink, h, mediaUrl, pct, toast } from "../ui.js";
import { useAvatarInImage } from "./image.js";
import { useAvatarInVideo } from "./video.js";
import { showPersonInGallery } from "./gallery.js";

// kept across sheet openings and tab switches; detection/people: who is in the photos (POST /api/avatars/detect),
// person: the one picked; consent: "fictional, or agreed to be drawn" ticked
const form = { name: "", description: "", from: "describe", photos: [], detection: null, people: null, person: null, finding: false, consent: false, problem: "" };
const MAX_PHOTOS = 4;
const CHECK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 5 5 9-10"/></svg>';

// Finds the people in the photos, so you can say which one is the avatar (one person found: picked for you).
async function findPeople(rebuild) {
  const photos = form.photos.filter(Boolean);
  Object.assign(form, { detection: null, people: null, person: null, finding: photos.length > 0, problem: "" });
  rebuild();
  if (!photos.length) return;
  try {
    const found = await api.detectPeople(photos);
    if (photos.join() !== form.photos.filter(Boolean).join()) return; // the photos changed meanwhile
    Object.assign(form, { detection: found.detection, people: found.people, person: found.people.length === 1 ? found.people[0].id : null });
  } catch (e) { form.problem = e.message; } // shown in the sheet until the photos change, not a passing toast
  form.finding = false;
  rebuild();
}

// "+ New" on Image / Video, or a draft's "Someone else": Avatars with the New avatar sheet open on that tab
let pending = null, openHere = null, focusCard = null; // focusCard: the avatar just made, once its card is drawn
export function newAvatar(tab = "describe") {
  if (openHere?.isConnected) return openHere.open(tab);
  pending = tab;
  location.hash = "avatars";
}

// The picker's "Open Avatars ›" on a face still drawing or waiting for a check: Avatars with that avatar's sheet open
let pendingOpen = null;
export function showAvatar(id) {
  pendingOpen = id;
  location.hash = "avatars";
}

// New avatar: a sheet (Describe | From photos), Cancel, then "Draw <name> ⌘↩"
function openSheet(tab) {
  if (tab) form.from = tab;
  document.querySelector("dialog.av-sheet")?.remove();
  const dlg = h("dialog", { class: "sheet av-sheet", "aria-labelledby": "av-sheet-title" });
  const from = document.activeElement;
  const close = () => { dlg.close(); dlg.remove(); (from?.isConnected ? from : document.querySelector(".page-head .bt-primary"))?.focus(); };
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); close(); }); // Esc
  const go = button("primary", "Draw avatar", { kbd: "⌘↩" });
  const why = h("p", { class: "make-why av-why", id: "av-why" }); // a disabled Draw says why in words (rule R2)
  go.setAttribute("aria-describedby", "av-why");
  const ready = () => form.name.trim() && (form.from === "describe" ? form.description.trim() : form.person && form.consent);
  const update = () => {
    const who = form.name.trim() || "avatar";
    go.querySelector("span").textContent = `${form.from === "photos" ? "Cut out" : "Draw"} ${who}`; // nothing is drawn from photos (R4 #88)
    go.disabled = !ready();
    go.title = go.disabled ? (!form.name.trim() ? "Give the avatar a name" : form.from === "describe" ? "Describe what they look like"
      : !form.person ? "Add photos and pick the person" : "Tick that the person is fictional or agreed to it") : "";
    why.textContent = go.title;
  };
  go.onclick = async () => {
    if (!ready()) return;
    go.disabled = true;
    const photos = form.from === "photos";
    try {
      // no toast: the new card says what is happening, and the keyboard goes to it
      if (photos) {
        focusCard = (await api.createAvatar({ name: form.name.trim(), detection: form.detection, person: form.person })).avatar?.id;
        Object.assign(form, { name: "", person: null, consent: false }); // the photos stay: Someone else picks again from them
      } else {
        focusCard = (await api.createAvatar({ name: form.name.trim(), description: form.description })).avatar?.id;
        Object.assign(form, { name: "", description: "" });
      }
      close();
      const card = document.querySelector(`.av-card[data-id="${focusCard}"]`);
      if (card) { focusCard = null; (card.querySelector(".av-open") || card.querySelector("button"))?.focus(); }
    } catch (e) {
      toast(e.message, true);
      if (/expired/.test(e.message)) findPeople(render);
      update();
    }
  };
  dlg.onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); go.click(); } };

  // the photos: each labelled with who is in it (Person 1, 2…), then "Add photo" (click or drop, up to four)
  const addPhotos = async (files) => { // files, or upload names picked from the Gallery
    const room = MAX_PHOTOS - form.photos.length;
    const take = [...files].filter((f) => typeof f === "string" || f.type.startsWith("image/")).slice(0, room);
    if (!take.length) return;
    adding = true;
    render();
    try {
      for (const f of take) form.photos.push(typeof f === "string" ? f : (await api.upload(f)).name);
    } catch (e) { toast(`Upload failed: ${e.message}`, true); }
    adding = false;
    findPeople(render);
  };
  let adding = false;
  const pickMore = () => { const room = MAX_PHOTOS - form.photos.length, g = room > 0 && !adding && galleryLink(addPhotos, { max: room, label: "pick from Gallery" });
    return g ? [" or ", g] : []; };
  const photoRow = () => {
    const labels = (i) => (form.people || []).map((p, k) => (p.in || []).includes(i) && `Person ${k + 1}`).filter(Boolean);
    const tiles = form.photos.map((n, i) => h("figure", { class: "av-photo" }, h("img", { src: `/uploads/${n}`, alt: `Photo ${i + 1}` }),
      labels(i).length > 0 && h("figcaption", { class: "av-badge" }, labels(i).join(" · ")),
      button("secondary", "", { icon: "close", title: `Remove photo ${i + 1}`, compact: true, cls: "av-photo-x", onClick: () => {
        form.photos.splice(i, 1);
        findPeople(render);
      } })));
    const input = h("input", { type: "file", accept: "image/*", multiple: true, hidden: true, onchange: () => addPhotos(input.files) });
    const add = form.photos.length < MAX_PHOTOS && h("button", { type: "button", class: "av-add", disabled: adding, onclick: () => input.click(),
      ondragover: (e) => { e.preventDefault(); add.classList.add("over"); }, ondragleave: () => add.classList.remove("over"),
      ondrop: (e) => { e.preventDefault(); add.classList.remove("over"); addPhotos(e.dataTransfer.files); } },
    icon("plus"), h("span", {}, adding ? "Adding…" : form.photos.length ? "Add photo" : "Add photos"), input);
    return h("div", { class: "av-photos" }, tiles, add);
  };
  const whoRow = () => {
    if (form.finding) return h("p", { class: "av-note", role: "status" }, "Finding the people…");
    if (form.problem) return h("p", { class: "av-note", role: "alert" }, form.problem, " ", /FaceFusion/.test(form.problem) && h("a", { href: "#models", onclick: close }, "Open Models"));
    if (!form.people) return null;
    const row = h("div", { class: "av-who", role: "group", "aria-label": "Who is the avatar?" }, form.people.map((p, k) => {
      const on = form.person === p.id;
      return h("button", { type: "button", class: `av-person${on ? " on" : ""}`, "aria-pressed": String(on), "data-id": p.id,
        title: `In ${p.photos} of the photos`, onclick: () => { form.person = p.id; render(); dlg.querySelector(`.av-person[data-id="${p.id}"]`)?.focus(); } },
      h("span", { class: "av-face" }, h("img", { src: `/uploads/${p.face}`, alt: "" }), on && h("span", { class: "av-check", html: CHECK })),
      h("b", {}, `Person ${k + 1}`), h("small", {}, `in ${p.photos} ${p.photos === 1 ? "photo" : "photos"}`));
    }));
    queueMicrotask(() => rovingFocus(row, ".av-person"));
    const n = form.people.length;
    return [h("div", { class: "av-lbl" }, h("span", {}, n > 1 ? "Who is the avatar?" : "Found one person"),
      h("small", {}, n > 1 ? `${n} people found · ← → to choose` : "picked for you")), row];
  };

  const render = () => {
    if (state.features?.avatar_photos === false) form.from = "describe";
    const photos = form.from === "photos";
    const name = h("input", { type: "text", id: "av-name", placeholder: photos ? "Rafael" : "Mira", maxlength: 60, value: form.name, autocomplete: "off" });
    name.oninput = () => { form.name = name.value; update(); };
    const desc = h("textarea", { id: "av-desc", placeholder: "A fictional woman in her early 30s, oval face, olive skin, dark brown wavy shoulder-length hair with a side part, hazel eyes, a small beauty mark under her left eye…" }, form.description);
    desc.oninput = () => { form.description = desc.value; update(); };
    const consent = h("input", { type: "checkbox", checked: form.consent });
    consent.onchange = () => { form.consent = consent.checked; update(); };
    const who = form.name.trim() || "the avatar";
    const fromPhotos = state.features?.avatar_photos !== false; // switched off in brand/features.json: Describe only
    dlg.replaceChildren(...[
      h("div", { class: "av-sheet-head" }, h("h2", { id: "av-sheet-title" }, "New avatar"),
        fromPhotos && h("div", { class: "seg", role: "group", "aria-label": "How to make it" }, [["describe", "Describe"], ["photos", "From photos"]].map(([k, label]) =>
          h("button", { type: "button", class: form.from === k ? "on" : "", "aria-pressed": String(form.from === k),
            onclick: () => { form.from = k; render(); dlg.querySelector(`.seg button[aria-pressed="true"]`)?.focus(); } }, label)))),
      h("div", { class: "field" }, h("label", { for: "av-name" }, "Name"), name),
      photos ? h("div", { class: "field" }, h("div", { class: "av-lbl" }, h("span", {}, "Photos"), h("small", {}, `1–${MAX_PHOTOS} photos · drop more here`, ...pickMore())), photoRow())
        : h("div", { class: "field" }, h("label", { for: "av-desc" }, "What they look like", h("output", {}, "age, face, hair, eyes, marks")), desc),
      photos && (form.finding || form.people || form.problem) && h("div", { class: "field" }, whoRow()),
      photos && h("label", { class: "av-consent" }, consent, "This person is fictional, or agreed to be drawn"),
      h("p", { class: "av-note" }, photos
        ? `We cut their head out of each photo they are in (about 2 min). You check the pictures before ${who} is saved.`
        : "We draw a portrait, a side view and a full body (about 2 min). Every picture of this avatar starts from them."),
      why,
      h("div", { class: "sheet-acts" }, button("secondary", "Cancel", { onClick: close }), go),
    ].filter(Boolean));
    update();
  };
  dlg.render = render;
  document.body.append(dlg);
  render();
  dlg.showModal();
  dlg.querySelector("#av-name")?.focus();
  return dlg;
}

// ---- cards ---------------------------------------------------------------------------------------------------
const VIEWS = ["Portrait", "Side view", "Full body"], SHORT = ["Portrait", "Side", "Body"];
const WEAK = 0.6; // a drawn picture below this likeness is flagged (avatars.WEAK)
const ZOOM = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5M11 8.5v5M8.5 11h5"/></svg>';
const REDO = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12a8 8 0 1 0 3-6.2M4 4v4h4"/></svg>';
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const clock = (t) => fmt.date(t);
const ffInstalled = () => state.models.find((m) => m.id === "facefusion")?.status.state === "installed";
const canDraw = (a) => !!a.description || a.source === "photos"; // one from plain photos (no job) cannot be drawn again
const stopped = (a, job) => job?.state === "cancelled" || /^Stopped\b/.test(a.error || "");

// "14 pictures · 2 videos": what was made with them, from the finished jobs ("" when nothing yet)
function usage(a) {
  let pics = 0, vids = 0;
  for (const j of state.jobs.values()) if (j.state === "done" && j.kind !== "avatar" && teamOf(j.params).includes(a.id)) j.kind === "video" ? vids++ : (pics += j.outputs.length);
  return [pics && plural(pics, "picture"), vids && plural(vids, "video")].filter(Boolean).join(" · ");
}
// A ready avatar's meta: "Used in 5 pictures · 1 video" (opens the Gallery filtered to them) · face locked
function usedIn(a) {
  const used = usage(a);
  const lock = state.features?.face_lock === false ? null : a.has_embedding ? "face locked" : h("span", { class: "av-nolock", title: ffInstalled()
    ? "No clear face found in the pictures: likeness can't be measured or locked." : "Install FaceFusion (Models) to lock the face and measure the likeness." }, "no face lock");
  const link = used ? h("button", { type: "button", class: "av-used", title: `Show what you made with ${a.name} in the Gallery`, onclick: () => showPersonInGallery(a.id) }, `Used in ${used}`) : "Not used yet";
  return [link, lock && " · ", lock];
}

// "Portrait 1 of 3 · step 9 of 30 · ~2 min left": a drawing's one status line (UX rule: Status)
function drawing(a, job) {
  if (!job || job.state === "queued") { // the tile's pill already says "Waiting #n": say what runs first
    const first = [...state.jobs.values()].find((j) => j.state === "running");
    return first ? `Starts after ${runName(first)}` : "Starts when the Mac has room";
  }
  const step = /step (\d+)\s*(?:\/|of)\s*(\d+)/i.exec(job.stage || ""), left = timeLeft(job);
  let head;
  if (/^Loading/.test(job.stage || "")) head = job.stage;
  else if (a.source === "photos") {
    const n = a.sources?.filter((x) => x.person).length || 1;
    head = `Cutting out photo ${Math.min(n, (job.outputs?.length || 0) + 1)} of ${n}`;
  } else {
    const k = Math.min(2, Math.floor((job.progress || 0) * 3));
    head = `${VIEWS[k]} ${k + 1} of 3`;
  }
  return [head, step && `step ${step[1]} of ${step[2]}`, left].filter(Boolean).join(" · ");
}

// Portrait large, side view and full body small; while drawing, the view being drawn (with the description it is drawn
// from, so the tile is not a blank block) and the ones still to come
function refs(a, job) {
  const src = (i) => (a.ref_sources?.[i] ?? i) + 1; // cut-out i came from photo n
  const pic = (u, label, score, at) => h("figure", {}, h("img", { src: u, alt: label ? `${a.name}, ${label.toLowerCase()}` : "", loading: "lazy" }),
    score != null && h("figcaption", { class: `av-badge ${at}${score < WEAK ? " weak" : ""}`, title: inWords(score).title },
      h("span", { class: `lk lk-${inWords(score).tone}` }, `${label} · ${inWords(score).word.toLowerCase()}`)));
  const skel = (text, cls = "", quote = "") => h("div", { class: `av-skel${cls}` }, quote && h("q", {}, quote), text && h("small", {}, text));
  let items;
  if (a.state === "creating") {
    const outs = (job?.outputs || []).map(mediaUrl), queued = !job || job.state === "queued";
    if (a.source === "photos") items = outs.length ? outs.map((u) => pic(u)) : [skel(queued ? "" : "Cutting out · now", queued ? "" : " now")];
    else {
      const now = Math.min(2, Math.floor((job?.progress || 0) * 3));
      items = VIEWS.map((v, k) => outs[k] ? pic(outs[k], v) : skel(queued ? ""
        : k === now ? `${v} · drawing` : k > now ? `${v} · next` : v, k === now && !queued ? " now" : "", k === 0 ? a.description || "" : ""));
    }
  } else if (!a.urls.length) items = [skel("Not drawn", " mid")];
  else {
    const urls = a.face_url && !a.description && a.source !== "photos" ? [a.face_url] : a.urls.slice(0, 3); // made from plain photos: the face it found
    const label = (i) => (a.source === "photos" ? `Photo ${src(i)}` : SHORT[i] || `Picture ${i + 1}`);
    items = urls.map((u, i) => pic(u, label(i), a.state === "draft" ? a.likeness?.[i] : null, i ? "right" : "left"));
  }
  return h("div", { class: `av-refs n${Math.min(items.length, 3)}` }, items);
}

// Rename in place: ↩ saves, Esc keeps the old name
function rename(el, a) {
  const input = h("input", { type: "text", class: "av-rename", value: a.name, maxlength: 60, "aria-label": "Name" });
  let done = false;
  const finish = (save, keys = true) => {
    if (done) return;
    done = true;
    const name = input.value.trim();
    if (save && name && name !== a.name) api.patchAvatar(a.id, { name }).catch((e) => { toast(e.message, true); input.replaceWith(el); });
    else { input.replaceWith(el); if (keys) el.closest(".av-card")?.querySelector(".bt-icon")?.focus(); }
  };
  input.onkeydown = (e) => { if (e.key === "Enter") finish(true); else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); finish(false); } };
  input.onblur = () => finish(true, false);
  el.replaceWith(input);
  input.focus();
  input.select();
}

// Edit description: a sheet; Save keeps the pictures, Draw again draws new ones from it
function editDescription(a) {
  const dlg = h("dialog", { class: "sheet av-sheet av-desc", "aria-labelledby": "av-desc-title" });
  const end = () => { dlg.close(); dlg.remove(); };
  const desc = h("textarea", { id: "av-desc-edit" }, a.description || "");
  const act = (draw) => async () => {
    try {
      if (draw) { await api.drawAvatar(a.id, { description: desc.value }); toast(`Drawing ${a.name} again`); }
      else { await api.patchAvatar(a.id, { description: desc.value }); toast("Description saved"); }
      end();
    } catch (e) { toast(e.message, true); }
  };
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); end(); });
  dlg.onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); act(true)(); } };
  dlg.append(h("h2", { id: "av-desc-title" }, `${a.name}: description`),
    h("div", { class: "field" }, h("label", { for: "av-desc-edit" }, "What they look like", h("output", {}, "age, face, hair, eyes, marks")), desc),
    h("p", { class: "av-note" }, "Save keeps the pictures. Draw again draws a new portrait, side view and full body from it (about 2 min)."),
    h("div", { class: "sheet-acts" }, button("secondary", "Cancel", { onClick: end }), button("secondary", "Save", { onClick: act(false) }),
      button("primary", "Draw again", { kbd: "⌘↩", onClick: act(true) })));
  document.body.append(dlg);
  dlg.showModal();
  desc.focus();
}

const fail = (e) => toast(e.message, true);
const drawAgain = (a) => api.drawAvatar(a.id).then(() => toast(`Drawing ${a.name} again`), fail);

function avatarCard(a) {
  const job = a.job && state.jobs.get(a.job);
  const busy = a.state === "creating", draft = a.state === "draft", ready = a.state === "ready";
  const failed = a.state === "error", stop = failed && stopped(a, job);
  const photo = a.source === "photos";
  const name = h("h3", { class: "av-name", title: a.name }, a.name);
  let meta = null, side = null, note = null, acts = [], more = null, status = null, flag = null;
  if (busy) {
    status = h("p", { class: "av-status", title: job?.stage || null }, drawing(a, job));
    side = job && stopButton(job, { title: `Stop drawing ${a.name}` });
    flag = job && pill(job);
    note = `Keep working: ${a.name} shows up in Image and Video when ${photo ? "you have checked the pictures" : "the pictures are drawn"}.`;
  } else if (draft) {
    const src = a.sources || [], seen = src.filter((x) => x.person).length;
    meta = src.length ? `From ${seen} of ${plural(src.length, "photo")} · not saved` : "From your photos · not saved yet";
    side = pill("check", { label: "Needs your check", tone: "warn" });
    const low = (a.likeness || []).map((x, i) => [x, i]).filter(([x]) => x != null && x < WEAK).sort((p, q) => p[0] - q[0])[0];
    note = `Is this ${a.name}? Open the picture to look closely before you keep them.${low ? ` Photo ${(a.ref_sources?.[low[1]] ?? low[1]) + 1} looks only partly like them.` : ""}`;
    acts = [
      button("primary", `Keep ${a.name}`, { icon: CHECK, compact: true, title: `Keep ${a.name}`, onClick: () => api.acceptAvatar(a.id).then(() => toast(`${a.name} is ready`), fail) }),
      button("secondary", photo ? "Cut out again" : "Draw again", { icon: REDO, compact: true, title: photo ? "Cut them out of your photos again" : "Draw the pictures again", onClick: () => drawAgain(a) }),
    ];
    more = moreMenu(() => [
      photo && { label: "Someone else…", title: "Drop this one and pick someone else in your photos", run: () => someoneElse(a) },
      { label: "Rename", run: () => rename(name, a) },
    ], { compact: true, label: `More for ${a.name}`, remove: { label: `Delete ${a.name}…`, run: () => api.deleteAvatar(a.id).catch(fail),
      confirm: { title: `Delete the draft of ${a.name}?`, text: "Its pictures go with it. Your own photos are not touched.", ok: "Delete" } } });
  } else if (failed) {
    meta = stop ? (job?.finished ? `You stopped the drawing · ${clock(job.finished)}` : "You stopped the drawing") : friendlyError(a.error || job || "", { kind: "avatar" }).reason;
    side = pill(stop ? "cancelled" : "error");
    acts = [canDraw(a) && button("secondary", stop ? (photo ? "Cut out again" : "Draw again") : "Try again", { icon: REDO, compact: true, onClick: () => drawAgain(a) }),
      button("danger", "Remove", { compact: true, title: `Remove ${a.name}: nothing was drawn`, onClick: () => api.deleteAvatar(a.id).catch(fail) })];
  } else {
    meta = usedIn(a);
    acts = [button("secondary", "New image", { icon: "image", compact: true, onClick: () => useAvatarInImage(a.id) }),
      button("secondary", "New video", { icon: "video", compact: true, onClick: () => useAvatarInVideo(a.id) })];
    side = moreMenu(() => [
      { label: "Rename", run: () => rename(name, a) },
      !photo && a.description && { label: "Edit description…", run: () => editDescription(a) },
      canDraw(a) && { label: photo ? "Cut out again" : "Draw pictures again", run: () => drawAgain(a) },
    ], { compact: true, label: `More for ${a.name}`, remove: { label: `Delete ${a.name}…`, run: () => api.deleteAvatar(a.id).catch(fail),
      confirm: { title: `Delete ${a.name}?`, text: "Their pictures go with them. Images and videos you made with them stay.", ok: "Delete" } } });
  }
  const el = h("article", { class: `av-card${draft ? " draft" : ""}${busy ? " busy" : ""}`, "data-id": a.id },
    h("div", { class: "av-top", onclick: (e) => { // a click on a picture opens it large (A3)
      const fig = e.target.closest(".av-refs > figure");
      if (fig) openAvatar(a.id, { at: [...fig.parentElement.children].indexOf(fig) });
    } }, refs(a, job), flag && h("span", { class: "av-flag" }, flag),
      a.urls.length > 0 && !busy && h("button", { type: "button", class: "av-open", title: `Open ${a.name} (Space)`, "aria-label": `Open ${a.name}`, html: ZOOM,
        onclick: (e) => { e.stopPropagation(); openAvatar(a.id); } })),
    h("div", { class: "av-body" },
      h("div", { class: "av-head" }, h("div", { class: "av-id" }, name, meta && h("p", { class: "av-meta" }, meta)), side),
      status,
      // no empty bar while it waits: it reads as stalled (R4 #93)
      busy && job?.state === "running" && h("div", { class: "bar", role: "progressbar", "aria-label": `Drawing ${a.name}`, "aria-valuenow": Math.round((job?.progress || 0) * 100) },
        h("i", { style: `width:${pct(job?.progress || 0)}` })),
      note && h("p", { class: "av-note" }, note),
      (acts.filter(Boolean).length > 0 || more) && h("div", { class: "av-acts" }, acts, more && h("span", { class: "grow" }), more)));
  if (ready) contextMenu(el, side);
  if (draft) contextMenu(el, more);
  return el;
}

// "Someone else in these photos…": drop this draft and pick again from the same photos
async function someoneElse(a) {
  try { await api.deleteAvatar(a.id); } catch (e) { return fail(e); }
  const sheet = openSheet("photos");
  if (!form.people && form.photos.length) findPeople(sheet.render);
}

// ---- A3: open an avatar to check it ---------------------------------------------------------------------------
// The large picture, the photos it came from (who is in each), how alike in words with the number and where 0.5
// (the same person) sits, more photos of the person, and the decision. Esc closes, ← → step through the avatars.
const PHOTO_PLUS = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>';
function openAvatar(id, { at = 0 } = {}) {
  document.querySelector("dialog.av-view")?.remove();
  const dlg = h("dialog", { class: "sheet av-view", "aria-labelledby": "av-view-title" });
  const from = document.activeElement;
  let shown = at, adding = false;
  const close = () => { off(); dlg.close(); dlg.remove(); const c = document.querySelector(`.av-card[data-id="${id}"] .av-open`); (c || (from?.isConnected ? from : null))?.focus(); };
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
  dlg.closeView = close; // leaving Avatars (back, a shortcut) closes it too
  const step = (d) => {
    const list = state.avatars.filter((x) => x.state !== "creating" || x.urls.length);
    const i = list.findIndex((x) => x.id === id);
    if (i < 0 || list.length < 2) return;
    id = list[(i + d + list.length) % list.length].id;
    shown = 0;
    render();
  };
  dlg.onkeydown = (e) => {
    if (e.target.closest("input, textarea, .menu")) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); step(e.key === "ArrowLeft" ? -1 : 1); }
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); dlg.querySelector(".av-view-acts .bt-primary")?.click(); }
  };
  const addPhotos = async (a, files) => { // files, or upload names picked from the Gallery
    const room = MAX_PHOTOS - (a.sources || []).filter((x) => x.person).length;
    const take = [...files].filter((f) => typeof f === "string" || f.type.startsWith("image/")).slice(0, room);
    if (!take.length) return;
    adding = true;
    render();
    try {
      const names = [];
      for (const f of take) names.push(typeof f === "string" ? f : (await api.upload(f)).name);
      await api.addAvatarPhotos(a.id, names);
    } catch (e) { toast(e.message, true); }
    adding = false;
    render();
  };

  const render = () => {
    const a = state.avatars.find((x) => x.id === id);
    if (!a) return close();
    const job = a.job && state.jobs.get(a.job);
    const draft = a.state === "draft", busy = a.state === "creating", photo = a.source === "photos";
    const src = a.sources || [];
    // what can be shown large: each cut-out / view, then the photos without the person (so "someone else" can be seen)
    const views = a.urls.map((u, i) => ({ url: u, label: photo ? `Photo ${(a.ref_sources?.[i] ?? i) + 1}` : SHORT[i] ? VIEWS[i] : `Picture ${i + 1}`, score: a.likeness?.[i], cover: true }));
    const others = src.map((x, k) => ({ ...x, k })).filter((x) => !x.person).map((x) => ({ url: x.url, label: `Photo ${x.k + 1} · someone else`, cover: false }));
    const all = [...views, ...others];
    shown = Math.min(shown, Math.max(0, all.length - 1));
    const cur = all[shown];
    const look = cur?.score != null ? inWords(cur.score) : null;
    const big = cur ? h("figure", { class: `av-view-big${cur.cover ? " cover" : ""}` }, h("img", { src: cur.url, alt: `${a.name}, ${cur.label.toLowerCase()}` }),
      h("figcaption", { class: "av-badge left", title: look?.title || null }, look ? h("span", { class: `lk lk-${look.tone}` }, `${cur.label} · ${look.word.toLowerCase()}`) : cur.label))
      : h("div", { class: "av-view-big av-skel mid" }, h("small", {}, busy ? drawing(a, job) : "Not drawn"));
    // thumbnails: a photo avatar's photos (who is in each), else its views
    const thumbs = (photo && src.length ? src.map((x, k) => {
      const ref = (a.ref_sources || []).indexOf(k), target = x.person && ref >= 0 ? ref : all.findIndex((v) => v.url === x.url);
      return { url: x.url, label: `Photo ${k + 1} · ${x.person ? a.name : "someone else"}`, target };
    }) : views.map((v, i) => ({ url: v.url, label: v.label, target: i }))).filter((t) => t.target >= 0);
    const strip = thumbs.length > 1 && h("div", { class: "av-view-thumbs", role: "group", "aria-label": photo ? "The photos" : "The pictures" }, thumbs.map((t) =>
      h("button", { type: "button", class: `av-view-thumb${t.target === shown ? " on" : ""}`, "aria-pressed": String(t.target === shown), onclick: () => { shown = t.target; render(); dlg.querySelector(".av-view-thumb.on")?.focus(); } },
        h("img", { src: t.url, alt: "" }), h("span", {}, t.label))));

    const used = usage(a);
    const head = h("div", { class: "av-view-head" },
      closeEsc(close, { cls: "av-view-x" }), // "Close esc" top left, as every full view (R2, R4 #46)
      h("div", { class: "av-view-title" }, h("h2", { id: "av-view-title" }, a.name),
        draft ? pill("check", { label: "Needs your check", tone: "warn" }) : busy && job ? pill(job) : null));
    const meta = h("p", { class: "av-view-meta" }, draft ? "From your photos · not saved yet" : busy ? drawing(a, job)
      : used ? [`Used in ${used} · `, h("button", { type: "button", class: "av-used", onclick: () => { close(); showPersonInGallery(a.id); } }, "Show in Gallery")] : "Not used yet");
    const picked = photo && a.face_url && h("div", { class: "av-view-who" }, h("img", { src: a.face_url, alt: "" }),
      h("div", {}, h("b", {}, draft ? "The person you picked" : "From your photos"),
        h("small", {}, `${a.person_n ? `Person ${a.person_n} · ` : ""}found in ${src.filter((x) => x.person).length || 1} of your ${plural(src.length || 1, "photo")}`)));
    const scores = (a.likeness || []).filter((x) => x != null);
    const score = cur?.score ?? (scores.length ? Math.max(...scores) : null);
    const room = MAX_PHOTOS - src.filter((x) => x.person).length; // avatars.MAX_REFS counts only the photos the person is in
    // the likeness is tied to the photo it measures; a photo of someone else says so instead (R4 #45)
    const measured = cur?.score != null ? cur.label : views[(a.likeness || []).indexOf(score)]?.label;
    const alike = photo && cur && !cur.cover ? h("section", { class: "av-view-alike", "aria-label": "How alike" }, h("h3", {}, "How alike"),
      h("p", {}, `Not used: ${cur.label.replace(/^Photo \d+ · /, "")}. This photo isn't compared.`))
    : photo && score != null && (() => {
      const w = inWords(score), alone = src.filter((x) => x.person).length < 2;
      return h("section", { class: "av-view-alike", "aria-label": `How alike · ${measured || "best photo"}` }, h("h3", {}, `How alike · ${measured || "best photo"}`),
        h("div", { class: "av-alike-row" }, h("b", {}, w.word), h("span", {}, score.toFixed(2))),
        h("div", { class: "av-alike-bar", role: "img", "aria-label": `${w.word}, ${score.toFixed(2)} on a scale where 0.5 is the same person` },
          h("i", { style: `left:${Math.max(0, Math.min(100, score * 100))}%` })),
        h("div", { class: "av-alike-scale" }, h("span", {}, "Someone else"), h("span", {}, "0.5 · same person"), h("span", {}, "Identical")),
        h("p", {}, `The cut-out is compared with the face you picked.${alone ? ` Only one photo shows ${a.name}${busy || room < 1 ? "." : `: add ${room > 1 ? `1–${room} more` : "one more"} of them for a steadier likeness.`}` : ""}`));
    })();
    const input = h("input", { type: "file", accept: "image/*", multiple: true, hidden: true, onchange: () => addPhotos(a, input.files) });
    const gal = !adding && room > 0 && galleryLink((names) => addPhotos(a, names), { max: room, label: "pick from Gallery" });
    const more = photo && !busy && room > 0 && state.features?.avatar_photos !== false && h("section", { class: "av-view-add",
      ondragover: (e) => { e.preventDefault(); e.currentTarget.classList.add("over"); }, ondragleave: (e) => e.currentTarget.classList.remove("over"),
      ondrop: (e) => { e.preventDefault(); e.currentTarget.classList.remove("over"); addPhotos(a, e.dataTransfer.files); } },
    h("h3", {}, `Add photos of ${a.name}`),
    h("div", {}, button("secondary", adding ? "Adding…" : "Add photos…", { icon: PHOTO_PLUS, compact: true, disabled: adding, onClick: () => input.click() }),
      h("small", {}, "or drop them here", ...(gal ? [", or ", gal] : []), ` · ${room} more at most, ${MAX_PHOTOS} in all`), input)); // one limit: 1–4 photos (R4 #88)
    const desc = !photo && a.description && h("section", { class: "av-view-desc" }, h("h3", {}, "Description"), h("p", {}, a.description),
      !busy && button("quiet", "Edit description…", { compact: true, onClick: () => { close(); editDescription(a); } }));
    const acts = draft ? [
      button("primary", `Keep ${a.name}`, { icon: CHECK, kbd: "⌘↩", onClick: () => api.acceptAvatar(a.id).then(() => { toast(`${a.name} is ready`); render(); }, fail) }),
      button("secondary", photo ? "Cut out again" : "Draw again", { icon: REDO, onClick: () => drawAgain(a) }),
      photo && button("quiet", "Someone else…", { title: "Drop this one and pick someone else in your photos", onClick: () => { close(); someoneElse(a); } }),
    ] : busy ? [job && stopButton(job, { compact: false, title: `Stop drawing ${a.name}` })] : a.state === "ready" ? [
      button("secondary", "New image", { icon: "image", onClick: () => { close(); useAvatarInImage(a.id); } }),
      button("secondary", "New video", { icon: "video", onClick: () => { close(); useAvatarInVideo(a.id); } }),
      h("span", { class: "grow" }),
      moreMenu(() => [canDraw(a) && { label: photo ? "Cut out again" : "Draw pictures again", run: () => drawAgain(a) }],
        { label: `More for ${a.name}`, remove: { label: `Delete ${a.name}…`, run: () => { close(); api.deleteAvatar(a.id).catch(fail); },
          confirm: { title: `Delete ${a.name}?`, text: "Their pictures go with them. Images and videos you made with them stay.", ok: "Delete" } } }),
    ] : [];
    const focus = document.activeElement && dlg.contains(document.activeElement) && (document.activeElement.getAttribute("aria-label") || document.activeElement.textContent);
    dlg.replaceChildren(
      h("div", { class: "av-view-media" }, big, strip),
      h("div", { class: "av-view-side" }, head, meta, picked, alike, desc, more, h("span", { class: "grow" }),
        h("div", { class: "av-view-acts" }, acts.filter(Boolean))));
    const again = focus && [...dlg.querySelectorAll("button")].find((b) => (b.getAttribute("aria-label") || b.textContent) === focus);
    (again || dlg.querySelector(".av-view-acts .bt-primary, .av-view-acts .bt"))?.focus();
  };
  const off = subscribe((w) => { if (w === "avatars" || (w === "jobs" && state.avatars.find((x) => x.id === id)?.state === "creating")) render(); });
  document.body.append(dlg);
  dlg.showModal();
  render();
}

// No avatars yet: what one is, and the two ways in (each opens the sheet on its tab). The faces are the app's own
// fictional samples, faded: what you get, not real people.
const DESCRIBE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 7h14M5 12h14M5 17h9"/></svg>';
const CAMERA = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8h3l2-2.5h6L17 8h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>';
function empty() {
  const tile = (ic, title, text, cta, tab) => h("button", { type: "button", class: "av-choice", onclick: () => openSheet(tab) },
    h("span", { class: "av-choice-ic", html: ic }), h("b", {}, title), h("span", {}, text), h("span", { class: "av-choice-cta" }, cta));
  const ff = ffInstalled();
  const el = emptyState({ pictures: ["face-1.jpg", "face-2.jpg", "face-3.jpg"].map((f) => `assets/samples/${f}`),
    title: "Make your first avatar",
    text: "Draw a person once — a portrait, a side view and a full body — then pick them in Image or Video and they keep the same face.",
    actions: [tile(DESCRIBE, "Describe a person", "Age, face, hair, eyes, marks. Best for fictional characters.", h("span", {}, "Describe… ", h("kbd", {}, "⌘N")), "describe"),
      state.features?.avatar_photos !== false && tile(CAMERA, "From photos", "1–4 photos of someone who agreed to it; you pick the person.", "Choose photos…", "photos")],
    foot: ["Takes about 2 minutes on this Mac · ", ff ? "Face lock uses FaceFusion, installed" : ["Face lock needs FaceFusion · ", h("a", { class: "link-btn", href: "#models" }, "Install it")]] }); // a normal accent link (R4 #86)
  el.classList.add("av-empty");
  return el;
}

export function avatarsView() {
  const cards = h("div", { class: "cards avatars" });
  const add = button("primary", "New avatar", { icon: "plus", onClick: () => openSheet() });
  const render = () => {
    // a redraw (rename saved, Keep, Draw again…) keeps the keyboard on the same card: same button, else its ⋯ / first button
    const f = document.activeElement, card = cards.contains(f) && f.closest(".av-card");
    const was = card && [card.dataset.id, f.getAttribute("aria-label") || f.textContent];
    add.style.display = state.avatars.length ? "" : "none"; // the empty state offers the two ways in itself
    cards.classList.toggle("cards", state.avatars.length > 0);
    cards.replaceChildren(...(state.avatars.length ? state.avatars.map(avatarCard) : [empty()]));
    const fresh = focusCard && cards.querySelector(`.av-card[data-id="${focusCard}"]`);
    if (fresh) { focusCard = null; return (fresh.querySelector(".av-open") || fresh.querySelector("button"))?.focus(); }
    const now = was && cards.querySelector(`.av-card[data-id="${was[0]}"]`);
    if (was) (now ? [...now.querySelectorAll("button")].find((b) => (b.getAttribute("aria-label") || b.textContent) === was[1]) || now.querySelector(".bt-icon, button") : add)?.focus();
  };
  // job progress redraws the cards only while one is being drawn, and never under your typing (a focused button is kept
  // by render, so the new card that gets the keyboard still counts up)
  const typing = () => cards.contains(document.activeElement) && document.activeElement.matches("input, textarea, select, [contenteditable]");
  const off = subscribe((w) => {
    if (w === "avatars" || (w === "jobs" && state.avatars.some((a) => a.state === "creating") && !typing())) render();
  });
  render();
  const root = h("div", { class: "page" },
    h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Avatars"),
      h("p", { class: "sub", style: "margin:6px 0 0" }, "A person you make once and put in any image or video: the same face every time.")),
      add),
    cards);
  // ⌘N: New avatar (Describe), on this screen only
  const keys = (e) => { if (e.key === "n" && (e.metaKey || e.ctrlKey) && !e.shiftKey && !document.querySelector("dialog[open]")) { e.preventDefault(); openSheet("describe"); } };
  document.addEventListener("keydown", keys);
  root.open = (tab) => openSheet(tab);
  openHere = root;
  if (pending) { const tab = pending; pending = null; queueMicrotask(() => root.isConnected && openSheet(tab)); }
  if (pendingOpen) { const id = pendingOpen; pendingOpen = null; queueMicrotask(() => root.isConnected && (state.avatars.find((x) => x.id === id && x.urls.length) ? openAvatar(id) : cards.querySelector(`.av-card[data-id="${id}"] button`)?.focus())); }
  root.cleanup = () => { off(); document.removeEventListener("keydown", keys); document.querySelector("dialog.av-sheet")?.remove(); document.querySelector("dialog.av-view")?.closeView(); };
  return root;
}
