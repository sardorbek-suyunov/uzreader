// UzReader demo page. Plain JavaScript, no build step and no external files, so the demo
// also works without internet.
//
// Flow: choose or drop a photo/PDF -> "Convert to text" sends it to /api/read -> the page
// shows each processing step (per page for a PDF) and the recognized text. The Original
// text is editable; Latin and Cyrillic are made from it on the server and are read-only,
// so switching scripts never loses an edit.
"use strict";

const $ = (id) => document.getElementById(id);

const CAPTIONS = {
  gray: (p) => `Grayscale page, straightened by ${p.angle}°`,
  flat: () => "Shadows and uneven light removed (the paper background is divided out)",
  binary: () => "Sauvola binarization: ink black, paper white",
  lines: (p) => `${p.lines.length} text ${p.lines.length === 1 ? "line" : "lines"} found, numbered in reading order`,
};
const SCRIPT_API = { latin: "/api/latin", cyrillic: "/api/cyrillic" };
const SCRIPT_NAME = { original: "Original", latin: "Latin", cyrillic: "Cyrillic" };
const IMAGE_EXT = /\.(jpe?g|png|bmp|tiff?|webp|gif)$/i;

const state = {
  file: null,          // the chosen File
  localUrl: null,      // object URL of the chosen photo, for the preview before converting
  data: null,          // last /api/read response
  page: 0,             // index into data.pages
  step: "lines",       // image shown: gray | flat | binary | lines
  original: "",        // text of the Original view, including the user's edits
  script: "original",  // original | latin | cyrillic
  busy: false,
  scriptRequest: 0,    // ignores late answers when scripts are switched quickly
  info: null,
};

/* ---------- helpers ---------- */

function setStatus(message, isError = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", isError);
}

async function callApi(url, init) {
  let response;
  try {
    response = await fetch(url, init);
  } catch {
    throw new Error("Could not reach the UzReader server. Is it still running?");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : `Server error ${response.status}.`);
  }
  return body;
}

function isPdf(file) {
  return file.type === "application/pdf" || /\.pdf$/i.test(file.name);
}

function kindOf(file) {
  if (isPdf(file)) return "PDF";
  const ext = (file.name.match(/\.([a-z0-9]+)$/i) || [])[1];
  return ext ? ext.toUpperCase().replace("JPEG", "JPG") : "FILE";
}

function formatSize(bytes) {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

function stem(name) {
  return (name || "uzreader").replace(/\.[^.]+$/, "") || "uzreader";
}

/* ---------- model info ---------- */

async function loadInfo() {
  const list = $("model");
  try {
    const info = await callApi("/api/info");
    state.info = info;
    const chips = [
      String(info.model).toUpperCase(),
      `${(info.params / 1e6).toFixed(2)}M parameters`,
      info.decode === "greedy" ? "greedy decoding" : info.decode,
      String(info.device).toUpperCase(),
    ];
    if (!info.untrained) chips.push(`trained ${info.step.toLocaleString("en-US")} steps`);
    if (info.val && info.val.CER !== undefined) chips.push(`val CER ${(100 * info.val.CER).toFixed(1)}%`);
    list.replaceChildren(...chips.map((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      return li;
    }));
    list.title = info.checkpoint;
    $("untrained").hidden = !info.untrained;
    if (info.max_upload_mb) $("maxMb").textContent = info.max_upload_mb;
    if (info.hosted) {
      $("privacy").textContent = "Your file is sent to this server only to be read; it is not stored.";
    }
  } catch (err) {
    const li = document.createElement("li");
    li.className = "error";
    li.textContent = err.message;
    list.replaceChildren(li);
  }
}

/* ---------- choosing a file ---------- */

function chooseFile(file) {
  if (!file || state.busy) return;
  if (!isPdf(file) && !file.type.startsWith("image/") && !IMAGE_EXT.test(file.name)) {
    setStatus(`“${file.name}” is not a photo or a PDF. Choose a JPG, PNG or PDF file.`, true);
    return;
  }
  resetResults();
  state.file = file;

  $("chosenName").textContent = file.name;
  $("chosenMeta").textContent = isPdf(file)
    ? `PDF, ${formatSize(file.size)}. Up to ${state.info?.max_pdf_pages ?? 10} pages are read.`
    : `Photo, ${formatSize(file.size)}`;
  $("chosenKind").textContent = kindOf(file);
  $("chosenKind").classList.toggle("pdf", isPdf(file));
  $("drop").hidden = true;
  $("chosen").hidden = false;

  if (state.localUrl) URL.revokeObjectURL(state.localUrl);
  state.localUrl = null;
  $("local").hidden = true;
  if (!isPdf(file)) {
    state.localUrl = URL.createObjectURL(file);
    $("localImg").onload = () => { if (state.file === file && !state.data) $("local").hidden = false; };
    $("localImg").onerror = () => { $("local").hidden = true; };   // e.g. HEIC: the server explains
    $("localImg").src = state.localUrl;
  }

  $("convert").disabled = false;
  $("clear").disabled = false;
  setStatus("Ready. Press Convert to text.");
  $("convert").focus();
}

function resetResults() {
  state.data = null;
  state.page = 0;
  state.step = "lines";
  $("viewer").hidden = true;
  $("preview").removeAttribute("src");
  showOriginal("");
  updateTextButtons();
  setStatus("");
}

function clearAll() {
  if (state.busy) return;
  resetResults();
  state.file = null;
  if (state.localUrl) URL.revokeObjectURL(state.localUrl);
  state.localUrl = null;
  $("local").hidden = true;
  $("localImg").removeAttribute("src");
  $("chosen").hidden = true;
  $("drop").hidden = false;
  $("convert").disabled = true;
  $("clear").disabled = true;
  $("file").value = "";
}

/* ---------- converting ---------- */

function setBusy(busy) {
  state.busy = busy;
  $("convert").classList.toggle("busy", busy);
  $("convert").disabled = busy || !state.file;
  $("convertLabel").textContent = busy ? "Converting…" : "Convert to text";
  $("clear").disabled = busy || !state.file;
  $("change").disabled = busy;
}

async function convert() {
  const file = state.file;
  if (!file || state.busy) return;
  setBusy(true);
  const started = performance.now();
  const what = isPdf(file) ? "the PDF, page by page" : "the photo";
  const tick = () => setStatus(`Reading ${what}… ${Math.round((performance.now() - started) / 1000)} s`);
  tick();
  const timer = setInterval(tick, 1000);

  const form = new FormData();
  form.append("photo", file);
  try {
    const d = await callApi("/api/read", { method: "POST", body: form });
    if (state.file !== file) return;          // cleared or replaced meanwhile
    state.data = d;
    state.page = 0;
    state.step = d.lines.length ? "lines" : "gray";
    showOriginal(d.text);
    $("local").hidden = true;
    $("viewer").hidden = false;
    showPage();
    updateTextButtons();
    reportResult(d, (performance.now() - started) / 1000);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    clearInterval(timer);
    setBusy(false);
  }
}

function reportResult(d, seconds) {
  const pages = d.pages.length;
  if (!d.lines.length) {
    setStatus(pages > 1
      ? "No text lines found on these pages. Is the PDF a scan of printed text?"
      : "No text lines found. Try a sharper photo, taken straight on and closer to the page.", true);
    return;
  }
  const ms = d.ms;
  let message = `Read ${d.lines.length} ${d.lines.length === 1 ? "line" : "lines"}`
    + (pages > 1 ? ` from ${pages} pages` : "")
    + ` in ${seconds.toFixed(1)} s (preprocessing ${ms.preprocess} ms, segmentation ${ms.segment} ms, `
    + `recognition ${ms.recognize} ms).`;
  if (d.page_count > pages) message += ` Only the first ${pages} of ${d.page_count} pages were read.`;
  setStatus(message);
}

/* ---------- viewer ---------- */

function showPage() {
  const d = state.data;
  if (!d) return;
  const page = d.pages[state.page];
  $("preview").src = page.images[state.step];
  const caption = CAPTIONS[state.step](page);
  $("preview").alt = caption;
  $("caption").textContent = d.pages.length > 1 ? `Page ${page.page}: ${caption}` : caption;
  for (const tab of $("steps").querySelectorAll("button")) {
    tab.setAttribute("aria-selected", String(tab.dataset.img === state.step));
  }
  const many = d.pages.length > 1;
  $("pager").hidden = !many;
  if (many) {
    $("pageLabel").textContent = `Page ${state.page + 1} of ${d.pages.length}`;
    $("prevPage").disabled = state.page === 0;
    $("nextPage").disabled = state.page === d.pages.length - 1;
  }
}

function turnPage(delta) {
  const d = state.data;
  if (!d) return;
  state.page = Math.min(d.pages.length - 1, Math.max(0, state.page + delta));
  showPage();
}

/* ---------- text and scripts ---------- */

function setScriptButtons() {
  for (const button of document.querySelectorAll(".scripts button")) {
    button.setAttribute("aria-pressed", String(button.dataset.script === state.script));
  }
  $("text").readOnly = state.script !== "original";
  $("hint").textContent = state.script === "original"
    ? ""
    : `${SCRIPT_NAME[state.script]} version of the Original text, read-only. Switch to Original to edit.`;
}

function showOriginal(text) {
  if (text !== undefined) state.original = text;
  state.scriptRequest++;
  state.script = "original";
  $("text").value = state.original;
  setScriptButtons();
  updateStats();
}

async function showScript(script) {
  if (script === state.script) return;
  if (state.script === "original") state.original = $("text").value;
  if (script === "original") { showOriginal(); return; }
  const request = ++state.scriptRequest;
  try {
    const d = await callApi(SCRIPT_API[script], {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: state.original }),
    });
    if (request !== state.scriptRequest) return;
    state.script = script;
    $("text").value = d.text;
    setScriptButtons();
    updateStats();
  } catch (err) {
    $("hint").textContent = err.message;
  }
}

function updateStats() {
  const text = $("text").value;
  const stats = $("stats");
  if (!text.trim()) { stats.replaceChildren(); return; }
  const lines = text.split("\n").filter((line) => line.trim()).length;
  const count = document.createElement("b");
  count.textContent = lines;
  stats.replaceChildren(count, ` ${lines === 1 ? "line" : "lines"}, ${text.length.toLocaleString("en-US")} characters`);
}

function updateTextButtons() {
  const empty = !$("text").value.trim();
  $("copy").disabled = empty;
  $("download").disabled = empty;
}

function flash(button, message) {
  const label = button.dataset.label || button.textContent;
  button.dataset.label = label;
  button.textContent = message;
  setTimeout(() => { button.textContent = label; }, 1400);
}

async function copyText() {
  const text = $("text").value;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    $("text").select();               // fallback for browsers without the clipboard API
    document.execCommand("copy");
  }
  flash($("copy"), "Copied");
}

function downloadText() {
  const blob = new Blob([$("text").value], { type: "text/plain;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  const suffix = state.script === "original" ? "" : `-${state.script}`;
  link.download = `${stem(state.file?.name)}${suffix}.txt`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  flash($("download"), "Downloaded");
}

/* ---------- events ---------- */

$("file").addEventListener("change", (e) => {
  chooseFile(e.target.files[0]);
  e.target.value = "";                // allow choosing the same file again
});
$("change").addEventListener("click", () => $("file").click());
$("convert").addEventListener("click", convert);
$("clear").addEventListener("click", clearAll);

// A file dropped anywhere on the page is chosen; without this the browser would open it.
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; $("drop").classList.add("over"); });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("drop").classList.remove("over"); } });
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  $("drop").classList.remove("over");
  chooseFile(e.dataTransfer.files[0]);
});

window.addEventListener("keydown", (e) => {
  // Not while editing the text: converting again would replace the edits.
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && e.target !== $("text") && !$("convert").disabled) {
    e.preventDefault();
    convert();
  }
});

$("steps").addEventListener("click", (e) => {
  const button = e.target.closest("button[data-img]");
  if (!button) return;
  state.step = button.dataset.img;
  showPage();
});
$("prevPage").addEventListener("click", () => turnPage(-1));
$("nextPage").addEventListener("click", () => turnPage(1));

for (const button of document.querySelectorAll(".scripts button")) {
  button.addEventListener("click", () => showScript(button.dataset.script));
}
$("text").addEventListener("input", () => { updateStats(); updateTextButtons(); });
$("copy").addEventListener("click", copyText);
$("download").addEventListener("click", downloadText);

loadInfo();
