// UzReader demo page. Plain JavaScript, no build step and no external files, so the demo
// also works without internet.
"use strict";

const $ = (id) => document.getElementById(id);

const CAPTIONS = {
  gray: (d) => `Grayscale photo, deskewed by ${d.angle}°`,
  flat: () => "Shadows and uneven light removed (paper background divided out)",
  binary: () => "Sauvola binarization: ink black, paper white",
  lines: (d) => `${d.lines.length} text lines found, numbered in reading order`,
};

const state = {
  data: null,          // last /api/read response
  original: "",        // text of the Original view, including the user's edits
  view: "original",    // "original" | "latin"
  busy: false,
};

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
    throw new Error(typeof body.detail === "string" ? body.detail : `Server error ${response.status}`);
  }
  return body;
}

async function loadInfo() {
  try {
    const info = await callApi("/api/info");
    const parts = [info.model, `${(info.params / 1e6).toFixed(2)}M params`, info.decode, info.device];
    if (!info.untrained) parts.push(`step ${info.step}`);
    if (info.val && info.val.CER !== undefined) parts.push(`val CER ${(100 * info.val.CER).toFixed(1)}%`);
    $("model").textContent = parts.join(" · ");
    $("model").title = info.checkpoint;
    $("untrained").hidden = !info.untrained;
  } catch (err) {
    $("model").textContent = err.message;
  }
}

function showImage(name) {
  const d = state.data;
  if (!d) return;
  $("preview").src = d.images[name];
  $("preview").alt = CAPTIONS[name](d);
  $("caption").textContent = CAPTIONS[name](d);
  for (const tab of $("views").querySelectorAll("button")) {
    tab.setAttribute("aria-selected", String(tab.dataset.img === name));
  }
}

async function readPhoto(file) {
  if (!file || state.busy) return;
  state.busy = true;
  $("drop").classList.add("busy");
  setStatus(`Reading ${file.name} …`);
  const form = new FormData();
  form.append("photo", file);
  try {
    const d = await callApi("/api/read", { method: "POST", body: form });
    state.data = d;
    showOriginal(d.text);
    $("views").hidden = false;
    $("figure").hidden = false;
    showImage(d.lines.length ? "lines" : "gray");
    const ms = d.ms;
    setStatus(d.lines.length
      ? `${d.lines.length} lines · preprocessing ${ms.preprocess} ms · segmentation ${ms.segment} ms · recognition ${ms.recognize} ms`
      : "No text lines found. Try a sharper photo, taken closer to the page.", !d.lines.length);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    state.busy = false;
    $("drop").classList.remove("busy");
  }
}

// Original view: editable. Latin view: generated from the Original text by the server's
// cyrillic_to_latin and read-only, so switching views can never lose an edit.
function setViewButtons() {
  $("viewOriginal").setAttribute("aria-pressed", String(state.view === "original"));
  $("viewLatin").setAttribute("aria-pressed", String(state.view === "latin"));
  $("text").readOnly = state.view === "latin";
  $("hint").textContent = state.view === "latin"
    ? "Latin view, made from the Original text. Switch to Original to edit."
    : "";
}

function showOriginal(text) {
  if (text !== undefined) state.original = text;
  $("text").value = state.original;
  state.view = "original";
  setViewButtons();
}

async function showLatin() {
  if (state.view === "latin") return;
  state.original = $("text").value;
  try {
    const d = await callApi("/api/latin", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: state.original }),
    });
    $("text").value = d.text;
    state.view = "latin";
    setViewButtons();
  } catch (err) {
    $("hint").textContent = err.message;
  }
}

function flash(button, message) {
  const label = button.dataset.label || button.textContent;
  button.dataset.label = label;
  button.textContent = message;
  setTimeout(() => { button.textContent = label; }, 1200);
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
  link.download = state.view === "latin" ? "uzreader-latin.txt" : "uzreader.txt";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

$("file").addEventListener("change", (e) => {
  readPhoto(e.target.files[0]);
  e.target.value = "";                // allow choosing the same file again
});

// A photo dropped anywhere is read; without this the browser would navigate away to it.
window.addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
window.addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("drop").classList.remove("over"); });
window.addEventListener("drop", (e) => {
  e.preventDefault();
  $("drop").classList.remove("over");
  readPhoto(e.dataTransfer.files[0]);
});

$("views").addEventListener("click", (e) => {
  if (e.target.dataset.img) showImage(e.target.dataset.img);
});
$("viewOriginal").addEventListener("click", () => { if (state.view !== "original") showOriginal(); });
$("viewLatin").addEventListener("click", showLatin);
$("copy").addEventListener("click", copyText);
$("download").addEventListener("click", downloadText);

loadInfo();
