const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const els = {
  empty: document.getElementById("empty"),
  loading: document.getElementById("loading"),
  error: document.getElementById("error"),
  result: document.getElementById("result"),
  verdict: document.getElementById("verdict"),
  label: document.getElementById("verdict-label"),
  sub: document.getElementById("verdict-sub"),
  area: document.getElementById("stat-area"),
  brain: document.getElementById("stat-brain"),
  diceBox: document.getElementById("stat-dice-box"),
  dice: document.getElementById("stat-dice"),
  slice: document.getElementById("img-slice"),
  overlay: document.getElementById("img-overlay"),
  caption: document.getElementById("overlay-caption"),
};

function show(state) {
  els.empty.hidden = state !== "empty";
  els.loading.hidden = state !== "loading";
  els.error.hidden = state !== "error";
  els.result.hidden = state !== "result";
}

function render(data) {
  els.verdict.className = "verdict " + (data.found ? "found" : "clear");
  els.label.textContent = data.found ? "Tumor region found" : "No tumor region found";
  els.sub.textContent = "highest pixel probability " + (data.max_probability * 100).toFixed(1) + "%";
  els.area.textContent = data.tumor_pixels.toLocaleString("en-US");
  els.brain.textContent = data.brain_percent.toFixed(1) + "%";

  const isSample = data.dice !== null && data.dice !== undefined;
  els.diceBox.hidden = !isSample;
  if (isSample) els.dice.textContent = data.dice.toFixed(3);
  els.caption.textContent = isSample
    ? "Model's tumor area (red) and radiologist's outline (green)"
    : "Model's tumor outline (red)";

  els.slice.src = data.image;
  els.overlay.src = data.overlay;
  show("result");
}

async function send(formData) {
  show("loading");
  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");
    render(data);
  } catch (err) {
    els.error.textContent = err.message || "Something went wrong.";
    show("error");
  }
}

function sendFile(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("image", file);
  send(fd);
}

fileInput.addEventListener("change", () => { sendFile(fileInput.files[0]); fileInput.value = ""; });

["dragenter", "dragover"].forEach(ev => dropzone.addEventListener(ev, e => {
  e.preventDefault(); dropzone.classList.add("dragover");
}));
["dragleave", "drop"].forEach(ev => dropzone.addEventListener(ev, e => {
  e.preventDefault(); dropzone.classList.remove("dragover");
}));
dropzone.addEventListener("drop", e => sendFile(e.dataTransfer.files[0]));

// Example buttons send the example's name, so the server can also load the radiologist's mask
document.querySelectorAll(".sample").forEach(btn => btn.addEventListener("click", () => {
  const fd = new FormData();
  fd.append("sample", btn.dataset.sample);
  send(fd);
}));

show("empty");