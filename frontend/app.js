const fileInput = document.querySelector("#file");
const form = document.querySelector("#upload-form");
const submit = document.querySelector("#submit");
const clearButton = document.querySelector("#clear");
const drop = document.querySelector("#drop");
const dropTitle = document.querySelector("#drop-title");
const statusLine = document.querySelector("#status");
const result = document.querySelector("#result");
const stage = document.querySelector("#stage");
const original = document.querySelector("#original");
const preview = document.querySelector("#preview");
const modelLine = document.querySelector("#model-line");
const cards = document.querySelector("#cards");
const query = document.querySelector("#query");
const accountName = document.querySelector("#account-name");
const logoutButton = document.querySelector("#logout-button");

let remedies = [];
let objectUrl = "";
let currentUser = null;

async function readApiError(response) {
  try {
    const payload = await response.json();
    return payload.detail || "The request could not be completed.";
  } catch {
    return "The request could not be completed.";
  }
}

function updateAccountControls() {
  if (currentUser) {
    accountName.textContent = currentUser.name;
    logoutButton.hidden = false;
  } else {
    accountName.textContent = "";
    logoutButton.hidden = true;
  }
}

async function ensureSignedIn() {
  try {
    const response = await fetch("/api/auth/me");
    if (!response.ok) {
      location.href = "/auth.html";
      return false;
    } else {
      const payload = await response.json();
      currentUser = payload.user;
    }
  } catch {
    location.href = "/auth.html";
    return false;
  }
  updateAccountControls();
  return true;
}

function showView(name) {
  document.querySelectorAll(".view").forEach((view) => {
    view.hidden = view.id !== name;
  });
  document.querySelectorAll("[data-nav]").forEach((link) => {
    link.classList.toggle("active", link.dataset.nav === name);
  });
}

function currentView() {
  if (location.hash === "#guide") return "guide";
  return "diagnose";
}

async function loadModel() {
  try {
    const response = await fetch("/api/model");
    if (!response.ok) {
      modelLine.textContent =
        "No trained model is loaded yet. From the project folder run virtual_env/bin/python -m backend.train, then restart the server.";
      return;
    }
    const meta = await response.json();
    const accuracy =
      meta.val_accuracy != null ? ` Validation accuracy ${Math.round(meta.val_accuracy * 100)}%.` : "";
    modelLine.textContent = `Model ready: ${meta.classes.length} classes from the ${meta.variant} photos.${accuracy}`;
  } catch {
    modelLine.textContent = "The API is not reachable. Start it with virtual_env/bin/uvicorn backend.main:app --port 8000.";
  }
}

async function loadRemedies() {
  const response = await fetch("/api/remedies");
  const payload = await response.json();
  remedies = payload.remedies;
  renderCards();
}

function renderCards() {
  const needle = query.value.trim().toLowerCase();
  const visible = remedies.filter((item) => {
    const haystack = `${item.plant} ${item.condition} ${item.summary}`.toLowerCase();
    return haystack.includes(needle);
  });
  cards.innerHTML = visible
    .map((item) => {
      const badge = item.model_can_detect
        ? '<span class="pill on">In this model</span>'
        : '<span class="pill">Guide only</span>';
      const kind = item.healthy
        ? '<span class="pill on">Healthy</span>'
        : '<span class="pill bad">Disease</span>';
      const steps = item.steps.map((step) => `<li>${escapeHtml(step)}</li>`).join("");
      return `<article class="card">
        <div>${kind} ${badge}</div>
        <h2>${escapeHtml(item.plant)}</h2>
        <p class="eyebrow">${escapeHtml(item.condition)}</p>
        <p>${escapeHtml(item.summary)}</p>
        <ol>${steps}</ol>
      </article>`;
    })
    .join("");
  if (!visible.length) {
    cards.innerHTML = "<p>No matching notes.</p>";
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function setFile(file) {
  if (!file) return;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  original.src = objectUrl;
  preview.removeAttribute("src");
  stage.hidden = false;
  result.hidden = true;
  dropTitle.textContent = file.name;
  submit.disabled = false;
  clearButton.hidden = false;
  statusLine.textContent = "";
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));

["dragover", "dragenter"].forEach((eventName) => {
  drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.add("hot");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.remove("hot");
  });
});

drop.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  setFile(file);
});

clearButton.addEventListener("click", () => {
  fileInput.value = "";
  submit.disabled = true;
  clearButton.hidden = true;
  stage.hidden = true;
  result.hidden = true;
  dropTitle.textContent = "Drop a leaf photo, or click to choose one";
  statusLine.textContent = "";
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  submit.disabled = true;
  statusLine.textContent = "Reading the leaf…";
  result.hidden = true;
  try {
    const body = new FormData();
    body.append("file", file);
    const response = await fetch("/api/predict", { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) {
      statusLine.textContent = payload.detail || "The server could not read that image.";
      return;
    }
    paintResult(payload);
    statusLine.textContent = "";
  } catch {
    statusLine.textContent = "Could not reach the API.";
  } finally {
    submit.disabled = false;
  }
});

logoutButton.addEventListener("click", async () => {
  try {
    await fetch("/api/auth/logout", { method: "POST" });
  } finally {
    currentUser = null;
    updateAccountControls();
    location.href = "/auth.html";
  }
});

function paintSeverity(severity) {
  const panel = document.querySelector("#severity");
  if (!severity) {
    panel.hidden = true;
    return;
  }
  const level = severity.level || "Unknown";
  const scope = document.querySelector("#severity-level");
  scope.textContent = level;
  panel.className = `severity sev-${level.toLowerCase()}`;
  const fill = document.querySelector("#severity-fill");
  fill.style.width = `${Math.round((severity.score || 0) * 100)}%`;
  document.querySelector("#severity-detail").textContent = severity.detail || "";
  panel.hidden = false;
}

function paintResult(payload) {
  preview.src = payload.preview;
  const stepsHeading = document.querySelector("#steps-heading");
  const steps = document.querySelector("#result-steps");
  const prevention = document.querySelector("#result-prevention");
  const alternatives = document.querySelector("#alternatives");
  const quality = document.querySelector("#result-quality");
  const qualityLabel = payload.blur_quality || "Unknown";
  quality.textContent = `Image quality: ${qualityLabel} (score ${Math.round(payload.blur_score || 0)}, threshold ${Math.round(payload.blur_threshold || 0)})`;
  quality.className = `quality quality-${qualityLabel.toLowerCase()}`;
  if (payload.is_leaf === false) {
    const reason = payload.rejected_reason || "non_leaf";
    document.querySelector("#result-kicker").textContent = "Not a leaf";
    document.querySelector("#result-title").textContent = "No disease called";
    paintSeverity(null);
    const confidence = document.querySelector("#result-confidence");
    confidence.className = "confidence warn";
    if (reason === "blurry") {
      document.querySelector("#result-kicker").textContent = "Image quality";
      document.querySelector("#result-title").textContent = "Photo is too blurry";
      confidence.textContent = "Retake with better focus for reliable diagnosis.";
    } else {
      confidence.textContent = `Leaf check ${Math.round((payload.leaf_confidence || 0) * 100)}%`;
    }
    document.querySelector("#result-summary").textContent = payload.message;
    document.querySelector("#result-pathogen").textContent = "";
    stepsHeading.hidden = true;
    steps.innerHTML = "";
    steps.hidden = true;
    prevention.textContent = "";
    alternatives.innerHTML = "";
    result.hidden = false;
    return;
  }
  stepsHeading.hidden = false;
  steps.hidden = false;
  document.querySelector("#result-kicker").textContent = payload.plant;
  document.querySelector("#result-title").textContent = payload.condition;
  paintSeverity(payload.severity);
  const confidence = document.querySelector("#result-confidence");
  const percent = Math.round(payload.confidence * 100);
  confidence.className = payload.uncertain ? "confidence warn" : "confidence ok";
  confidence.textContent = payload.uncertain
    ? `${percent}% match — low confidence, compare the other possibilities below.`
    : `${percent}% match`;
  document.querySelector("#result-summary").textContent = payload.summary;
  document.querySelector("#result-pathogen").textContent = payload.pathogen
    ? `Organism: ${payload.pathogen}`
    : "";
  document.querySelector("#steps-heading").textContent = payload.healthy ? "Keep it this way" : "Treatment";
  document.querySelector("#result-steps").innerHTML = payload.steps
    .map((step) => `<li>${escapeHtml(step)}</li>`)
    .join("");
  document.querySelector("#result-prevention").textContent = payload.prevention;
  if (payload.alternatives?.length) {
    const bits = payload.alternatives.map(
      (item) => `${escapeHtml(item.plant)} — ${escapeHtml(item.condition)} (${Math.round(item.confidence * 100)}%)`,
    );
    alternatives.innerHTML = `<p class="alt">Also considered: ${bits.join("; ")}</p>`;
  } else {
    alternatives.innerHTML = "";
  }
  result.hidden = false;
}

window.addEventListener("hashchange", () => showView(currentView()));
query.addEventListener("input", renderCards);

async function initialize() {
  const signedIn = await ensureSignedIn();
  if (!signedIn) return;
  showView(currentView());
  await Promise.all([loadModel(), loadRemedies()]);
}

initialize();
