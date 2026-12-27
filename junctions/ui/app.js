const AUTO_MODEL = "junctions/auto";

const state = {
  models: [],
  storage: { ssd_mounted: false, hdd_mounted: false },
  selected: AUTO_MODEL,
};

const healthPill = document.getElementById("health-pill");
const storagePill = document.getElementById("storage-pill");
const modelRows = document.getElementById("model-rows");
const modelCount = document.getElementById("model-count");
const notice = document.getElementById("notice");
const chatModel = document.getElementById("chat-model");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const chatSend = document.getElementById("chat-send");
const transcript = document.getElementById("transcript");

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function showNotice(message, isError = false) {
  if (!message) {
    notice.hidden = true;
    notice.textContent = "";
    notice.classList.remove("error");
    return;
  }
  notice.hidden = false;
  notice.textContent = message;
  notice.classList.toggle("error", isError);
}

async function readError(response) {
  try {
    const payload = await response.json();
    return payload?.error?.message || payload?.detail || response.statusText;
  } catch (_err) {
    return response.statusText;
  }
}

function cell(label) {
  const td = document.createElement("td");
  td.dataset.label = label;
  return td;
}

function badge(text, kind) {
  const span = document.createElement("span");
  span.className = `badge ${kind || ""}`.trim();
  span.textContent = text;
  return span;
}

function residencyKind(model) {
  if (model.awake || model.residency === "awake") return "awake";
  if (model.sleeping || model.residency === "sleeping") return "sleep";
  if (model.residency === "promoting") return "warn";
  return "disk";
}

function actionButton(label, className, onClick, disabled = false) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = className;
  button.textContent = label;
  button.disabled = disabled;
  button.addEventListener("click", onClick);
  return button;
}

function renderModels() {
  modelRows.replaceChildren();
  modelCount.textContent = `${state.models.length} model${state.models.length === 1 ? "" : "s"}`;
  if (!state.models.length) {
    const row = document.createElement("tr");
    row.className = "empty";
    const empty = document.createElement("td");
    empty.colSpan = 7;
    empty.textContent = "No catalog models. Scan SSD/HDD roots, then refresh.";
    row.append(empty);
    modelRows.append(row);
    return;
  }

  for (const model of state.models) {
    const row = document.createElement("tr");
    row.dataset.model = model.name;
    if (model.name === state.selected) row.classList.add("selected");

    const name = cell("Model");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "linkish";
    button.textContent = model.name;
    button.addEventListener("click", () => selectModel(model.name));
    name.append(button);

    const tier = cell("Tier");
    tier.append(badge(model.tier, model.tier === "in_use" ? "awake" : ""));

    const residency = cell("Residency");
    residency.append(badge(model.residency, residencyKind(model)));

    const storage = cell("Storage");
    storage.append(badge(model.storage, model.storage === "hdd" ? "warn" : "disk"));

    const pin = cell("Pin");
    pin.append(badge(model.pin || "none", model.pin === "hdd" ? "warn" : model.pin === "ssd" ? "disk" : ""));

    const size = cell("Size");
    size.textContent = formatBytes(model.size_bytes);

    const actions = cell("Actions");
    actions.className = "actions";
    const resident = model.awake || model.sleeping || model.residency === "awake" || model.residency === "sleeping";
    actions.append(
      actionButton("Load", "secondary", () => runAdmin("/admin/load", { model: model.name }, `Loaded ${model.name}`), resident && model.awake),
      actionButton("Unload", "ghost", () => runAdmin("/admin/unload", { model: model.name }, `Unloaded ${model.name}`), !resident),
      actionButton("Pin SSD", "secondary", () => runAdmin("/admin/pin", { model: model.name, pin: "ssd" }, `Pinned ${model.name} to SSD`), model.pin === "ssd"),
      actionButton(
        "Move to HDD",
        "ghost",
        () => runAdmin("/admin/pin", { model: model.name, pin: "hdd" }, `Requested HDD move for ${model.name}`),
        model.pin === "hdd" && model.storage === "hdd",
      ),
    );
    if (model.pin) {
      actions.append(
        actionButton("Clear pin", "ghost", () => runAdmin("/admin/pin", { model: model.name, pin: null }, `Cleared pin on ${model.name}`)),
      );
    }

    row.append(name, tier, residency, storage, pin, size, actions);
    modelRows.append(row);
  }
}

function renderChatModels() {
  const previous = chatModel.value || state.selected || AUTO_MODEL;
  chatModel.replaceChildren();
  const auto = document.createElement("option");
  auto.value = AUTO_MODEL;
  auto.textContent = "Auto-route (junctions/auto)";
  chatModel.append(auto);
  for (const model of state.models) {
    const option = document.createElement("option");
    option.value = model.name;
    option.textContent = model.name;
    chatModel.append(option);
  }
  if (previous === AUTO_MODEL || state.models.some((model) => model.name === previous)) {
    chatModel.value = previous;
  } else {
    chatModel.value = AUTO_MODEL;
  }
}

function selectModel(name) {
  state.selected = name;
  chatModel.value = name;
  renderModels();
}

function renderStorage() {
  const ssd = state.storage.ssd_mounted ? "SSD mounted" : "SSD missing";
  const hdd = state.storage.hdd_mounted ? "HDD mounted" : "HDD absent";
  storagePill.textContent = `${ssd} · ${hdd}`;
}

async function refreshHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error(await readError(response));
    const payload = await response.json();
    healthPill.textContent = `API ok · ${payload.models} cataloged · ${payload.workers} workers`;
    healthPill.className = "pill ok";
  } catch (err) {
    healthPill.textContent = `API unavailable: ${err.message}`;
    healthPill.className = "pill bad";
  }
}

async function refreshModels() {
  const response = await fetch("/admin/models");
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  const payload = await response.json();
  state.models = payload.data || [];
  state.storage = payload.storage || state.storage;
  if (
    state.selected &&
    state.selected !== AUTO_MODEL &&
    !state.models.some((model) => model.name === state.selected)
  ) {
    state.selected = AUTO_MODEL;
  }
  renderStorage();
  renderModels();
  renderChatModels();
}

async function refreshAll() {
  await refreshHealth();
  try {
    await refreshModels();
  } catch (err) {
    showNotice(`Could not load catalog: ${err.message}`, true);
  }
}

async function runAdmin(path, body, okMessage) {
  showNotice("");
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error(await readError(response));
    showNotice(okMessage);
    await refreshAll();
  } catch (err) {
    showNotice(err.message, true);
  }
}

function appendTurn(role, text) {
  const item = document.createElement("li");
  item.className = role;
  const label = document.createElement("strong");
  label.textContent = role === "user" ? "You" : "Model";
  const body = document.createElement("p");
  body.textContent = text;
  item.append(label, body);
  transcript.append(item);
  item.scrollIntoView({ block: "nearest" });
  return body;
}

async function sendChat(event) {
  event.preventDefault();
  const model = chatModel.value;
  const content = chatInput.value.trim();
  if (!model || !content) return;

  chatSend.disabled = true;
  showNotice(model === AUTO_MODEL ? "Routing with junctions/auto…" : `Sending to ${model}…`);
  appendTurn("user", content);
  const reply = appendTurn("assistant", "…");
  chatInput.value = "";

  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content }],
      }),
    });
    if (!response.ok) throw new Error(await readError(response));
    const payload = await response.json();
    const text = payload?.choices?.[0]?.message?.content;
    const served = response.headers.get("x-junctions-selected-model") || model;
    reply.textContent = text || "(empty reply)";
    showNotice(model === AUTO_MODEL ? `Auto-routed to ${served}` : `Replied from ${model}`);
    await refreshAll();
  } catch (err) {
    reply.textContent = `Error: ${err.message}`;
    showNotice(err.message, true);
  } finally {
    chatSend.disabled = false;
  }
}

document.getElementById("refresh-btn").addEventListener("click", () => {
  showNotice("");
  refreshAll();
});
document.getElementById("chat-clear").addEventListener("click", () => {
  transcript.replaceChildren();
});
chatModel.addEventListener("change", () => selectModel(chatModel.value));
chatForm.addEventListener("submit", sendChat);

refreshAll();
setInterval(refreshAll, 4000);
