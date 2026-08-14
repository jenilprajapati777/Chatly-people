let sessionId = null;
let selectedPerson = null;
let userPerson = null;
let people = [];
let chatHistory = [];
let ws = null;

const DEFAULT_SETTINGS = {
  epochs: 3,
  context_size: 12,
  max_length: 512,
  learning_rate: 0.0002,
  batch_size: 1,
  gradient_accumulation_steps: 4,
  lora_r: 8,
  lora_alpha: 16,
  lora_dropout: 0.05
};

const $ = id => document.getElementById(id);

function show(id) {
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === id));

  const map = {uploadView:1, selectView:2, trainView:3, chatView:4};
  const current = map[id] || 1;

  document.querySelectorAll(".step").forEach(el => {
    const n = Number(el.dataset.step);
    el.classList.toggle("active", n === current);
    el.classList.toggle("done", n < current);
  });
}

// ---------- Upload ----------
const fileInput = $("fileInput");
const uploadBtn = $("uploadBtn");
const fileName = $("fileName");

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  uploadBtn.disabled = !file;
  if (!file) {
    fileName.textContent = "";
    fileName.classList.add("hidden");
    return;
  }
  fileName.textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
  fileName.classList.remove("hidden");
});

$("dropzone").addEventListener("dragover", e => {
  e.preventDefault();
  $("dropzone").classList.add("dragging");
});
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragging"));
$("dropzone").addEventListener("drop", e => {
  e.preventDefault();
  $("dropzone").classList.remove("dragging");
  const file = e.dataTransfer.files[0];
  if (!file) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  fileInput.files = dt.files;
  uploadBtn.disabled = false;
  fileName.textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
  fileName.classList.remove("hidden");
});

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) return;

  $("uploadError").classList.add("hidden");
  uploadBtn.disabled = true;
  uploadBtn.textContent = "Analyzing…";

  try {
    const form = new FormData();
    form.append("file", file);

    const res = await fetch("/api/upload", {method:"POST", body:form});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    sessionId = data.session_id;
    people = data.participants;
    selectedPerson = null;
    userPerson = null;
    chatHistory = [];

    $("chatStats").textContent =
      `${data.message_count.toLocaleString()} messages detected · ${people.length} participants`;

    const container = $("participants");
    container.innerHTML = "";

    people.forEach(person => {
      const el = document.createElement("button");
      el.type = "button";
      el.className = "choice";
      el.innerHTML = `<span class="radio"></span><span>${escapeHtml(person)}</span>`;

      el.addEventListener("click", () => {
        document.querySelectorAll(".choice").forEach(x => x.classList.remove("selected"));
        el.classList.add("selected");

        selectedPerson = person;
        userPerson = people.find(p => p !== selectedPerson) || null;

        $("trainSettingsPerson").textContent = selectedPerson;
        $("trainBtn").disabled = false;
      });

      container.appendChild(el);
    });

    show("selectView");
  } catch (e) {
    $("uploadError").textContent = e.message;
    $("uploadError").classList.remove("hidden");
    uploadBtn.disabled = false;
  } finally {
    uploadBtn.textContent = "Analyze conversation";
  }
});

// ---------- Settings ----------
function getSettings() {
  return {
    epochs: Number($("epochsInput").value),
    context_size: Number($("contextInput").value),
    max_length: Number($("maxLengthInput").value),
    learning_rate: Number($("learningRateInput").value),
    batch_size: Number($("batchSizeInput").value),
    gradient_accumulation_steps: Number($("gradAccumInput").value),
    lora_r: Number($("loraRInput").value),
    lora_alpha: Number($("loraAlphaInput").value),
    lora_dropout: Number($("loraDropoutInput").value)
  };
}

function setSettings(s) {
  $("epochsInput").value = s.epochs;
  $("contextInput").value = s.context_size;
  $("maxLengthInput").value = s.max_length;
  $("learningRateInput").value = s.learning_rate;
  $("batchSizeInput").value = s.batch_size;
  $("gradAccumInput").value = s.gradient_accumulation_steps;
  $("loraRInput").value = s.lora_r;
  $("loraAlphaInput").value = s.lora_alpha;
  $("loraDropoutInput").value = s.lora_dropout;
}

function validateSettings() {
  const s = getSettings();
  if (!Number.isInteger(s.epochs) || s.epochs < 1 || s.epochs > 100) throw new Error("Epochs must be 1–100.");
  if (!Number.isInteger(s.context_size) || s.context_size < 1 || s.context_size > 100) throw new Error("Context size must be 1–100.");
  if (!Number.isInteger(s.max_length) || s.max_length < 64 || s.max_length > 4096) throw new Error("Max sequence length must be 64–4096.");
  if (!(s.learning_rate > 0) || s.learning_rate > 1) throw new Error("Learning rate must be greater than 0.");
  if (!Number.isInteger(s.batch_size) || s.batch_size < 1 || s.batch_size > 32) throw new Error("Batch size must be 1–32.");
  if (!Number.isInteger(s.gradient_accumulation_steps) || s.gradient_accumulation_steps < 1 || s.gradient_accumulation_steps > 64) throw new Error("Gradient accumulation must be 1–64.");
  if (!Number.isInteger(s.lora_r) || s.lora_r < 1 || s.lora_r > 128) throw new Error("LoRA rank must be 1–128.");
  if (!Number.isInteger(s.lora_alpha) || s.lora_alpha < 1 || s.lora_alpha > 256) throw new Error("LoRA alpha must be 1–256.");
  if (!(s.lora_dropout >= 0) || s.lora_dropout >= 1) throw new Error("LoRA dropout must be 0–0.99.");
  return s;
}

function preset(id, values) {
  setSettings({...DEFAULT_SETTINGS, ...values});
  document.querySelectorAll(".preset").forEach(x => x.classList.remove("active"));
  $(id).classList.add("active");
}
$("presetQuick").onclick = () => preset("presetQuick", {epochs:2, context_size:8});
$("presetBalanced").onclick = () => preset("presetBalanced", {});
$("presetDeep").onclick = () => preset("presetDeep", {epochs:5, context_size:20, max_length:1024, gradient_accumulation_steps:8});
$("resetSettingsBtn").onclick = () => preset("presetBalanced", {});

// ---------- Training ----------
$("trainBtn").addEventListener("click", async () => {
  if (!sessionId || !selectedPerson) return;

  let settings;
  try {
    settings = validateSettings();
    $("settingsError").classList.add("hidden");
  } catch (e) {
    $("settingsError").textContent = e.message;
    $("settingsError").classList.remove("hidden");
    return;
  }

  $("trainBtn").disabled = true;
  $("trainLog").textContent = "";
  $("progressBar").style.width = "0%";
  $("progressPercent").textContent = "0%";
  $("lossText").textContent = "Loss —";
  $("trainingSummary").textContent =
    `${settings.epochs} epochs · ${settings.context_size} context messages · ${settings.max_length} max tokens · LR ${settings.learning_rate}`;

  show("trainView");
  connectProgress();

  try {
    // IMPORTANT: send settings to backend.
    const res = await fetch(`/api/train/${sessionId}`, {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({
        person: selectedPerson,
        settings: settings
      })
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Training failed to start");

    appendLog(`[${new Date().toLocaleTimeString()}] Configuration accepted by backend.`);
    appendLog(`Epochs=${settings.epochs}, Context=${settings.context_size}, MaxLength=${settings.max_length}, LR=${settings.learning_rate}`);
  } catch (e) {
    appendLog(`[ERROR] ${e.message}`);
    $("trainStatus").textContent = "Training could not start.";
    $("trainBtn").disabled = false;
  }
});

function connectProgress() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${protocol}://${location.host}/ws/${sessionId}`);

  ws.onopen = () => ws.send("ready");

  ws.onmessage = ev => {
    const d = JSON.parse(ev.data);

    $("trainStatus").textContent = d.message || d.status;

    if (d.percent !== undefined) {
      const p = Math.max(0, Math.min(100, Number(d.percent)));
      $("progressBar").style.width = `${p}%`;
      $("progressPercent").textContent = `${Math.round(p)}%`;
    }
    if (d.loss !== undefined) {
      $("lossText").textContent = `Loss ${Number(d.loss).toFixed(4)}`;
    }

    let log = `[${new Date().toLocaleTimeString()}] ${d.message}`;
    if (d.epoch !== undefined) log += ` · epoch ${d.epoch}`;
    if (d.step !== undefined) log += ` · step ${d.step}`;
    if (d.loss !== undefined) log += ` · loss ${Number(d.loss).toFixed(4)}`;
    appendLog(log);

    if (d.status === "ready") {
      setTimeout(() => {
        $("chatTitle").textContent = `${selectedPerson}-style Chat`;
        $("chatAvatar").textContent = selectedPerson.slice(0,2).toUpperCase();
        $("messages").innerHTML = `<div class="bubble ai">Model ready. Say something.</div>`;
        chatHistory = [];
        show("chatView");
      }, 600);
    }

    if (d.status === "error") {
      $("trainStatus").textContent = "Training failed.";
      $("trainBtn").disabled = false;
    }
  };

  ws.onerror = () => appendLog("[ERROR] Training WebSocket connection error.");
}

function appendLog(text) {
  const el = $("trainLog");
  el.textContent += text + "\n";
  el.scrollTop = el.scrollHeight;
}

// ---------- Chat ----------
$("sendBtn").addEventListener("click", sendMessage);
$("messageInput").addEventListener("keydown", e => {
  if (e.key === "Enter") {
    e.preventDefault();
    sendMessage();
  }
});

async function sendMessage() {
  const input = $("messageInput");
  const text = input.value.trim();
  if (!text) return;

  addBubble(text, "me");
  input.value = "";

  chatHistory.push({sender:userPerson, message:text});
  const contextLimit = getSettings().context_size;
  if (chatHistory.length > contextLimit) chatHistory = chatHistory.slice(-contextLimit);

  const typing = addBubble("typing…", "ai");
  typing.classList.add("typing");
  $("sendBtn").disabled = true;

  try {
    const res = await fetch(`/api/predict/${sessionId}`, {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify({message:text, history:chatHistory})
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");

    typing.remove();

    const reply = data.replies?.[0] || "…";
    addBubble(reply, "ai");
    chatHistory.push({sender:selectedPerson, message:reply});

    if (chatHistory.length > contextLimit) chatHistory = chatHistory.slice(-contextLimit);
  } catch (e) {
    typing.remove();
    addBubble("Error: " + e.message, "ai");
  } finally {
    $("sendBtn").disabled = false;
    input.focus();
  }
}

function addBubble(text, who) {
  const el = document.createElement("div");
  el.className = `bubble ${who}`;
  el.textContent = text;
  $("messages").appendChild(el);
  $("messages").scrollTop = $("messages").scrollHeight;
  return el;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>'"]/g, c => ({
    "&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"
  }[c]));
}
