const $ = (id) => document.getElementById(id);

const collectionInput = $("collection");
const messagesEl = $("messages");
const askForm = $("ask-form");
const questionInput = $("question");
const uploadBtn = $("upload-btn");
const uploadStatus = $("upload-status");
const infoBtn = $("info-btn");
const infoBox = $("collection-info");
const resetBtn = $("reset-btn");
const statePill = $("state-pill");
const sessionLabel = $("session-label");

const SESSION_KEY = "tutor_session_id";
let sessionId = localStorage.getItem(SESSION_KEY) || null;

const STATE_LABELS = { confused: "困惑", frustrated: "挫败", curious: "好奇", neutral: "中性" };

function currentCollection() {
  return collectionInput.value.trim() || undefined;
}

function setStatus(text, type) {
  uploadStatus.textContent = text;
  uploadStatus.className = `status ${type || ""}`;
}

function updateSessionLabel() {
  sessionLabel.textContent = sessionId ? `会话 ${sessionId.slice(0, 8)}` : "新会话";
}

function updateStatePill(state) {
  if (!state) {
    statePill.className = "state-pill neutral";
    statePill.textContent = "学习状态：等待提问";
    return;
  }
  const score = `困惑度 ${Number(state.confusion_score || 0).toFixed(2)}`;
  statePill.className = `state-pill ${state.label}`;
  statePill.textContent = `学习状态：${state.label_zh || STATE_LABELS[state.label] || state.label} · ${score} · 策略：${state.strategy_zh || ""}`;
}

function addMessage(role, text) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.textContent = text;
  messagesEl.appendChild(el);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return el;
}

function renderAnswer(data, askedQuestion) {
  const el = document.createElement("div");
  el.className = "msg bot";

  const answer = document.createElement("div");
  answer.textContent = data.answer || "（空回答）";
  el.appendChild(answer);

  const state = data.learner_state;
  const meta = document.createElement("div");
  meta.className = "meta";
  let metaText = `置信度 ${data.confidence ?? 0}`;
  if (state) {
    const signals = Array.isArray(state.signals) && state.signals.length
      ? ` · 线索：${state.signals.slice(0, 3).join("、")}`
      : "";
    metaText += ` ｜ 状态：${state.label_zh}（${state.source}）｜ 策略：${state.strategy_zh}${signals}`;
  }
  meta.textContent = metaText;
  el.appendChild(meta);

  if (data.retrieval_query && data.retrieval_query !== askedQuestion) {
    const rq = document.createElement("div");
    rq.className = "retrieval-query";
    rq.textContent = `检索改写：${data.retrieval_query}`;
    el.appendChild(rq);
  }

  if (Array.isArray(data.sources) && data.sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources";
    const summary = document.createElement("summary");
    summary.textContent = `参考来源（${data.sources.length}）`;
    details.appendChild(summary);

    data.sources.forEach((src, idx) => {
      const item = document.createElement("div");
      item.className = "source-item";
      const title = document.createElement("div");
      title.className = "source-title";
      const loc = src.page ? `第 ${src.page} 页` : `片段 ${src.chunk_index}`;
      title.textContent = `[${idx + 1}] ${src.source} · ${loc} · score=${src.score}`;
      const snippet = document.createElement("div");
      snippet.textContent = src.snippet || "";
      item.appendChild(title);
      item.appendChild(snippet);
      details.appendChild(item);
    });
    el.appendChild(details);
  }

  messagesEl.appendChild(el);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

async function readJson(resp) {
  let data;
  try {
    data = await resp.json();
  } catch (err) {
    throw new Error(`服务返回异常（HTTP ${resp.status}）`);
  }
  if (!resp.ok) {
    const message = data && data.error && data.error.message;
    throw new Error(message || `请求失败（HTTP ${resp.status}）`);
  }
  return data;
}

// ---------- 上传文档 ----------
uploadBtn.addEventListener("click", async () => {
  const file = $("file").files[0];
  if (!file) {
    setStatus("请先选择一个文档", "error");
    return;
  }
  const form = new FormData();
  form.append("file", file);
  form.append("collection_name", currentCollection() || "knowledge_base");

  uploadBtn.disabled = true;
  setStatus("上传并向量化中，请稍候...", "info");
  try {
    const data = await readJson(await fetch("/api/knowledge/documents", { method: "POST", body: form }));
    if (data.skipped) {
      setStatus(`已跳过：${data.reason}`, "info");
    } else {
      setStatus(`入库成功：${data.source}，共 ${data.chunks} 个片段，当前集合 ${data.row_count} 条`, "ok");
    }
  } catch (err) {
    setStatus(`上传失败：${err.message}`, "error");
  } finally {
    uploadBtn.disabled = false;
  }
});

// ---------- 提问 ----------
askForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  questionInput.value = "";
  addMessage("user", question);
  const pending = addMessage("bot", "正在识别学习状态、检索知识库并生成回答...");

  const payload = { message: question, collection_name: currentCollection() };
  if (sessionId) payload.session_id = sessionId;

  try {
    const data = await readJson(
      await fetch("/api/chat/messages", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
    );
    if (data.session_id) {
      sessionId = data.session_id;
      localStorage.setItem(SESSION_KEY, sessionId);
      updateSessionLabel();
    }
    updateStatePill(data.learner_state);
    pending.remove();
    renderAnswer(data, question);
  } catch (err) {
    pending.className = "msg error";
    pending.textContent = `出错了：${err.message}`;
  }
});

// ---------- 新会话 ----------
resetBtn.addEventListener("click", async () => {
  if (sessionId) {
    try {
      await fetch(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, {
        method: "DELETE",
      });
    } catch (err) {
      // 重置失败也不阻塞本地清理
    }
  }
  sessionId = null;
  localStorage.removeItem(SESSION_KEY);
  updateSessionLabel();
  updateStatePill(null);
  messagesEl.innerHTML = "";
  addMessage("bot", "已开始新的对话。请上传或选择学习资料后提问；如果没听懂，可以直接说“还是没懂”。");
});

// ---------- 集合信息 ----------
infoBtn.addEventListener("click", async () => {
  const collection = currentCollection() || "knowledge_base";
  try {
    const data = await readJson(
      await fetch(`/api/knowledge/collections/${encodeURIComponent(collection)}`)
    );
    infoBox.textContent =
      `集合：${data.collection}\n向量数：${data.row_count}\n文档：${data.sources.join("、") || "（空）"}\n` +
      `度量：${data.similarity_metric} · 模型：${data.embedding_model}（${data.embedding_dim} 维）`;
    infoBox.classList.remove("hidden");
  } catch (err) {
    infoBox.textContent = `获取失败：${err.message}`;
    infoBox.classList.remove("hidden");
  }
});

updateSessionLabel();
