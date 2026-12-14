(() => {
  const STORAGE_KEY = "cloud_notebooks_chats_v1";

  const state = {
    chats: [],
    currentChatId: null,
    status: { state: "stopped" },
    abortController: null,
  };

  const els = {
    sidebar: document.getElementById("sidebar"),
    sidebarToggle: document.getElementById("sidebar-toggle-btn"),
    sidebarClose: document.getElementById("sidebar-close-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    clearChatBtn: document.getElementById("clear-chat-btn"),
    chatList: document.getElementById("chat-list"),
    messages: document.getElementById("messages"),
    chatForm: document.getElementById("chat-form"),
    promptInput: document.getElementById("prompt-input"),
    tempInput: document.getElementById("temp-input"),
    sendBtn: document.getElementById("send-btn"),
    stopBtn: document.getElementById("stop-btn"),
    activePill: document.getElementById("active-provider-pill"),
    providerCards: document.getElementById("provider-cards"),
    providerAlert: document.getElementById("provider-alert"),
    refreshStatusBtn: document.getElementById("refresh-status-btn"),
    quotaSummary: document.getElementById("quota-summary"),
    settingsOpen: document.getElementById("settings-open-btn"),
    settingsModal: document.getElementById("settings-modal"),
    settingsClose: document.getElementById("settings-close-btn"),
    settingsForm: document.getElementById("settings-form"),
    settingsFeedback: document.getElementById("settings-feedback"),
    dashboardOpen: document.getElementById("dashboard-open-btn"),
    dashboardClose: document.getElementById("dashboard-close-btn"),
    dashboardModal: document.getElementById("dashboard-modal"),
    dashboardContent: document.getElementById("dashboard-content"),
  };

  if (window.marked) {
    marked.setOptions({ gfm: true, breaks: true });
  }

  // Protect LaTeX math from being mangled by Marked (underscores, \\, etc.)
  function renderMarkdownWithLatex(rawText) {
    const mathTokens = [];
    const codeTokens = [];

    // 1. Temporarily mask fenced code blocks and inline code spans
    let text = rawText.replace(/```[\s\S]*?```|`[^`\n]+`/g, (m) => {
      const id = `@@CODE_TOKEN_${codeTokens.length}@@`;
      codeTokens.push(m);
      return id;
    });

    // 2. Mask display math ($$...$$, \[...\]) and inline math (\(...\), $...$)
    const mathRegex = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\s)([^\n$]*?\S)(?<!\\)\$/g;
    text = text.replace(mathRegex, (m) => {
      const id = `@@MATH_TOKEN_${mathTokens.length}@@`;
      mathTokens.push(m);
      return id;
    });

    // 3. Restore code tokens before Markdown parsing
    text = text.replace(/@@CODE_TOKEN_(\d+)@@/g, (_, idx) => codeTokens[Number(idx)]);

    // 4. Parse Markdown -> sanitize HTML
    let html = window.marked ? marked.parse(text) : escapeHtml(text);

    // 5. Restore math tokens safely (escaped as text so DOMPurify won't drop < or > inside math)
    html = html.replace(/@@MATH_TOKEN_(\d+)@@/g, (_, idx) => escapeHtml(mathTokens[Number(idx)]));

    if (window.DOMPurify) {
      html = DOMPurify.sanitize(html);
    }

    const container = document.createElement("div");
    container.className = "markdown-body";
    container.innerHTML = html;

    // 6. Enhance GitHub-style alert callout boxes: > [!NOTE], [!TIP], [!IMPORTANT], [!WARNING], [!CAUTION]
    container.querySelectorAll("blockquote").forEach((bq) => {
      const firstP = bq.querySelector("p");
      if (!firstP) return;
      const match = firstP.innerHTML.match(/^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(?:<br\s*\/?>)?/i);
      if (!match) return;
      const kind = match[1].toLowerCase();
      firstP.innerHTML = firstP.innerHTML.slice(match[0].length);
      if (!firstP.textContent.trim() && !firstP.children.length) {
        firstP.remove();
      }
      const box = document.createElement("div");
      box.className = `callout-box callout-${kind}`;
      const title = document.createElement("div");
      title.className = "callout-title";
      const icons = { note: "ℹ", tip: "💡", important: "❗", warning: "⚠", caution: "🛑" };
      title.textContent = `${icons[kind] || "•"} ${kind.toUpperCase()}`;
      box.appendChild(title);
      while (bq.firstChild) box.appendChild(bq.firstChild);
      bq.replaceWith(box);
    });

    // 7. Wrap tables for clean horizontal scrolling
    container.querySelectorAll("table").forEach((tbl) => {
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      tbl.parentNode.insertBefore(wrap, tbl);
      wrap.appendChild(tbl);
    });

    // 8. Highlight code blocks & add Copy button header
    container.querySelectorAll("pre").forEach((pre) => {
      const code = pre.querySelector("code");
      if (!code) return;
      if (window.hljs) {
        hljs.highlightElement(code);
      }
      const langClass = [...code.classList].find((c) => c.startsWith("language-"));
      const lang = langClass ? langClass.replace("language-", "") : "code";

      const wrap = document.createElement("div");
      wrap.className = "code-block-wrap";
      const head = document.createElement("div");
      head.className = "code-block-head";
      head.innerHTML = `<span>${escapeHtml(lang)}</span>`;
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "code-copy-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => {
        navigator.clipboard.writeText(code.textContent || "");
        copyBtn.textContent = "Copied!";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
      });
      head.appendChild(copyBtn);
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(head);
      wrap.appendChild(pre);
    });

    // 9. Render LaTeX via KaTeX auto-render
    if (window.renderMathInElement) {
      renderMathInElement(container, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
        strict: false,
      });
    }

    return container;
  }

  // Split Qwen3 <think>...</think> reasoning block from visible answer
  function splitThinking(raw) {
    const openIdx = raw.indexOf("<think>");
    if (openIdx === -1) return { think: "", answer: raw, thinkingOpen: false };
    const closeIdx = raw.indexOf("</think>", openIdx);
    if (closeIdx === -1) {
      return {
        think: raw.slice(openIdx + 7),
        answer: raw.slice(0, openIdx),
        thinkingOpen: true,
      };
    }
    const think = raw.slice(openIdx + 7, closeIdx);
    const answer = (raw.slice(0, openIdx) + raw.slice(closeIdx + 8)).trimStart();
    return { think, answer, thinkingOpen: false };
  }

  function renderAssistantBody(targetEl, rawText) {
    targetEl.innerHTML = "";
    const { think, answer, thinkingOpen } = splitThinking(rawText);
    if (think.trim()) {
      const details = document.createElement("details");
      details.className = "think-box";
      if (thinkingOpen) details.open = true;
      const summary = document.createElement("summary");
      summary.textContent = thinkingOpen ? "Thinking..." : "Thought process";
      const body = document.createElement("div");
      body.className = "think-box-body";
      body.appendChild(renderMarkdownWithLatex(think));
      details.appendChild(summary);
      details.appendChild(body);
      targetEl.appendChild(details);
    }
    if (answer) {
      targetEl.appendChild(renderMarkdownWithLatex(answer));
    }
  }

  function escapeHtml(str) {
    return str.replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[ch]));
  }

  // Chat persistence
  function loadChats() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      state.chats = Array.isArray(saved) ? saved : [];
    } catch {
      state.chats = [];
    }
    if (!state.chats.length) {
      createNewChat(false);
    } else {
      state.currentChatId = state.chats[0].id;
    }
  }

  function saveChats() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.chats));
  }

  function currentChat() {
    return state.chats.find((c) => c.id === state.currentChatId) || state.chats[0];
  }

  function createNewChat(render = true) {
    const chat = {
      id: `chat_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      title: "New chat",
      messages: [],
    };
    state.chats.unshift(chat);
    state.currentChatId = chat.id;
    saveChats();
    if (render) {
      renderChatList();
      renderMessages();
    }
  }

  function renderChatList() {
    els.chatList.innerHTML = "";
    state.chats.forEach((chat) => {
      const item = document.createElement("div");
      item.className = `chat-item ${chat.id === state.currentChatId ? "active" : ""}`;
      const title = document.createElement("span");
      title.className = "chat-item-title";
      title.textContent = chat.title || "New chat";
      const del = document.createElement("button");
      del.type = "button";
      del.className = "chat-item-del";
      del.textContent = "✕";
      del.title = "Delete chat";
      del.addEventListener("click", (e) => {
        e.stopPropagation();
        state.chats = state.chats.filter((c) => c.id !== chat.id);
        if (!state.chats.length) createNewChat(false);
        else if (state.currentChatId === chat.id) state.currentChatId = state.chats[0].id;
        saveChats();
        renderChatList();
        renderMessages();
      });
      item.appendChild(title);
      item.appendChild(del);
      item.addEventListener("click", () => {
        state.currentChatId = chat.id;
        renderChatList();
        renderMessages();
      });
      els.chatList.appendChild(item);
    });
  }

  function renderMessages() {
    const chat = currentChat();
    els.messages.innerHTML = "";

    if (!chat.messages.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.innerHTML = `
        <h1>Private Qwen3-14B</h1>
          <p>Start your <strong>Kaggle GPU session</strong> in the sidebar when you're ready.</p>
        <div class="starter-grid">
          <button type="button" class="starter-btn" data-prompt="Solve $x^2 - 5x + 6 = 0$ step by step and put the final answer in a LaTeX \\boxed{} block.">Solve a quadratic with LaTeX \\boxed{}</button>
          <button type="button" class="starter-btn" data-prompt="Explain Euler's identity $e^{i\\pi} + 1 = 0$ using a Markdown table and a > [!NOTE] callout box.">Markdown table + [!NOTE] callout + math</button>
          <button type="button" class="starter-btn" data-prompt="Write a clean Python async rate limiter with token bucket and explain its time complexity.">Python code block + complexity</button>
          <button type="button" class="starter-btn" data-prompt="Explain how GPU memory affects running a language model.">Understand GPU memory</button>
        </div>
      `;
      empty.querySelectorAll(".starter-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          els.promptInput.value = btn.dataset.prompt || "";
          sendPrompt();
        });
      });
      els.messages.appendChild(empty);
      return;
    }

    chat.messages.forEach((m) => appendMessageNode(m));
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function appendMessageNode(msg) {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role}`;

    if (msg.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "msg-bubble user";
      bubble.textContent = msg.content;
      row.appendChild(bubble);
      els.messages.appendChild(row);
      return bubble;
    }

    const wrap = document.createElement("div");
    wrap.className = "msg-assistant-wrap";
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = "Q";

    const col = document.createElement("div");
    col.className = "msg-content-col";
    const body = document.createElement("div");
    renderAssistantBody(body, msg.content);

    const meta = document.createElement("div");
    meta.className = "msg-meta";
    const provLabel = document.createElement("span");
    provLabel.textContent = msg.provider ? `via ${msg.provider}` : "";
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-msg-btn";
    copyBtn.textContent = "Copy";
    copyBtn.addEventListener("click", () => {
      navigator.clipboard.writeText(msg.content);
      copyBtn.textContent = "Copied!";
      setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
    });
    meta.appendChild(copyBtn);
    meta.appendChild(provLabel);

    col.appendChild(body);
    col.appendChild(meta);
    wrap.appendChild(avatar);
    wrap.appendChild(col);
    row.appendChild(wrap);
    els.messages.appendChild(row);
    return body;
  }

  // Kaggle session and quota
  async function fetchStatus() {
    try {
      const resp = await fetch("/api/session");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.status = await resp.json();
      renderProviderPanel();
      if (!els.dashboardModal.classList.contains("hidden")) await renderDashboard();
    } catch (err) {
      showProviderAlert(`Cannot reach the local app: ${err.message}`);
    }
  }

  function showProviderAlert(msg) {
    els.providerAlert.textContent = msg || "";
    els.providerAlert.classList.toggle("hidden", !msg);
  }

  function renderProviderPanel() {
    const status = state.status;
    const provider = status.provider || status.active || "kaggle";
    const ready = status.state === "ready";
    els.activePill.textContent = `${provider} · ${(status.state || "stopped").replaceAll("_", " ").toUpperCase()}`;
    els.activePill.className = `provider-pill ${ready ? "online" : "offline"}`;
    els.providerCards.replaceChildren();
    const card = document.createElement("div");
    card.className = `provider-card ${ready ? "active" : ""}`;
    const info = document.createElement("div");
    info.className = "provider-info";
    const label = document.createElement("strong");
    label.textContent = ready ? "Ready" : (status.state || "stopped").replaceAll("_", " ");
    const detail = document.createElement("span");
    detail.className = "provider-sub";
    detail.textContent = status.detail || "Ready to start.";
    info.append(label, detail);
    if (status.session?.started_at) {
      const elapsed = Math.max(0, (Date.now() - Date.parse(status.session.started_at)) / 60000);
      if (Number.isFinite(elapsed)) {
        const elapsedLabel = document.createElement("span");
        elapsedLabel.className = "provider-sub";
        elapsedLabel.textContent = `Session elapsed: ${elapsed.toFixed(0)} min (estimate)`;
        info.appendChild(elapsedLabel);
      }
    }
    const buttons = document.createElement("div");
    buttons.className = "provider-btns";
    const button = document.createElement("button");
    button.type = "button";
    const shouldStop = ready || status.state === "starting" || status.stop_requested;
    button.className = shouldStop ? "stop-provider-btn" : "switch-btn";
    button.textContent = shouldStop ? "Stop" : (status.state === "needs_attention" || status.state === "recovering" ? "Retry" : "Start");
    button.disabled = status.state === "stopping";
    button.addEventListener("click", () => shouldStop ? sessionAction("stop") : sessionAction("start"));
    buttons.appendChild(button);
    if (status.session && !shouldStop && status.state !== "stopping") {
      const stop = document.createElement("button");
      stop.type = "button";
      stop.className = "stop-provider-btn";
      stop.textContent = "Stop";
      stop.addEventListener("click", () => sessionAction("stop"));
      buttons.appendChild(stop);
    }
    card.append(info, buttons);
    els.providerCards.appendChild(card);
    if (provider === "kaggle" && status.notebook_url) {
      const link = document.createElement("a");
      link.href = status.notebook_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "notebook-link";
      link.textContent = "Open notebook in Kaggle ↗";
      els.providerCards.appendChild(link);
    }
    if (provider === "kaggle" && status.credentials_configured && status.state !== "starting" && status.state !== "stopping") {
      const syncBtn = document.createElement("button");
      syncBtn.type = "button";
      syncBtn.className = "mini-btn";
      syncBtn.textContent = "Sync code to Kaggle";
      syncBtn.title = "Upload the latest notebook code without starting a GPU queue";
      syncBtn.addEventListener("click", async () => {
        syncBtn.disabled = true;
        syncBtn.textContent = "Syncing...";
        try {
          const resp = await fetch("/api/notebook/sync", { method: "POST" });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
          showProviderAlert("Notebook synced to Kaggle. Click Save & Run All in Kaggle, then Start here.");
        } catch (err) {
          showProviderAlert(err.message);
        } finally {
          syncBtn.disabled = false;
          syncBtn.textContent = "Sync code to Kaggle";
        }
      });
      els.providerCards.appendChild(syncBtn);
    }
    if (status.stop_requested && status.state === "needs_attention") {
      const confirmed = document.createElement("button");
      confirmed.type = "button";
      confirmed.className = "mini-btn";
      confirmed.textContent = "I verified it stopped";
      confirmed.addEventListener("click", async () => {
        const target = status.provider === "modal" ? "Modal and confirmed that the containers are stopped"
          : "Kaggle and confirmed that the notebook is stopped";
        if (!window.confirm(`Have you checked ${target}?`)) return;
        const response = await fetch("/api/session/confirm-stopped", { method: "POST" });
        if (!response.ok) showProviderAlert("Could not record the confirmation.");
        await fetchStatus();
      });
      els.providerCards.appendChild(confirmed);
    }
    let warning = "";
    if (!status.credentials_configured) {
      warning = provider === "modal"
        ? "Add your Modal endpoint URL and API key in Session settings."
        : "Run the first-time setup in the launcher to configure Kaggle.";
    }
    else if (status.budget_warning) warning = "The local seven-day usage estimate is close to or above your budget.";
    else if (status.quota?.available && !status.quota.stale && status.quota.remaining_hours != null && status.quota.remaining_hours < 1) {
      warning = "Kaggle reports less than one hour of unreserved GPU quota in its latest snapshot.";
    }
    if (status.state === "needs_attention") warning = status.detail || warning;
    showProviderAlert(warning);
    const quota = status.quota || {};
    const local = Number(status.app_hours_7d || 0).toFixed(2);
    if (quota.available) {
      const reserved = quota.reserved_hours == null ? "unknown" : `${quota.reserved_hours.toFixed(2)} h`;
      const reset = quota.reset_at ? new Date(quota.reset_at).toLocaleString() : "unknown";
      const remaining = quota.remaining_hours == null ? "unknown" : `${quota.remaining_hours.toFixed(2)} h`;
      const checked = quota.checked_at ? new Date(quota.checked_at).toLocaleString() : "unknown";
      els.quotaSummary.textContent = `Kaggle: ${quota.used_hours.toFixed(2)} / ${quota.total_hours.toFixed(2)} h used · reserved ${reserved} · available estimate ${remaining}. Reset: ${reset}. Checked: ${checked}.${quota.stale ? " Snapshot may be stale." : ""} Local estimate (7 days): ${local} h.`;
    } else {
      els.quotaSummary.textContent = `Kaggle quota unavailable. ${quota.error || ""} Local estimate (7 days): ${local} h.`;
    }
  }

  async function sessionAction(action, overrideBudget = false) {
    try {
      const resp = await fetch(`/api/session/${action}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: action === "start" ? JSON.stringify({ override_budget: overrideBudget }) : undefined,
      });
      const result = await resp.json();
      if (!resp.ok) {
        if (action === "start" && !overrideBudget && String(result.detail).includes("budget is exhausted") &&
            window.confirm(`${result.detail}\n\nStart anyway?`)) return sessionAction("start", true);
        showProviderAlert(result.detail || `Request failed (HTTP ${resp.status})`);
        return;
      }
      await fetchStatus();
    } catch (err) { showProviderAlert(err.message); }
  }

  async function renderDashboard() {
    try {
      const response = await fetch("/api/dashboard");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      const s = data.summary;
      const fmt = (n, suffix = "") => n == null ? "—" : `${Number(n).toFixed(2)}${suffix}`;
      const startTime = Date.parse(state.status.session?.started_at || "");
      const elapsed = Number.isFinite(startTime) ? Math.max(0, (Date.now() - startTime) / 60000) : null;
      const recent = data.recent_requests.map((r) => {
        const throughput = r.output_tokens != null && r.first_token_seconds != null && r.duration_seconds > r.first_token_seconds
          ? `${fmt(r.output_tokens / (r.duration_seconds - r.first_token_seconds), " tok/s")}` : "—";
        return `<tr><td>${escapeHtml(new Date(r.started_at).toLocaleString())}</td><td>${escapeHtml(r.outcome)}</td><td>${fmt(r.duration_seconds, " s")}</td><td>${fmt(r.first_token_seconds, " s")}</td><td>${throughput}</td></tr>`;
      }).join("");
      const sessions = data.recent_sessions.map((s) => `<li>${escapeHtml(new Date(s.started_at).toLocaleString())} · ${escapeHtml(s.status)}${s.boot_seconds == null ? "" : ` · startup ${fmt(s.boot_seconds, " s")}`}</li>`).join("");
      els.dashboardContent.innerHTML = `
        <div class="metric-grid">
          <div><strong>${s.requests}</strong><span>Requests</span></div>
          <div><strong>${s.successes} / ${s.failures}</strong><span>Success / other</span></div>
          <div><strong>${fmt(s.avg_first_token_seconds, " s")}</strong><span>Avg. first content</span></div>
          <div><strong>${fmt(s.avg_duration_seconds, " s")}</strong><span>Avg. response time</span></div>
          <div><strong>${fmt(data.app_hours_7d, " h")}</strong><span>Local estimate · 7 days</span></div>
          <div><strong>${fmt(elapsed, " min")}</strong><span>Session elapsed · estimate</span></div>
        </div>
        <h4>Recent requests</h4>
        <div class="table-scroll"><table><thead><tr><th>Time</th><th>Result</th><th>Duration</th><th>First content</th><th>Output rate</th></tr></thead><tbody>${recent || '<tr><td colspan="5">No requests yet.</td></tr>'}</tbody></table></div>
        <h4>Recent sessions</h4><ul>${sessions || '<li>No sessions yet.</li>'}</ul>
        <p class="settings-hint">Timings include network time. Output rate appears only when the server reports token counts. No prompts or responses are stored in these metrics.</p>`;
    } catch (err) { els.dashboardContent.textContent = `Could not load dashboard: ${err.message}`; }
  }

  // Send prompt & stream SSE response
  async function sendPrompt() {
    const text = els.promptInput.value.trim();
    if (!text || state.abortController) return;

    const chat = currentChat();
    if (chat.messages.length === 0) {
      chat.title = text.slice(0, 42) + (text.length > 42 ? "..." : "");
      renderChatList();
    }

    const userMsg = { role: "user", content: text };
    chat.messages.push(userMsg);
    els.promptInput.value = "";
    els.promptInput.style.height = "auto";

    if (els.messages.querySelector(".empty-state")) {
      els.messages.innerHTML = "";
    }
    appendMessageNode(userMsg);

    const activeProvider = state.status.active || "kaggle";
    const assistantMsg = { role: "assistant", content: "", provider: activeProvider };
    chat.messages.push(assistantMsg);
    const bodyEl = appendMessageNode(assistantMsg);
    bodyEl.innerHTML = '<span style="color:var(--text-muted)">Thinking...</span>';

    state.abortController = new AbortController();
    els.sendBtn.classList.add("hidden");
    els.stopBtn.classList.remove("hidden");

    try {
      const resp = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          provider: activeProvider,
          messages: chat.messages.slice(0, -1).map((m) => ({ role: m.role, content: m.content })),
          temperature: Number(els.tempInput.value || 0.7),
          max_tokens: 2048,
          stream: true,
        }),
      });

      if (!resp.ok || !resp.body) {
        const errText = await resp.text();
        throw new Error(errText || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") continue;
          let parsed;
          try { parsed = JSON.parse(payload); } catch { continue; }
          if (parsed.error) throw new Error(parsed.error.message || "The stream was interrupted.");
          const delta = parsed.choices?.[0]?.delta?.content || "";
          if (delta) {
            assistantMsg.content += delta;
            renderAssistantBody(bodyEl, assistantMsg.content);
            els.messages.scrollTop = els.messages.scrollHeight;
          }
        }
      }
      if (!assistantMsg.content) {
        assistantMsg.content = "(Empty response)";
        renderAssistantBody(bodyEl, assistantMsg.content);
      }
    } catch (err) {
      if (err.name === "AbortError") {
        assistantMsg.content += "\n\n*[Stopped]*";
      } else {
        assistantMsg.content += `\n\n> [!WARNING]\n> **Request failed (${activeProvider}):** ${err.message}`;
      }
      renderAssistantBody(bodyEl, assistantMsg.content);
    } finally {
      state.abortController = null;
      els.stopBtn.classList.add("hidden");
      els.sendBtn.classList.remove("hidden");
      saveChats();
    }
  }

  // Event Listeners
  els.sidebarToggle.addEventListener("click", () => els.sidebar.classList.toggle("collapsed"));
  els.sidebarClose.addEventListener("click", () => els.sidebar.classList.add("collapsed"));
  els.newChatBtn.addEventListener("click", () => createNewChat(true));
  els.clearChatBtn.addEventListener("click", () => {
    const chat = currentChat();
    chat.messages = [];
    chat.title = "New chat";
    saveChats();
    renderChatList();
    renderMessages();
  });

  els.refreshStatusBtn.addEventListener("click", async () => {
    try { await fetch("/api/quota/refresh", { method: "POST" }); } catch { /* status reports errors */ }
    await fetchStatus();
  });
  els.stopBtn.addEventListener("click", () => state.abortController?.abort());

  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendPrompt();
  });

  els.promptInput.addEventListener("input", () => {
    els.promptInput.style.height = "auto";
    els.promptInput.style.height = `${Math.min(els.promptInput.scrollHeight, 200)}px`;
  });

  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });

  const providerSelect = document.getElementById("provider-select");
  const modalFields = document.getElementById("modal-config-fields");
  const toggleModalFields = () => {
    const isModal = providerSelect.value === "modal";
    modalFields.classList.toggle("hidden", !isModal);
    modalFields.style.display = isModal ? "flex" : "none";
  };
  providerSelect.addEventListener("change", toggleModalFields);

  els.settingsOpen.addEventListener("click", () => {
    const s = state.status.settings;
    if (!s) return;
    providerSelect.value = s.provider || "kaggle";
    document.getElementById("modal-base-url").value = state.status.modal_endpoint?.base_url || "";
    document.getElementById("modal-api-key").value = "";
    toggleModalFields();
    document.getElementById("budget-hours").value = s.weekly_budget_hours;
    document.getElementById("warning-percent").value = s.warning_percent;
    document.getElementById("idle-minutes").value = s.idle_seconds / 60;
    document.getElementById("max-minutes").value = s.max_session_seconds / 60;
    document.getElementById("block-budget").checked = s.block_at_budget;
    document.getElementById("stop-budget").checked = s.stop_at_budget;
    els.settingsFeedback.textContent = "";
    els.settingsModal.classList.remove("hidden");
  });
  els.settingsClose.addEventListener("click", () => els.settingsModal.classList.add("hidden"));
  els.settingsModal.addEventListener("click", (e) => {
    if (e.target === els.settingsModal) els.settingsModal.classList.add("hidden");
  });
  els.settingsForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const value = (id) => Number(document.getElementById(id).value);
    const provider = providerSelect.value;
    try {
      if (provider === "modal") {
        const baseUrl = document.getElementById("modal-base-url").value.trim();
        const apiKey = document.getElementById("modal-api-key").value.trim();
        if (baseUrl && apiKey) {
          const epResp = await fetch("/api/endpoint", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ provider: "modal", base_url: baseUrl, api_key: apiKey }),
          });
          if (!epResp.ok) {
            const epErr = await epResp.json().catch(() => ({}));
            throw new Error(epErr.detail || "Invalid Modal endpoint URL or API key.");
          }
        }
      }
      const resp = await fetch("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
        provider,
        weekly_budget_hours: value("budget-hours"), warning_percent: value("warning-percent"),
        idle_seconds: value("idle-minutes") * 60, max_session_seconds: value("max-minutes") * 60,
        block_at_budget: document.getElementById("block-budget").checked,
        stop_at_budget: document.getElementById("stop-budget").checked,
      }) });
      if (!resp.ok) throw new Error("Please check the values and try again.");
      els.settingsFeedback.textContent = "Settings saved.";
      await fetchStatus();
    } catch (err) { els.settingsFeedback.textContent = err.message; }
  });
  els.dashboardOpen.addEventListener("click", async () => {
    els.dashboardModal.classList.remove("hidden");
    await renderDashboard();
  });
  els.dashboardClose.addEventListener("click", () => els.dashboardModal.classList.add("hidden"));
  els.dashboardModal.addEventListener("click", (e) => {
    if (e.target === els.dashboardModal) els.dashboardModal.classList.add("hidden");
  });

  // Init
  loadChats();
  renderChatList();
  renderMessages();
  fetchStatus();
  setInterval(fetchStatus, 5000);
})();
