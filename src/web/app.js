(() => {
  const STORAGE_KEY = "cloud_notebooks_chats_v1";

  const state = {
    chats: [],
    currentChatId: null,
    status: { default: "kaggle", active: "kaggle", providers: {} },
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
    registerModalBtn: document.getElementById("register-modal-btn"),
    registerModal: document.getElementById("register-modal"),
    modalCloseBtn: document.getElementById("modal-close-btn"),
    registerForm: document.getElementById("register-form"),
    regProvider: document.getElementById("reg-provider"),
    regJson: document.getElementById("reg-json"),
    regUrl: document.getElementById("reg-url"),
    regKey: document.getElementById("reg-key"),
    regModel: document.getElementById("reg-model"),
    syncKaggleBtn: document.getElementById("sync-kaggle-btn"),
    regFeedback: document.getElementById("reg-feedback"),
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
        <p>Running via <strong>${escapeHtml(state.status.active || "kaggle")}</strong>. Switch providers in the sidebar at any time.</p>
        <div class="starter-grid">
          <button type="button" class="starter-btn" data-prompt="Solve $x^2 - 5x + 6 = 0$ step by step and put the final answer in a LaTeX \\boxed{} block.">Solve a quadratic with LaTeX \\boxed{}</button>
          <button type="button" class="starter-btn" data-prompt="Explain Euler's identity $e^{i\\pi} + 1 = 0$ using a Markdown table and a > [!NOTE] callout box.">Markdown table + [!NOTE] callout + math</button>
          <button type="button" class="starter-btn" data-prompt="Write a clean Python async rate limiter with token bucket and explain its time complexity.">Python code block + complexity</button>
          <button type="button" class="starter-btn" data-prompt="Compare Kaggle T4x2 vs Colab T4 inference tradeoffs in a structured Markdown summary.">Compare Kaggle vs Colab GPUs</button>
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

  // Provider Status & Switching
  async function fetchStatus() {
    try {
      const resp = await fetch("/status");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.status = await resp.json();
      renderProviderPanel();
    } catch (err) {
      showProviderAlert(`Failed to fetch status: ${err.message}`);
    }
  }

  function showProviderAlert(msg) {
    if (!msg) {
      els.providerAlert.classList.add("hidden");
      els.providerAlert.textContent = "";
      return;
    }
    els.providerAlert.textContent = msg;
    els.providerAlert.classList.remove("hidden");
  }

  function renderProviderPanel() {
    const active = state.status.active || "kaggle";
    const def = state.status.default || "kaggle";
    const booting = state.status.booting || null;
    const providers = state.status.providers || {};
    const activeInfo = providers[active];
    const activeOnline = Boolean(activeInfo && activeInfo.online);

    if (booting === active) {
      els.activePill.textContent = `${active} · BOOTING...`;
      els.activePill.className = "provider-pill offline";
    } else {
      els.activePill.textContent = `${active} · ${activeOnline ? "ONLINE" : "OFFLINE"}`;
      els.activePill.className = `provider-pill ${activeOnline ? "online" : "offline"}`;
    }

    if (state.status.boot_error) {
      showProviderAlert(`Auto-boot error: ${state.status.boot_error}`);
    }

    els.providerCards.innerHTML = "";
    const names = Array.from(new Set(["kaggle", "colab", ...Object.keys(providers)]));

    names.forEach((name) => {
      const info = providers[name];
      const online = Boolean(info && info.online);
      const isActive = name === active;

      const card = document.createElement("div");
      card.className = `provider-card ${isActive ? "active" : ""}`;

      const left = document.createElement("div");
      left.className = "provider-info";
      left.innerHTML = `
        <div class="provider-name-row">
          <span class="status-dot ${online ? "online" : ""}"></span>
          <span>${escapeHtml(name)}</span>
          ${name === def ? '<span class="provider-tag">default</span>' : ""}
        </div>
        <div class="provider-sub">${booting === name ? "BOOTING..." : (info ? (online ? "ONLINE" : "OFFLINE") : "Not registered")}</div>
      `;

      const btns = document.createElement("div");
      btns.className = "provider-btns";

      if (name === "kaggle" && !online && state.status.kaggle_creds && booting !== "kaggle") {
        const bootBtn = document.createElement("button");
        bootBtn.type = "button";
        bootBtn.className = "switch-btn";
        bootBtn.textContent = "Boot";
        bootBtn.addEventListener("click", () => bootKaggle());
        btns.appendChild(bootBtn);
      }

      const swBtn = document.createElement("button");
      swBtn.type = "button";
      swBtn.className = "switch-btn";
      swBtn.textContent = isActive ? "Active" : "Use";
      swBtn.disabled = isActive || !info;
      swBtn.addEventListener("click", () => switchProvider(name));
      btns.appendChild(swBtn);

      if (online) {
        const stopBtn = document.createElement("button");
        stopBtn.type = "button";
        stopBtn.className = "stop-provider-btn";
        stopBtn.textContent = "Off";
        stopBtn.title = `Shut down ${name}`;
        stopBtn.addEventListener("click", () => shutdownProvider(name));
        btns.appendChild(stopBtn);
      }

      card.appendChild(left);
      card.appendChild(btns);
      els.providerCards.appendChild(card);
    });
  }

  async function switchProvider(target) {
    showProviderAlert("");
    try {
      const resp = await fetch("/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider: target, strict: true }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showProviderAlert(data.detail || `Switch failed (HTTP ${resp.status})`);
        return;
      }
      await fetchStatus();
    } catch (err) {
      showProviderAlert(err.message);
    }
  }

  async function shutdownProvider(name) {
    showProviderAlert("");
    try {
      const resp = await fetch(`/shutdown/${encodeURIComponent(name)}`, { method: "POST" });
      const data = await resp.json();
      if (!data.ok) {
        showProviderAlert(data.detail || `Could not shut down ${name}`);
      }
      await fetchStatus();
    } catch (err) {
      showProviderAlert(err.message);
    }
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
          try {
            const parsed = JSON.parse(payload);
            const delta = parsed.choices?.[0]?.delta?.content || "";
            if (delta) {
              assistantMsg.content += delta;
              renderAssistantBody(bodyEl, assistantMsg.content);
              els.messages.scrollTop = els.messages.scrollHeight;
            }
          } catch {
            // Ignore partial JSON frames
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
        assistantMsg.content = `> [!WARNING]\n> **Request failed (${activeProvider}):** ${err.message}`;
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

  els.refreshStatusBtn.addEventListener("click", fetchStatus);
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

  // Register Modal
  els.registerModalBtn.addEventListener("click", () => {
    els.regFeedback.textContent = "";
    els.registerModal.classList.remove("hidden");
  });
  els.modalCloseBtn.addEventListener("click", () => els.registerModal.classList.add("hidden"));
  els.registerModal.addEventListener("click", (e) => {
    if (e.target === els.registerModal) els.registerModal.classList.add("hidden");
  });

  els.regJson.addEventListener("input", () => {
    try {
      const parsed = JSON.parse(els.regJson.value);
      if (parsed.provider) els.regProvider.value = parsed.provider.toLowerCase();
      if (parsed.base_url) els.regUrl.value = parsed.base_url;
      if (parsed.api_key) els.regKey.value = parsed.api_key;
      if (parsed.model) els.regModel.value = parsed.model;
    } catch {
      // Wait for valid JSON
    }
  });

  els.registerForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = els.regProvider.value;
    els.regFeedback.textContent = "Saving...";
    try {
      const resp = await fetch(`/providers/${encodeURIComponent(name)}/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          base_url: els.regUrl.value.trim(),
          api_key: els.regKey.value.trim(),
          model: els.regModel.value.trim(),
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      els.regFeedback.textContent = `Saved '${name}'.`;
      await fetchStatus();
      setTimeout(() => els.registerModal.classList.add("hidden"), 500);
    } catch (err) {
      els.regFeedback.textContent = `Error: ${err.message}`;
    }
  });

  els.syncKaggleBtn.addEventListener("click", async () => {
    els.regFeedback.textContent = "Syncing from Kaggle Datasets...";
    try {
      const resp = await fetch("/sync", { method: "POST" });
      const data = await resp.json();
      els.regFeedback.textContent = JSON.stringify(data);
      await fetchStatus();
    } catch (err) {
      els.regFeedback.textContent = `Sync error: ${err.message}`;
    }
  });

  async function bootKaggle() {
    showProviderAlert("");
    try {
      const resp = await fetch("/boot/kaggle", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) showProviderAlert(data.detail || "Boot failed");
      await fetchStatus();
    } catch (err) {
      showProviderAlert(err.message);
    }
  }

  async function sendHeartbeat() {
    try {
      await fetch("/heartbeat", { method: "POST" });
    } catch {
      // Ignore transient network errors
    }
  }

  // Init
  loadChats();
  renderChatList();
  renderMessages();
  fetchStatus();
  sendHeartbeat();
  setInterval(sendHeartbeat, 15000);
  setInterval(() => {
    if (state.status.booting) fetchStatus();
  }, 5000);
})();
