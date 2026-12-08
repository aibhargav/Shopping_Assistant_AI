(() => {
  const conversationEl = document.getElementById("conversation");
  const messageList = document.getElementById("message-list");
  const welcome = document.getElementById("welcome");
  const form = document.getElementById("chat-form");
  const input = document.getElementById("message-input");
  const sendButton = document.getElementById("send-button");
  const typing = document.getElementById("typing");
  const healthDot = document.getElementById("health-dot");
  const healthLabel = document.getElementById("health-label");
  const connectionPill = document.getElementById("connection-pill");
  const conversationNav = document.getElementById("conversation-nav");
  const conversationTitle = document.getElementById("conversation-title");
  const conversationEmpty = document.getElementById("conversation-empty");
  const storageKey = "shopmate.conversation_id";
  let conversationId = localStorage.getItem(storageKey);
  let busy = false;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function scrollToBottom() {
    conversationEl.scrollTop = conversationEl.scrollHeight;
  }

  function appendUserMessage(text) {
    const row = element("div", "message user");
    const body = element("div", "message-body", text);
    row.append(body);
    messageList.append(row);
    welcome.classList.add("hidden");
    scrollToBottom();
  }

  function appendAssistantMessage(response) {
    const row = element("div", "message assistant");
    row.append(element("div", "avatar", "S"));
    const body = element("div", "message-body");
    const hasProducts = (Array.isArray(response?.highlights) && response.highlights.length > 0)
      || (Array.isArray(response?.other_products) && response.other_products.length > 0);
    if (!hasProducts && response?.message) {
      body.append(element("div", "assistant-text", response.message));
    } else if (!hasProducts) {
      body.append(element("div", "assistant-text", "I couldn't create a response for that turn."));
    }

    function renderProducts(items, heading) {
      if (!Array.isArray(items) || !items.length) return;
      body.append(element("div", "section-label", heading));
      items.forEach((item) => {
        const recommended = heading === "RECOMMENDED PRODUCTS";
        const card = element("section", recommended ? "product-card recommended-product-card" : "product-card other-product-card");
        if (recommended) card.append(element("div", "recommended-ribbon", "RECOMMENDED"));
        if (item.image_url) {
          const image = document.createElement("img");
          image.className = "product-image";
          image.src = item.image_url;
          image.alt = item.headline || "Marketplace product";
          image.loading = "lazy";
          image.referrerPolicy = "no-referrer";
          image.addEventListener("error", () => image.remove(), {once: true});
          card.append(image);
        }
        const details = element("div", "product-details");
        const title = element("div", "product-title");
        if (item.rank) title.append(element("span", "rank", item.rank));
        title.append(document.createTextNode(item.headline || "Product listing"));
        details.append(title);

        const priceRow = element("div", "product-price-row");
        if (item.price !== null && item.price !== undefined) {
          const currency = item.currency === "INR" ? "₹" : (item.currency ? item.currency + " " : "");
          priceRow.append(element("div", "product-price", currency + Number(item.price).toLocaleString("en-IN", {maximumFractionDigits: 0})));
        }
        const metadata = [];
        if (item.rating !== null && item.rating !== undefined) metadata.push("★ " + Number(item.rating).toFixed(1) + (item.rating_count ? " (" + Number(item.rating_count).toLocaleString("en-IN") + ")" : ""));
        if (item.marketplace) metadata.push(item.marketplace === "amazon" ? "Amazon" : "Flipkart");
        if (metadata.length) priceRow.append(element("div", "product-meta", metadata.join("  ·  ")));
        if (priceRow.childNodes.length) details.append(priceRow);

        const reasons = Array.isArray(item.reasons) ? item.reasons : [];
        if (reasons.length) {
          const list = element("ul", "product-reasons");
          reasons.slice(0, 3).forEach(reason => list.append(element("li", "", reason)));
          details.append(list);
        }
        const caveats = Array.isArray(item.caveats) ? item.caveats : [];
        if (caveats.length) details.append(element("p", "product-caveats", caveats.slice(0, 2).join(" • ")));

        if (item.product_url) {
          const link = element("a", "product-link", "View listing ↗");
          link.href = item.product_url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          details.append(link);
        }
        card.append(details);
        body.append(card);
      });
    }

    renderProducts(response?.highlights, "RECOMMENDED PRODUCTS");
    renderProducts(response?.other_products, "MORE PRODUCTS FOUND");

    const assumptions = Array.isArray(response?.assumptions) ? response.assumptions : [];
    const dataNotes = Array.isArray(response?.data_notes) ? response.data_notes : [];
    if (assumptions.length || dataNotes.length) {
      body.append(element("div", "section-label", "NOTES"));
      const notes = element("ul", "note-list");
      [...assumptions, ...dataNotes].forEach(note => notes.append(element("li", "", note)));
      body.append(notes);
    }
    if (response?.follow_up_question) {
      body.append(element("div", "follow-up", response.follow_up_question));
    }
    row.append(body);
    messageList.append(row);
    welcome.classList.add("hidden");
    scrollToBottom();
  }

  function setConversationTitle(title) {
    const value = title || "New conversation";
    conversationTitle.textContent = value;
    conversationTitle.title = value;
  }

  function renderConversationList(items) {
    conversationNav.querySelectorAll(".conversation-item").forEach(node => node.remove());
    conversationEmpty.classList.toggle("hidden", Array.isArray(items) && items.length > 0);
    (items || []).forEach(item => {
      const button = element("button", "conversation-item", item.title || "New conversation");
      button.type = "button";
      button.classList.toggle("active", item.conversation_id === conversationId);
      button.title = item.title || "New conversation";
      button.addEventListener("click", () => openConversation(item.conversation_id, item.title));
      conversationNav.append(button);
    });
  }

  async function refreshConversations() {
    try {
      const response = await fetch("/conversations");
      if (!response.ok) return;
      const data = await response.json();
      renderConversationList(data.conversations || []);
      const active = (data.conversations || []).find(item => item.conversation_id === conversationId);
      if (active) setConversationTitle(active.title);
    } catch {
      // Conversation history remains usable if metadata listing is temporarily unavailable.
    }
  }

  async function openConversation(id, title) {
    if (busy || !id) return;
    conversationId = id;
    localStorage.setItem(storageKey, conversationId);
    setConversationTitle(title);
    try {
      const response = await fetch("/conversations/" + encodeURIComponent(id) + "/history");
      if (!response.ok) throw new Error("Unable to load this conversation.");
      const data = await response.json();
      if (data.title) setConversationTitle(data.title);
      messageList.replaceChildren();
      renderHistory(data.history || []);
      renderConversationList((await (await fetch("/conversations")).json()).conversations || []);
    } catch (error) {
      const row = element("div", "message assistant");
      row.append(element("div", "message-body", error.message));
      messageList.replaceChildren(row);
    }
  }

  function setBusy(value) {
    busy = value;
    sendButton.disabled = value;
    input.disabled = value;
    typing.classList.toggle("hidden", !value);
  }

  async function checkHealth() {
    try {
      const response = await fetch("/health", {headers: {"Accept": "application/json"}});
      if (!response.ok) throw new Error("Backend unavailable");
      healthDot.classList.add("online");
      healthLabel.textContent = "Backend connected";
      connectionPill.textContent = "Connected";
      connectionPill.classList.add("online");
    } catch {
      healthDot.classList.remove("online");
      healthLabel.textContent = "Backend unavailable";
      connectionPill.textContent = "Offline";
      connectionPill.classList.remove("online");
    }
  }

  function renderHistory(history) {
    if (!Array.isArray(history) || !history.length) return;
    messageList.replaceChildren();
    history.forEach(item => {
      if (item?.role === "user") appendUserMessage(item.content || "");
      else if (item?.role === "assistant") appendAssistantMessage(item.response || {message: item.content || ""});
    });
    welcome.classList.add("hidden");
    scrollToBottom();
  }

  async function restoreConversation() {
    if (!conversationId) return;
    try {
      const response = await fetch("/conversations/" + encodeURIComponent(conversationId) + "/history");
      if (!response.ok) {
        if (response.status === 404) {
          localStorage.removeItem(storageKey);
          conversationId = null;
        }
        return;
      }
      const data = await response.json();
      if (data.title) setConversationTitle(data.title);
      renderHistory(data.history);
      await refreshConversations();
    } catch {
      // Keep the welcome screen usable when history restoration is unavailable.
    }
  }

  async function sendMessage(rawText) {
    const message = rawText.trim();
    if (!message || busy) return;
    appendUserMessage(message);
    input.value = "";
    input.style.height = "auto";
    setBusy(true);
    try {
      const payload = {message, user_expertise: "beginner"};
      if (conversationId) payload.conversation_id = conversationId;
      const response = await fetch("/chat/stream", {
        method: "POST",
        headers: {"Content-Type": "application/json", "Accept": "text/event-stream"},
        body: JSON.stringify(payload)
      });
      if (!response.ok || !response.body) {
        const data = await response.json().catch(() => ({}));
        const detail = typeof data.detail === "string" ? data.detail : "The request could not be completed. Please try again.";
        throw new Error(detail);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let completed = false;
      let streamingAssistantBody = null;
      let streamingAssistantText = null;
      const progressLabel = typing.querySelector("em");

      function ensureStreamingAssistant() {
        if (streamingAssistantBody) return;
        const row = element("div", "message assistant streaming-message");
        row.append(element("div", "avatar", "S"));
        streamingAssistantBody = element("div", "message-body");
        streamingAssistantText = element("div", "assistant-text");
        streamingAssistantBody.append(streamingAssistantText);
        row.append(streamingAssistantBody);
        messageList.append(row);
        welcome.classList.add("hidden");
      }
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {stream: true});
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";
        for (const frame of frames) {
          const line = frame.split("\n").find(part => part.startsWith("data: "));
          if (!line) continue;
          const event = JSON.parse(line.slice(6));
          if (event.conversation_id) {
            conversationId = event.conversation_id;
            localStorage.setItem(storageKey, conversationId);
          }
          if (event.type === "conversation") {
            setConversationTitle(event.title);
            await refreshConversations();
          } else if (event.type === "progress") {
            progressLabel.textContent = event.message || "ShopMate is working";
          } else if (event.type === "token") {
            ensureStreamingAssistant();
            streamingAssistantText.append(document.createTextNode(event.text || ""));
            scrollToBottom();
          } else if (event.type === "complete") {
            if (streamingAssistantBody) {
              const streamedRow = streamingAssistantBody.parentElement;
              streamedRow.remove();
              streamingAssistantBody = null;
              streamingAssistantText = null;
            }
            appendAssistantMessage(event.response || {});
            await refreshConversations();
            completed = true;
          } else if (event.type === "error") {
            throw new Error(event.message || "The request could not be completed.");
          }
        }
      }
      if (!completed) throw new Error("The connection ended before ShopMate returned a result.");
    } catch (error) {
      const row = element("div", "message assistant");
      row.append(element("div", "avatar", "!"));
      row.append(element("div", "message-body", error.message || "Something went wrong. Please try again."));
      messageList.append(row);
      scrollToBottom();
    } finally {
      typing.querySelector("em").textContent = "ShopMate is thinking";
      setBusy(false);
      input.focus();
    }
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    sendMessage(input.value);
  });
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 150) + "px";
  });
  input.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  document.querySelectorAll(".suggestion").forEach(button => {
    button.addEventListener("click", () => sendMessage(button.dataset.prompt || ""));
  });
  document.getElementById("new-chat").addEventListener("click", () => {
    conversationId = null;
    localStorage.removeItem(storageKey);
    messageList.replaceChildren();
    welcome.classList.remove("hidden");
    setConversationTitle("New conversation");
    renderConversationList([]);
    refreshConversations();
    input.focus();
  });

  setConversationTitle("New conversation");
  checkHealth();
  refreshConversations();
  restoreConversation();
})();