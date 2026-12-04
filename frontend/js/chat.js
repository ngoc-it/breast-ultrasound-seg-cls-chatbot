/**
 * Clinical Q&A message stream and prompt chips controller.
 */

export class ClinicalChat {
  constructor() {
    this.messagesEl = document.getElementById("chatMessages");
    this.promptChipsEl = document.getElementById("promptChips");
    this.questionInput = document.getElementById("questionInput");
    this.typingEntryEl = null;
  }

  appendTypingIndicator() {
    this.removeTypingIndicator();
    const article = document.createElement("article");
    article.className = "chat-entry assistant-entry";

    const meta = document.createElement("div");
    meta.className = "entry-meta";
    meta.innerHTML = '<i data-lucide="stethoscope"></i><span>Trợ lý lâm sàng</span>';

    const indicator = document.createElement("div");
    indicator.className = "typing-indicator";
    indicator.innerHTML = '<span class="typing-dots"><span></span><span></span><span></span></span>';

    article.appendChild(meta);
    article.appendChild(indicator);
    this.typingEntryEl = article;
    this.messagesEl.appendChild(article);
    this._refreshIconsAndScroll();
  }

  removeTypingIndicator() {
    if (this.typingEntryEl) {
      this.typingEntryEl.remove();
      this.typingEntryEl = null;
    }
  }

  appendUserMessage(text, clinicalNote) {
    const article = document.createElement("article");
    article.className = "chat-entry user-entry";

    const meta = document.createElement("div");
    meta.className = "entry-meta";
    meta.innerHTML = '<i data-lucide="user"></i><span>Câu hỏi của bạn</span>';

    const sections = document.createElement("div");
    sections.className = "entry-sections";

    const block = document.createElement("div");
    block.className = "entry-section";
    const p = document.createElement("p");
    p.textContent = clinicalNote ? `${text} (Ghi chú: ${clinicalNote})` : text;
    block.appendChild(p);
    sections.appendChild(block);

    article.appendChild(meta);
    article.appendChild(sections);
    this.messagesEl.appendChild(article);
    this._refreshIconsAndScroll();
  }

  appendAssistantResponse(chatResponse) {
    const article = document.createElement("article");
    article.className = "chat-entry assistant-entry";

    const meta = document.createElement("div");
    meta.className = "entry-meta";
    const modeLabel = chatResponse.mode === "llm_grounded" ? "Trợ lý AI" : "Phân tích cục bộ";
    meta.innerHTML = `<i data-lucide="stethoscope"></i><span>Phản hồi lâm sàng (${modeLabel})</span>`;

    const sections = document.createElement("div");
    sections.className = "entry-sections";

    chatResponse.answer_sections.forEach((sec) => {
      const block = document.createElement("div");
      block.className = "entry-section";

      const h4 = document.createElement("h4");
      h4.textContent = sec.heading;
      const p = document.createElement("p");
      p.textContent = sec.body;

      block.appendChild(h4);
      block.appendChild(p);
      sections.appendChild(block);
    });

    article.appendChild(meta);
    article.appendChild(sections);
    this.messagesEl.appendChild(article);

    if (Array.isArray(chatResponse.suggested_questions) && chatResponse.suggested_questions.length > 0) {
      this._renderChips(chatResponse.suggested_questions);
    }

    this._refreshIconsAndScroll();
  }

  appendErrorMessage(errorText) {
    const article = document.createElement("article");
    article.className = "chat-entry assistant-entry";

    const meta = document.createElement("div");
    meta.className = "entry-meta";
    meta.innerHTML = '<i data-lucide="alert-circle"></i><span>Lỗi hệ thống</span>';

    const block = document.createElement("div");
    block.className = "entry-section";
    const p = document.createElement("p");
    p.textContent = errorText;
    block.appendChild(p);

    article.appendChild(meta);
    article.appendChild(block);
    this.messagesEl.appendChild(article);
    this._refreshIconsAndScroll();
  }

  _renderChips(questions) {
    this.promptChipsEl.innerHTML = "";
    questions.forEach((q) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      btn.dataset.prompt = q;
      btn.textContent = q;
      this.promptChipsEl.appendChild(btn);
    });
  }

  _refreshIconsAndScroll() {
    if (window.lucide) {
      window.lucide.createIcons();
    }
    this.messagesEl.scrollTop = this.messagesEl.scrollHeight;
  }
}
