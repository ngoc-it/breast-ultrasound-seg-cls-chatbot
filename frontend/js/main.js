/**
 * Application entry point: wires health check, upload/drag-drop, viewer controls, and chat.
 */

import { analyzeUltrasound, exportReportPdf, sendClinicalQuestion } from "./api.js";
import { ClinicalChat } from "./chat.js";
import { renderMorphometrics } from "./metrics.js";
import { UltrasoundViewer } from "./viewer.js";

const state = {
  currentFile: null,
  currentAnalysis: null,
  chatHistory: [],
  lastChatSections: [],
};

const viewer = new UltrasoundViewer();
const chat = new ClinicalChat();

async function runAnalysis(file) {
  if (!file) {
    return;
  }
  state.currentFile = file;
  const exportPdfBtn = document.getElementById("exportPdfBtn");

  viewer.setLoading(true);
  exportPdfBtn.disabled = true;

  try {
    const result = await analyzeUltrasound(file, 0.5);
    state.currentAnalysis = result;
    state.lastChatSections = [];
    viewer.setAnalysisLayers(result.segmentation);
    renderMorphometrics(result);
    exportPdfBtn.disabled = false;
  } catch (err) {
    chat.appendErrorMessage(`Không thể phân tích ảnh: ${err.message}`);
  } finally {
    viewer.setLoading(false);
  }
}

function bindEvents() {
  if (window.lucide) {
    window.lucide.createIcons();
  }

  const fileInput = document.getElementById("imageFileInput");
  const openFilePicker = () => fileInput.click();

  document.getElementById("uploadTriggerBtn").addEventListener("click", openFilePicker);

  fileInput.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) {
      runAnalysis(file);
    }
  });

  const dropzone = document.getElementById("emptyDropzone");
  const stage = document.getElementById("viewerStage");

  stage.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropzone.classList.add("is-dragover");
  });

  stage.addEventListener("dragleave", () => {
    dropzone.classList.remove("is-dragover");
  });

  stage.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragover");
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      runAnalysis(file);
    }
  });

  document.getElementById("exportPdfBtn").addEventListener("click", async () => {
    if (!state.currentAnalysis) {
      return;
    }
    const exportBtn = document.getElementById("exportPdfBtn");
    exportBtn.disabled = true;

    try {
      const pdfBlob = await exportReportPdf({
        analysis_context: state.currentAnalysis,
        clinical_note: null,
        chat_sections: state.lastChatSections,
        preferred_layer: viewer.currentLayer === "overlay" ? "overlay" : "contour",
      });
      const blobUrl = URL.createObjectURL(pdfBlob);
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = "phieu-ket-qua-sieu-am-vu.pdf";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(blobUrl);
    } catch (err) {
      chat.appendErrorMessage(`Không thể xuất PDF: ${err.message}`);
    } finally {
      exportBtn.disabled = false;
    }
  });

  document.querySelectorAll(".layer-tab").forEach((tab) => {
    tab.addEventListener("click", () => viewer.setLayer(tab.dataset.layer));
  });

  document.getElementById("opacityInput").addEventListener("input", () => viewer.applyOpacity());
  document.getElementById("zoomInBtn").addEventListener("click", () => viewer.setZoom(viewer.zoomLevel + 0.25));
  document.getElementById("zoomOutBtn").addEventListener("click", () => viewer.setZoom(viewer.zoomLevel - 0.25));
  document.getElementById("zoomResetBtn").addEventListener("click", () => viewer.setZoom(1));

  document.getElementById("themeToggleBtn").addEventListener("click", () => {
    const html = document.documentElement;
    const nextTheme = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", nextTheme);
    document.getElementById("themeLabel").textContent = nextTheme === "dark" ? "Sáng" : "Tối";
  });

  document.getElementById("promptChips").addEventListener("click", (event) => {
    const btn = event.target.closest(".chip-btn");
    if (!btn) {
      return;
    }
    const qInput = document.getElementById("questionInput");
    qInput.value = btn.dataset.prompt || btn.textContent;
    qInput.focus();
  });

  document.getElementById("chatForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const qInput = document.getElementById("questionInput");
    const sendBtn = document.getElementById("sendChatBtn");

    const question = qInput.value.trim();
    if (!question) {
      return;
    }

    chat.appendUserMessage(question, null);
    qInput.value = "";
    sendBtn.disabled = true;
    chat.appendTypingIndicator();

    try {
      const response = await sendClinicalQuestion({
        question,
        clinical_note: null,
        analysis_context: state.currentAnalysis,
        history: state.chatHistory.slice(-6),
      });
      chat.removeTypingIndicator();
      chat.appendAssistantResponse(response);
      state.lastChatSections = response.answer_sections || [];
      const replySummary = response.answer_sections
        .map((s) => `${s.heading}: ${s.body}`)
        .join(" | ");
      state.chatHistory.push({ role: "user", content: question });
      state.chatHistory.push({ role: "assistant", content: replySummary });
    } catch (err) {
      chat.removeTypingIndicator();
      chat.appendErrorMessage(`Không thể gửi câu hỏi: ${err.message}`);
    } finally {
      chat.removeTypingIndicator();
      sendBtn.disabled = false;
    }
  });
}

bindEvents();
