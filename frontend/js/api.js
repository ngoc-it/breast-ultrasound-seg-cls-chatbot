/**
 * API client for BUSI Clinical Workstation endpoints.
 */

export async function fetchHealth() {
  const response = await fetch("/api/health");
  if (!response.ok) {
    throw new Error(`Health check failed (${response.status})`);
  }
  return response.json();
}

export async function analyzeUltrasound(file, threshold) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("threshold", String(threshold));

  const response = await fetch("/api/analyze", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `Analyze failed (${response.status})`);
  }
  return response.json();
}

export async function sendClinicalQuestion(payload) {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `Chat request failed (${response.status})`);
  }
  return response.json();
}

export async function exportReportPdf(payload) {
  const response = await fetch("/api/export-pdf", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `Export PDF failed (${response.status})`);
  }
  return response.blob();
}
