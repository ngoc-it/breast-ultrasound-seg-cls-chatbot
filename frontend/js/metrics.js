/**
 * Renders segmentation morphometrics and classification status/probabilities.
 */

const CLASS_LABEL_VI = {
  benign: "Lành tính (Benign)",
  malignant: "Ác tính (Malignant)",
  normal: "Bình thường (Normal)",
};

export function renderMorphometrics(analysis) {
  const seg = analysis.segmentation;
  const cls = analysis.classification;

  document.getElementById("metricLesions").textContent = String(seg.lesion_count);
  document.getElementById("metricAreaRatio").textContent = `${seg.area_ratio_percent}% (${seg.area_pixels} px)`;
  document.getElementById("metricAspect").textContent = seg.primary_bbox
    ? `${seg.primary_bbox.aspect_ratio_hw} (${seg.primary_bbox.width}x${seg.primary_bbox.height})`
    : "--";

  const clsBox = document.getElementById("clsResultBox");
  clsBox.innerHTML = "";

  if (cls.status !== "ready") {
    const badge = document.createElement("span");
    badge.className = "cls-badge";
    badge.textContent = "Trạng thái: Chờ trọng số";

    const msg = document.createElement("p");
    msg.className = "cls-placeholder";
    msg.textContent = cls.message;

    clsBox.appendChild(badge);
    clsBox.appendChild(msg);
  } else {
    const badge = document.createElement("span");
    badge.className = "cls-badge";
    const labelText = CLASS_LABEL_VI[cls.predicted_class] || cls.predicted_class;
    badge.textContent = `${labelText} (${cls.confidence_percent}%)`;

    const risk = document.createElement("p");
    risk.className = "cls-placeholder";
    risk.textContent = cls.risk_level || "";

    const list = document.createElement("ul");
    list.className = "cls-prob-list";
    Object.entries(cls.probabilities).forEach(([label, prob]) => {
      const row = document.createElement("li");
      row.className = "cls-prob-row";

      const nameEl = document.createElement("span");
      nameEl.textContent = CLASS_LABEL_VI[label] || label;
      const valEl = document.createElement("span");
      valEl.className = "mono-num";
      valEl.textContent = `${prob}%`;

      row.appendChild(nameEl);
      row.appendChild(valEl);
      list.appendChild(row);
    });

    clsBox.appendChild(badge);
    clsBox.appendChild(risk);
    clsBox.appendChild(list);
  }

  document.getElementById("contextPinText").textContent = analysis.summary_text;
}
