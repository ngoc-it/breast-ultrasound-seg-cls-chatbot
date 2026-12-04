/**
 * Ultrasound image viewer controller: layers, opacity, zoom, and loading state.
 */

export class UltrasoundViewer {
  constructor() {
    this.emptyDropzone = document.getElementById("emptyDropzone");
    this.canvasViewport = document.getElementById("canvasViewport");
    this.viewerFooter = document.getElementById("viewerFooter");
    this.baseImageLayer = document.getElementById("baseImageLayer");
    this.activeImageLayer = document.getElementById("activeImageLayer");
    this.loadingScrim = document.getElementById("loadingScrim");
    this.opacityInput = document.getElementById("opacityInput");
    this.opacityValue = document.getElementById("opacityValue");
    this.zoomReadout = document.getElementById("zoomReadout");
    this.layerTabs = Array.from(document.querySelectorAll(".layer-tab"));

    this.layers = null;
    this.currentLayer = "overlay";
    this.zoomLevel = 1;
  }

  setLoading(isLoading) {
    this.loadingScrim.classList.toggle("is-hidden", !isLoading);
  }

  setAnalysisLayers(segmentation) {
    this.layers = {
      original: segmentation.original_image_b64,
      overlay: segmentation.overlay_image_b64,
      contour: segmentation.contour_image_b64,
    };

    this.emptyDropzone.classList.add("is-hidden");
    this.canvasViewport.classList.remove("is-hidden");
    this.viewerFooter.classList.remove("is-hidden");

    this.baseImageLayer.src = this.layers.original;
    this.setLayer(this.currentLayer);
  }

  setLayer(layerName) {
    this.currentLayer = layerName;
    this.layerTabs.forEach((tab) => {
      const active = tab.dataset.layer === layerName;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
    });

    if (!this.layers) {
      return;
    }

    this.activeImageLayer.src = this.layers[layerName] || this.layers.overlay;
    const isBlendedLayer = layerName === "overlay" || layerName === "contour";
    this.baseImageLayer.classList.toggle("is-hidden", !isBlendedLayer);
    this.applyOpacity();
  }

  applyOpacity() {
    const pct = Number(this.opacityInput.value);
    this.opacityValue.textContent = `${pct}%`;
    const isBlendedLayer = this.currentLayer === "overlay" || this.currentLayer === "contour";
    this.activeImageLayer.style.opacity = isBlendedLayer ? String(pct / 100) : "1";
  }

  setZoom(nextZoom) {
    this.zoomLevel = Math.min(2.5, Math.max(0.75, nextZoom));
    const transformValue = `scale(${this.zoomLevel})`;
    this.baseImageLayer.style.transform = transformValue;
    this.activeImageLayer.style.transform = transformValue;
    this.zoomReadout.textContent = `${Math.round(this.zoomLevel * 100)}%`;
  }
}
