const form = document.querySelector("#enhance-form");
const fileInput = document.querySelector("#image-input");
const submitButton = document.querySelector("#submit-button");
const statusMessage = document.querySelector("#status");
const uploadZone = document.querySelector("#upload-zone");
const originalImage = document.querySelector("#original-image");
const resultImage = document.querySelector("#result-image");
const originalPlaceholder = document.querySelector("#original-placeholder");
const resultPlaceholder = document.querySelector("#result-placeholder");
const originalDimensions = document.querySelector("#original-dimensions");
const resultDimensions = document.querySelector("#result-dimensions");
const imageFrames = [...document.querySelectorAll("[data-image-frame]")];
const zoomInButton = document.querySelector("#zoom-in");
const zoomOutButton = document.querySelector("#zoom-out");
const zoomResetButton = document.querySelector("#zoom-reset");
const zoomLevel = document.querySelector("#zoom-level");
const researchResults = document.querySelector("#research-results");
const researchCards = document.querySelector("#research-cards");
const researchDetector = document.querySelector("#research-detector");
const researchNote = document.querySelector("#research-note");
const imageModal = document.querySelector("#image-modal");
const imageModalImage = document.querySelector("#image-modal-image");
const imageModalTitle = document.querySelector("#image-modal-title");
const imageModalClose = document.querySelector("#image-modal-close");

let selectedFile = null;
let previewUrl = null;
let zoom = 1;
let panX = 0;
let panY = 0;
let activePan = null;

const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const ZOOM_STEP = 0.25;

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
}

function openImageModal(imageSource, title) {
  imageModalImage.src = imageSource;
  imageModalImage.alt = title;
  imageModalTitle.textContent = title;
  imageModal.hidden = false;
  document.body.classList.add("modal-open");
  imageModalClose.focus();
}

function closeImageModal() {
  imageModal.hidden = true;
  imageModalImage.src = "";
  document.body.classList.remove("modal-open");
}

function getPanLimits() {
  const limits = imageFrames
    .map((frame) => {
      const image = frame.querySelector("img:not([hidden])");
      if (!image || !image.naturalWidth || !image.naturalHeight) return null;

      const fitScale = Math.min(
        frame.clientWidth / image.naturalWidth,
        frame.clientHeight / image.naturalHeight,
      );
      return {
        x: Math.max(
          0,
          (image.naturalWidth * fitScale * zoom - frame.clientWidth) / 2,
        ),
        y: Math.max(
          0,
          (image.naturalHeight * fitScale * zoom - frame.clientHeight) / 2,
        ),
      };
    })
    .filter(Boolean);

  if (!limits.length) return { x: 0, y: 0 };
  return {
    x: Math.min(...limits.map((limit) => limit.x)),
    y: Math.min(...limits.map((limit) => limit.y)),
  };
}

function updateImageView() {
  const limits = getPanLimits();
  panX = Math.max(-limits.x, Math.min(limits.x, panX));
  panY = Math.max(-limits.y, Math.min(limits.y, panY));

  for (const frame of imageFrames) {
    const image = frame.querySelector("img");
    image.style.transform = `translate3d(${panX}px, ${panY}px, 0) scale(${zoom})`;
    frame.classList.toggle("is-zoomed", zoom > MIN_ZOOM);
  }

  zoomLevel.value = `${Math.round(zoom * 100)}%`;
  zoomOutButton.disabled = zoom <= MIN_ZOOM;
  zoomInButton.disabled = zoom >= MAX_ZOOM;
}

function setZoom(nextZoom, anchorX = 0, anchorY = 0) {
  const clampedZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, nextZoom));
  if (clampedZoom === zoom) return;

  const ratio = clampedZoom / zoom;
  panX = anchorX - (anchorX - panX) * ratio;
  panY = anchorY - (anchorY - panY) * ratio;
  zoom = clampedZoom;
  updateImageView();
}

function resetView() {
  zoom = MIN_ZOOM;
  panX = 0;
  panY = 0;
  updateImageView();
}

function setSelectedFile(file) {
  if (!file) return;
  if (file.type && !file.type.startsWith("image/")) {
    setStatus("Vui lòng chọn một tệp ảnh.", true);
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    setStatus("Tệp quá lớn. Giới hạn tải lên là 16 MB.", true);
    return;
  }

  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  originalImage.src = previewUrl;
  originalImage.hidden = false;
  originalPlaceholder.hidden = true;
  resultImage.hidden = true;
  resultPlaceholder.hidden = false;
  resetView();
  originalDimensions.textContent = "";
  resultDimensions.textContent = "";
  submitButton.disabled = false;
  setStatus(`Đã chọn: ${file.name}`);
}

fileInput.addEventListener("change", () => {
  setSelectedFile(fileInput.files[0]);
});

zoomInButton.addEventListener("click", () => {
  setZoom(zoom + ZOOM_STEP);
});

zoomOutButton.addEventListener("click", () => {
  setZoom(zoom - ZOOM_STEP);
});

zoomResetButton.addEventListener("click", resetView);

for (const frame of imageFrames) {
  frame.addEventListener(
    "wheel",
    (event) => {
      if (!frame.querySelector("img:not([hidden])")) return;
      event.preventDefault();

      const bounds = frame.getBoundingClientRect();
      const anchorX = event.clientX - bounds.left - bounds.width / 2;
      const anchorY = event.clientY - bounds.top - bounds.height / 2;
      const direction = event.deltaY < 0 ? 1 : -1;
      setZoom(zoom + direction * ZOOM_STEP, anchorX, anchorY);
    },
    { passive: false },
  );

  frame.addEventListener("pointerdown", (event) => {
    if (zoom <= MIN_ZOOM || event.button !== 0) return;
    event.preventDefault();
    activePan = {
      pointerId: event.pointerId,
      frame,
      startX: event.clientX,
      startY: event.clientY,
      panX,
      panY,
    };
    frame.classList.add("is-panning");
    frame.setPointerCapture(event.pointerId);
  });

  frame.addEventListener("pointermove", (event) => {
    if (!activePan || activePan.pointerId !== event.pointerId) return;
    panX = activePan.panX + event.clientX - activePan.startX;
    panY = activePan.panY + event.clientY - activePan.startY;
    updateImageView();
    frame.classList.add("is-panning");
  });

  const finishPan = (event) => {
    if (!activePan || activePan.pointerId !== event.pointerId) return;
    activePan.frame.classList.remove("is-panning");
    activePan = null;
  };
  frame.addEventListener("pointerup", finishPan);
  frame.addEventListener("pointercancel", finishPan);
}

uploadZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadZone.classList.add("drag-over");
});

uploadZone.addEventListener("dragleave", () => {
  uploadZone.classList.remove("drag-over");
});

uploadZone.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadZone.classList.remove("drag-over");
  setSelectedFile(event.dataTransfer.files[0]);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFile) return;

  const formData = new FormData();
  formData.append("image", selectedFile);

  submitButton.disabled = true;
  setStatus("Đang chạy YOLO qua B0 → B1 → B2 → B3...");
  try {
    const response = await fetch("/api/research", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Không thể xử lý ảnh.");

    const finalResult = payload.results.at(-1);
    resultImage.src = finalResult.image;
    resultImage.hidden = false;
    resultPlaceholder.hidden = true;
    const dimensions = `${payload.width} × ${payload.height}`;
    originalDimensions.textContent = dimensions;
    resultDimensions.textContent = dimensions;
    renderResearchResults(payload);
    setStatus("Đã chạy xong B0 → B1 → B2 → B3.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    submitButton.disabled = !selectedFile;
  }
});

function createChart(container, results, valueKey, formatter) {
  container.replaceChildren();
  const maximum = Math.max(
    1,
    ...results.map((result) => Number(result[valueKey]) || 0),
  );
  for (const result of results) {
    const value = Number(result[valueKey]) || 0;
    const row = document.createElement("div");
    row.className = "chart-row";

    const label = document.createElement("span");
    label.textContent = result.id;

    const track = document.createElement("div");
    track.className = "chart-track";
    const bar = document.createElement("div");
    bar.className = "chart-bar";
    bar.style.width = `${Math.max(2, (value / maximum) * 100)}%`;
    track.append(bar);

    const output = document.createElement("span");
    output.className = "chart-value";
    output.textContent = formatter(value);

    row.append(label, track, output);
    container.append(row);
  }
}

function drawHistogram(canvas, histogram) {
  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const padding = 18;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#f8faff";
  context.fillRect(0, 0, width, height);

  const maximum = Math.max(...histogram.values, 1);
  const usableWidth = width - padding * 2;
  const usableHeight = height - padding * 2;
  context.fillStyle = "#5268d8";
  histogram.values.forEach((value, index) => {
    const x = padding + (index / 255) * usableWidth;
    const barWidth = Math.max(1, usableWidth / 256);
    const barHeight = (value / maximum) * usableHeight;
    context.fillRect(x, height - padding - barHeight, barWidth, barHeight);
  });

  context.strokeStyle = "#d6deeb";
  context.beginPath();
  context.moveTo(padding, height - padding);
  context.lineTo(width - padding, height - padding);
  context.stroke();
}

function renderResearchResults(payload) {
  researchCards.replaceChildren();
  for (const result of payload.results) {
    const card = document.createElement("article");
    card.className = "research-card";

    const image = document.createElement("img");
    image.src = result.image;
    image.alt = `Kết quả ${result.id}`;
    image.tabIndex = 0;
    image.setAttribute("role", "button");
    image.setAttribute("aria-label", `Phóng to ảnh ${result.id}`);
    image.addEventListener("click", () =>
      openImageModal(result.image, `Kết quả ${result.id}`)
    );
    image.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openImageModal(result.image, `Kết quả ${result.id}`);
      }
    });

    const content = document.createElement("div");
    content.className = "research-card-content";
    const heading = document.createElement("h3");
    heading.textContent = `${result.id} · ${result.title}`;
    const description = document.createElement("p");
    description.className = "config-description";
    description.textContent = result.description;
    const detectionCount = document.createElement("p");
    detectionCount.innerHTML = `Đối tượng: <strong>${result.detection_count}</strong>`;
    const confidence = document.createElement("p");
    confidence.innerHTML = `Confidence TB: <strong>${result.confidence_mean.toFixed(3)}</strong>`;
    const latency = document.createElement("p");
    latency.innerHTML = `Latency: <strong>${result.end_to_end_ms.toFixed(1)} ms</strong>`;
    const brightness = document.createElement("p");
    brightness.innerHTML =
      `Độ sáng TB: <strong>${result.image_statistics.brightness_mean.toFixed(1)}</strong>`;
    const contrast = document.createElement("p");
    contrast.innerHTML =
      `Độ tương phản: <strong>${result.image_statistics.contrast_std.toFixed(1)}</strong>`;
    content.append(
      heading,
      description,
      detectionCount,
      confidence,
      latency,
      brightness,
      contrast,
    );

    const detailList = document.createElement("ol");
    detailList.className = "config-steps";
    for (const step of result.steps) {
      const detailItem = document.createElement("li");
      detailItem.textContent = step;
      detailList.append(detailItem);
    }
    content.append(detailList);

    const parameters = document.createElement("p");
    parameters.className = "config-parameters";
    parameters.textContent =
      `Tham số: γ=${result.parameters.gamma}, ` +
      `CLAHE=${result.parameters.clahe_clip_limit}/${result.parameters.clahe_tile_grid.join("×")}, ` +
      `Median=${result.parameters.denoise_kernel}×${result.parameters.denoise_kernel}, ` +
      `σ=${result.parameters.unsharp_sigma}, α=${result.parameters.unsharp_amount}`;
    content.append(parameters);

    const histogram = document.createElement("canvas");
    histogram.className = "result-histogram";
    histogram.width = 720;
    histogram.height = 220;
    drawHistogram(histogram, result.stages.at(-1).histogram);

    card.append(image, content, histogram);
    researchCards.append(card);
  }

  imageModalClose.addEventListener("click", closeImageModal);
  imageModal.querySelector("[data-modal-close]").addEventListener("click", closeImageModal);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !imageModal.hidden) {
      closeImageModal();
    }
  });

  createChart(
    document.querySelector("#detection-chart"),
    payload.results,
    "detection_count",
    (value) => String(value),
  );
  createChart(
    document.querySelector("#confidence-chart"),
    payload.results,
    "confidence_mean",
    (value) => value.toFixed(3),
  );
  createChart(
    document.querySelector("#latency-chart"),
    payload.results,
    "end_to_end_ms",
    (value) => `${value.toFixed(1)} ms`,
  );
  drawHistogram(
    document.querySelector("#histogram-chart"),
    payload.results.at(-1).stages.at(-1).histogram,
  );

  researchDetector.textContent = `Detector: ${payload.detector}`;
  researchNote.textContent = payload.note;
  researchResults.hidden = false;
}

originalImage.addEventListener("load", () => {
  originalDimensions.textContent =
    `${originalImage.naturalWidth} × ${originalImage.naturalHeight}`;
  updateImageView();
});

resultImage.addEventListener("load", updateImageView);
window.addEventListener("resize", updateImageView);

updateImageView();
