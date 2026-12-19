const form = document.querySelector("#enhance-form");
const fileInput = document.querySelector("#image-input");
const sampleSelect = document.querySelector("#sample-select");
const denoiseMethodSelect = document.querySelector("#denoise-method");
const denoiseKernelSelect = document.querySelector("#denoise-kernel");
const submitButton = document.querySelector("#submit-button");
const statusMessage = document.querySelector("#status");
const uploadZone = document.querySelector("#upload-zone");
const uploadTitle = document.querySelector("#upload-title");
const uploadHint = document.querySelector("#upload-hint");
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
const toggleYoloBoxes = document.querySelector("#toggle-yolo-boxes");
const researchResults = document.querySelector("#research-results");
const researchCards = document.querySelector("#research-cards");
const researchDetector = document.querySelector("#research-detector");
const researchNote = document.querySelector("#research-note");
const imageModal = document.querySelector("#image-modal");
const imageModalImage = document.querySelector("#image-modal-image");
const imageModalTitle = document.querySelector("#image-modal-title");
const imageModalClose = document.querySelector("#image-modal-close");

let selectedFile = null;
let selectedSample = "";
let previewUrl = null;
let lastResults = null;
let activeAbortController = null;
let requestSeq = 0;

let zoom = 1;
let panX = 0;
let panY = 0;
let activePan = null;

const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const ZOOM_STEP = 0.25;

function hasInputSource() {
  return Boolean(selectedFile || selectedSample);
}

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

function createStatRow(labelText, valueText) {
  const row = document.createElement("p");
  row.append(document.createTextNode(`${labelText}: `));
  const strong = document.createElement("strong");
  strong.textContent = valueText;
  row.append(strong);
  return row;
}

function formatAppliedParameters(id, params) {
  if (!params || Object.keys(params).length === 0) {
    return `${id}: Không áp dụng tiền xử lý DSP.`;
  }
  const parts = [];
  if (params.gamma !== undefined) parts.push(`γ=${params.gamma}`);
  if (params.clahe_clip_limit !== undefined && Array.isArray(params.clahe_tile_grid)) {
    parts.push(`CLAHE=${params.clahe_clip_limit}/${params.clahe_tile_grid.join("×")}`);
  }
  if (params.denoise_method === "median") {
    parts.push(`Median=${params.denoise_kernel}×${params.denoise_kernel}`);
  } else if (params.denoise_method === "bilateral") {
    parts.push(
      `Bilateral=(d=${params.bilateral_diameter}, σc=${params.bilateral_sigma_color}, σs=${params.bilateral_sigma_space})`,
    );
  } else if (params.denoise_method === "wiener") {
    const nv = params.wiener_noise_var === null ? "auto" : params.wiener_noise_var;
    parts.push(`Wiener=${params.denoise_kernel}×${params.denoise_kernel} (var=${nv})`);
  }
  if (params.unsharp_sigma !== undefined) {
    parts.push(`σ=${params.unsharp_sigma}, λ=${params.unsharp_lambda}`);
  }
  return `Tham số: ${parts.join(", ")}`;
}

function updateTopComparisonImages() {
  if (!lastResults || lastResults.length === 0) return;
  const firstResult = lastResults[0];
  const finalResult = lastResults.at(-1);
  const showBoxes = toggleYoloBoxes.checked;
  originalImage.src = showBoxes ? firstResult.image : firstResult.clean_image;
  resultImage.src = showBoxes ? finalResult.image : finalResult.clean_image;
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

function clearPreviousResults() {
  lastResults = null;
  researchResults.hidden = true;
  resultImage.hidden = true;
  resultPlaceholder.hidden = false;
  originalDimensions.textContent = "";
  resultDimensions.textContent = "";
}

function setSelectedFile(file) {
  if (!file) return;
  if (file.type && !file.type.startsWith("image/")) {
    setStatus("Vui lòng chọn một tệp ảnh.", true);
    return;
  }
  if (file.size > 32 * 1024 * 1024) {
    setStatus("Tệp quá lớn. Giới hạn tải lên là 32 MB.", true);
    return;
  }

  selectedFile = file;
  selectedSample = "";
  sampleSelect.value = "";
  uploadZone.classList.add("has-file");
  uploadTitle.textContent = `Đã chọn: ${file.name}`;
  uploadHint.textContent = "Nhấn để đổi ảnh khác hoặc kéo thả ảnh mới vào đây";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  originalImage.src = previewUrl;
  originalImage.hidden = false;
  originalPlaceholder.hidden = true;
  clearPreviousResults();
  resetView();
  submitButton.disabled = false;
  setStatus(`Đã chọn: ${file.name}`);
}

function setSelectedSample(sampleName) {
  if (!sampleName) {
    selectedSample = "";
    if (!selectedFile) {
      uploadZone.classList.remove("has-file");
      uploadTitle.textContent = "Kéo thả ảnh vào đây";
      uploadHint.textContent = "hoặc nhấn để chọn ảnh · JPG, PNG, WEBP · tối đa 32 MB";
      originalImage.hidden = true;
      originalImage.src = "";
      originalPlaceholder.hidden = false;
      clearPreviousResults();
      resetView();
      submitButton.disabled = true;
      setStatus("Chọn ảnh hoặc ảnh mẫu để bắt đầu.");
    }
    return;
  }

  selectedSample = sampleName;
  selectedFile = null;
  fileInput.value = "";
  uploadZone.classList.remove("has-file");
  uploadTitle.textContent = `Đang dùng ảnh mẫu: ${sampleName}`;
  uploadHint.textContent = "Hoặc nhấn/kéo thả để tải ảnh riêng của bạn lên";
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  originalImage.src = `/api/samples/${encodeURIComponent(sampleName)}`;
  originalImage.hidden = false;
  originalPlaceholder.hidden = true;
  clearPreviousResults();
  resetView();
  submitButton.disabled = false;
  setStatus(`Đã chọn ảnh mẫu: ${sampleName}`);
}

fileInput.addEventListener("click", () => {
  // Allow re-selecting the exact same file after switching to a sample or clearing.
  fileInput.value = "";
});

fileInput.addEventListener("change", () => {
  setSelectedFile(fileInput.files[0]);
});

sampleSelect.addEventListener("change", () => {
  setSelectedSample(sampleSelect.value);
});

function syncKernelAvailability() {
  // Bilateral uses its own diameter/sigma parameters, not the kernel size.
  denoiseKernelSelect.disabled = denoiseMethodSelect.value === "bilateral";
}

denoiseMethodSelect.addEventListener("change", syncKernelAvailability);
syncKernelAvailability();

toggleYoloBoxes.addEventListener("change", updateTopComparisonImages);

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
  if (!hasInputSource()) return;

  if (activeAbortController) {
    activeAbortController.abort();
  }
  const controller = new AbortController();
  activeAbortController = controller;
  const seq = ++requestSeq;

  const formData = new FormData();
  if (selectedFile) {
    formData.append("image", selectedFile);
  } else if (selectedSample) {
    formData.append("sample", selectedSample);
  }
  formData.append("denoise_method", denoiseMethodSelect.value);
  if (!denoiseKernelSelect.disabled) {
    formData.append("denoise_kernel", denoiseKernelSelect.value);
  }

  submitButton.disabled = true;
  setStatus("Đang chạy YOLO qua B0 → B1 → B2 → B3...");
  try {
    const response = await fetch("/api/research", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    const payload = await response.json();
    if (seq !== requestSeq) return;
    if (!response.ok) throw new Error(payload.error || "Không thể xử lý ảnh.");

    lastResults = payload.results;
    updateTopComparisonImages();
    resultImage.hidden = false;
    resultPlaceholder.hidden = true;
    const dimensions = `${payload.width} × ${payload.height}`;
    originalDimensions.textContent = dimensions;
    resultDimensions.textContent = dimensions;
    renderResearchResults(payload);
    if (Array.isArray(payload.resized_from) && payload.resized_from.length === 2) {
      setStatus(
        `Đã chạy xong B0 → B1 → B2 → B3 (tự thu gọn từ ${payload.resized_from[0]}×${payload.resized_from[1]} về ${payload.width}×${payload.height} để tối ưu xử lý).`,
      );
    } else {
      setStatus("Đã chạy xong B0 → B1 → B2 → B3.");
    }
  } catch (error) {
    if (error && error.name === "AbortError") return;
    if (seq === requestSeq) {
      setStatus(error.message || "Có lỗi xảy ra khi xử lý.", true);
    }
  } finally {
    if (seq === requestSeq) {
      submitButton.disabled = !hasInputSource();
    }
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
    image.className = "result-preview";
    image.src = result.image;
    image.alt = `Kết quả ${result.id}`;
    image.tabIndex = 0;
    image.setAttribute("role", "button");
    image.setAttribute("aria-label", `Phóng to ảnh ${result.id}`);
    image.addEventListener("click", () =>
      openImageModal(result.image, `Kết quả ${result.id}`),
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

    const hfRatioPct = `${(Number(result.high_freq_energy_ratio || 0) * 100).toFixed(1)}%`;
    content.append(
      heading,
      description,
      createStatRow("Đối tượng", String(result.detection_count)),
      createStatRow("Confidence TB", result.confidence_mean.toFixed(3)),
      createStatRow(
        "Latency",
        `${result.end_to_end_ms.toFixed(1)} ms (DSP ${result.preprocessing_ms.toFixed(1)} ms)`,
      ),
      createStatRow("Độ sáng TB", result.image_statistics.brightness_mean.toFixed(1)),
      createStatRow("Độ tương phản", result.image_statistics.contrast_std.toFixed(1)),
      createStatRow("Năng lượng cao tần (FFT)", hfRatioPct),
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
    parameters.textContent = formatAppliedParameters(result.id, result.parameters);
    content.append(parameters);

    const diagnosticsPane = document.createElement("div");
    diagnosticsPane.className = "result-diagnostics";

    const histogram = document.createElement("canvas");
    histogram.className = "result-histogram";
    histogram.width = 720;
    histogram.height = 190;
    drawHistogram(histogram, result.histogram);
    diagnosticsPane.append(histogram);

    if (result.fft2) {
      const fftWrap = document.createElement("div");
      fftWrap.className = "fft-wrap";

      const fftThumb = document.createElement("img");
      fftThumb.className = "fft-thumb";
      fftThumb.src = result.fft2;
      fftThumb.alt = `Phổ Fourier 2D ${result.id}`;
      fftThumb.tabIndex = 0;
      fftThumb.setAttribute("role", "button");
      fftThumb.setAttribute("aria-label", `Phóng to phổ Fourier 2D ${result.id}`);
      fftThumb.addEventListener("click", () =>
        openImageModal(result.fft2, `Phổ Fourier 2D (log|F|) — ${result.id}`),
      );
      fftThumb.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openImageModal(result.fft2, `Phổ Fourier 2D (log|F|) — ${result.id}`);
        }
      });

      const fftCaption = document.createElement("span");
      fftCaption.className = "fft-caption";
      fftCaption.textContent = `Phổ Fourier 2D (log|F|) · Cao tần ${hfRatioPct}`;
      fftWrap.append(fftThumb, fftCaption);
      diagnosticsPane.append(fftWrap);
    }

    card.append(image, content, diagnosticsPane);
    researchCards.append(card);
  }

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
    payload.results.at(-1).histogram,
  );

  researchDetector.textContent = `Detector: ${payload.detector}`;
  researchNote.textContent = payload.note;
  researchResults.hidden = false;
}

async function loadSampleList() {
  try {
    const resp = await fetch("/api/samples");
    if (!resp.ok) return;
    const data = await resp.json();
    for (const sample of data.samples || []) {
      const option = document.createElement("option");
      option.value = sample.name;
      option.textContent = sample.name;
      sampleSelect.append(option);
    }
  } catch (_err) {
    // Non-blocking: manual upload still works if /api/samples is unavailable.
  }
}

// Register modal listeners once at startup (prevents listener leaks on repeated runs).
imageModalClose.addEventListener("click", closeImageModal);
imageModal.querySelector("[data-modal-close]").addEventListener("click", closeImageModal);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !imageModal.hidden) {
    closeImageModal();
  }
});

originalImage.addEventListener("load", () => {
  originalDimensions.textContent =
    `${originalImage.naturalWidth} × ${originalImage.naturalHeight}`;
  updateImageView();
});

resultImage.addEventListener("load", updateImageView);
window.addEventListener("resize", updateImageView);

updateImageView();
loadSampleList();
