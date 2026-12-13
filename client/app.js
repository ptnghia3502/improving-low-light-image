const form = document.querySelector("#enhance-form");
const fileInput = document.querySelector("#image-input");
const modeSelect = document.querySelector("#mode-select");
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
  submitButton.disabled = modeSelect.disabled;
  setStatus(`Đã chọn: ${file.name}`);
}

async function loadModes() {
  try {
    const response = await fetch("/api/modes");
    if (!response.ok) throw new Error("Không tải được danh sách phương pháp.");
    const { modes } = await response.json();

    modeSelect.replaceChildren(
      ...modes.map(({ id, label }) => {
        const option = document.createElement("option");
        option.value = id;
        option.textContent = label;
        return option;
      }),
    );
    modeSelect.value = "gamma_clahe";
    modeSelect.disabled = false;
    submitButton.disabled = !selectedFile;
  } catch (error) {
    setStatus(error.message, true);
  }
}

fileInput.addEventListener("change", () => {
  setSelectedFile(fileInput.files[0]);
});

modeSelect.addEventListener("change", () => {
  resultImage.hidden = true;
  resultPlaceholder.hidden = false;
  resultDimensions.textContent = "";
  updateImageView();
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
  if (!selectedFile || !modeSelect.value) return;

  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("mode", modeSelect.value);

  submitButton.disabled = true;
  setStatus("Đang xử lý ảnh...");
  try {
    const response = await fetch("/api/enhance", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Không thể xử lý ảnh.");

    resultImage.src = payload.result;
    resultImage.hidden = false;
    resultPlaceholder.hidden = true;
    const dimensions = `${payload.width} × ${payload.height}`;
    originalDimensions.textContent = dimensions;
    resultDimensions.textContent = dimensions;
    setStatus("Đã xử lý xong. Chọn phương pháp khác để so sánh.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    submitButton.disabled = !selectedFile || modeSelect.disabled;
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
loadModes();
