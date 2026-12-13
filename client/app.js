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

let selectedFile = null;
let previewUrl = null;

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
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
});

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
});

loadModes();
