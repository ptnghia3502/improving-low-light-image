import base64
import os
import threading
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from core import (
    PipelineConfig,
    UltralyticsDetector,
    compute_fft2_and_hf_ratio,
    load_experiment_config,
    run_experiment_pipelines_sequential,
)
from core.yolo_dataset import COCO_CATEGORY_IDS, COCO_NAMES


ROOT_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT_DIR / "images-test"
PROTOTYPE_DIR = ROOT_DIR / "prototype"
MAX_IMAGE_PIXELS = 4_000_000
MAX_DECODE_PIXELS = 64_000_000
AUTO_RESIZE_TARGET_PIXELS = 2_500_000
ALLOWED_SAMPLE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(
    __name__,
    static_folder=str(ROOT_DIR / "client"),
    static_url_path="/client",
)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

experiment_config = load_experiment_config(ROOT_DIR / "configs" / "experiment.json")
research_detector = None
_detector_lock = threading.Lock()

STAGE_LABELS = {
    "B0": "B0 · Ảnh gốc",
    "gamma_clahe_y": "Gamma + CLAHE (Y)",
    "median_denoise": "Median denoise",
    "bilateral_denoise": "Bilateral denoise",
    "wiener_denoise": "Wiener denoise",
    "unsharp_mask": "Unsharp masking",
}

CONFIG_DESCRIPTIONS = {
    "B0": {
        "title": "Ảnh gốc",
        "description": "Không áp dụng tiền xử lý DSP.",
        "steps": ["Đọc ảnh BGR", "Chuyển trực tiếp sang YOLO"],
    },
    "B1": {
        "title": "Gamma → CLAHE",
        "description": "Tăng sáng bằng Gamma (LUT) và tăng tương phản cục bộ CLAHE trên kênh Y.",
        "steps": [
            "Chuyển BGR → YCrCb (1 lượt)",
            "Gamma LUT trên kênh Y",
            "CLAHE trên kênh Y",
            "Ghép lại Cr/Cb và chuyển về BGR",
        ],
    },
    "B2": {
        "title": "B1 → Khử nhiễu",
        "description": "Bổ sung bộ lọc khử nhiễu cố định đã chọn sau Gamma và CLAHE.",
        "steps": [
            "Thực hiện B1",
            "Áp dụng bộ lọc khử nhiễu cố định",
            "Đưa ảnh đã khử nhiễu vào YOLO",
        ],
    },
    "B3": {
        "title": "B2 → Unsharp",
        "description": "Bổ sung làm nét Unsharp masking để nhấn chi tiết biên sau khử nhiễu.",
        "steps": [
            "Thực hiện B2",
            "Gaussian blur để tạo ảnh mờ",
            "Tính phần dư D = I - G_σ * I",
            "Cộng lại I + λ · D và đưa vào YOLO",
        ],
    },
}


def decode_uploaded_image() -> tuple[np.ndarray | None, tuple[int, int] | None, tuple[dict[str, str], int] | None]:
    uploaded_file = request.files.get("image")
    if uploaded_file is not None and uploaded_file.filename:
        encoded_image = uploaded_file.read()
        if not encoded_image:
            return None, None, ({"error": "Tệp ảnh đang trống."}, 400)
    else:
        sample_name = (request.form.get("sample") or "").strip()
        if not sample_name:
            return None, None, ({"error": "Vui lòng chọn một ảnh để tải lên."}, 400)
        safe_name = Path(sample_name).name
        sample_path = SAMPLES_DIR / safe_name
        if (
            not sample_path.is_file()
            or sample_path.suffix.lower() not in ALLOWED_SAMPLE_EXTS
        ):
            return None, None, ({"error": f"Không tìm thấy ảnh mẫu: {safe_name}"}, 404)
        encoded_image = sample_path.read_bytes()

    image_bgr = cv2.imdecode(
        np.frombuffer(encoded_image, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image_bgr is None:
        return None, None, ({"error": "Tệp tải lên không phải ảnh được hỗ trợ."}, 400)

    height, width = image_bgr.shape[:2]
    pixels = height * width
    if pixels > MAX_DECODE_PIXELS:
        return None, None, ({"error": "Ảnh quá lớn (vượt quá 64 megapixel)."}, 413)

    resized_from: tuple[int, int] | None = None
    if pixels > MAX_IMAGE_PIXELS:
        scale = (AUTO_RESIZE_TARGET_PIXELS / float(pixels)) ** 0.5
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        resized_from = (width, height)
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return image_bgr, resized_from, None


def encode_image(image_bgr: np.ndarray) -> str:
    # Compression level 1 stays 100% lossless PNG while encoding ~3-4x faster.
    success, output_buffer = cv2.imencode(
        ".png",
        image_bgr,
        [cv2.IMWRITE_PNG_COMPRESSION, 1],
    )
    if not success:
        raise RuntimeError("Không thể mã hóa ảnh PNG kết quả.")
    result_data = base64.b64encode(output_buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{result_data}"


def _demo_imgsz() -> int:
    raw = os.environ.get("DEMO_IMGSZ")
    if raw is None or not raw.strip():
        return experiment_config.detector.imgsz
    value = int(raw)
    if value <= 0:
        raise ValueError("DEMO_IMGSZ must be a positive integer.")
    return value


def get_research_detector() -> UltralyticsDetector:
    global research_detector
    with _detector_lock:
        if research_detector is None:
            detector = UltralyticsDetector(
                experiment_config.detector.model,
                imgsz=_demo_imgsz(),
                confidence_threshold=experiment_config.detector.confidence_threshold,
                nms_iou=experiment_config.detector.nms_iou,
                device=experiment_config.detector.device,
                ap_confidence_threshold=experiment_config.detector.ap_confidence_threshold,
                # Demo counts physical objects: suppress car/truck duplicates on the same box.
                # Batch mAP evaluation keeps COCO-standard class-aware NMS.
                agnostic_nms=True,
            )
            detector.configure_categories(
                [
                    {"id": category_id, "name": name}
                    for category_id, name in zip(
                        COCO_CATEGORY_IDS,
                        COCO_NAMES,
                        strict=True,
                    )
                ]
            )
            # Run a single dummy warm-up pass so B0 inference latency is not skewed
            # by cold-start YOLO runtime/JIT initialization on the first demo request.
            detector.predict(np.zeros((256, 256, 3), dtype=np.uint8))
            detector.synchronize()
            research_detector = detector
        return research_detector


def draw_detections(image_bgr: np.ndarray, detections: list) -> np.ndarray:
    result = image_bgr.copy()
    category_names = dict(zip(COCO_CATEGORY_IDS, COCO_NAMES, strict=True))
    box_color = (0, 255, 174)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    for detection in detections:
        left, top, right, bottom = map(int, detection.bbox_xyxy)
        label = (
            f"{category_names.get(detection.category_id, 'object')} "
            f"{detection.confidence:.2f}"
        )
        cv2.rectangle(result, (left, top), (right, bottom), box_color, 2)
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
        label_top = top - text_h - baseline - 4
        if label_top < 0:
            label_top = top
        label_bottom = label_top + text_h + baseline + 4
        cv2.rectangle(
            result,
            (left, label_top),
            (left + text_w + 6, label_bottom),
            (20, 24, 32),
            cv2.FILLED,
        )
        cv2.putText(
            result,
            label,
            (left + 3, label_bottom - baseline - 2),
            font,
            font_scale,
            box_color,
            1,
            cv2.LINE_AA,
        )
    return result


def image_histogram(image_bgr: np.ndarray) -> dict[str, list[int]]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).reshape(-1)
    return {
        "bins": list(range(256)),
        "values": [int(value) for value in histogram],
    }


def image_statistics(image_bgr: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return {
        "brightness_mean": float(gray.mean()),
        "contrast_std": float(gray.std()),
    }


DEMO_DENOISE_METHODS = ("median", "bilateral", "wiener")
DEMO_DENOISE_KERNELS = (3, 5, 7)


def _read_denoise_overrides() -> tuple[str | None, int | None, str | None]:
    """Optional demo-only overrides from the form; empty values fall back to the config."""
    method = (request.form.get("denoise_method") or "").strip().lower() or None
    kernel_raw = (request.form.get("denoise_kernel") or "").strip()
    if method is not None and method not in DEMO_DENOISE_METHODS:
        return None, None, f"Bộ lọc khử nhiễu không hợp lệ: {method}"
    kernel: int | None = None
    if kernel_raw:
        try:
            kernel = int(kernel_raw)
        except ValueError:
            return None, None, f"Kích thước kernel không hợp lệ: {kernel_raw}"
        if kernel not in DEMO_DENOISE_KERNELS:
            return None, None, f"Kích thước kernel không hợp lệ: {kernel_raw}"
    return method, kernel, None


def _build_pipeline_config(
    denoise_method: str | None = None,
    denoise_kernel: int | None = None,
) -> PipelineConfig:
    pipe = experiment_config.pipeline
    return PipelineConfig(
        id=experiment_config.name,
        gamma=float(pipe["gamma"]),
        clahe_clip_limit=float(pipe["clahe_clip_limit"]),
        clahe_tile_grid=tuple(pipe["clahe_tile_grid"]),
        denoise_method=denoise_method or str(pipe.get("denoise_method", "median")),
        denoise_kernel=denoise_kernel or int(pipe["denoise_kernel"]),
        bilateral_diameter=int(pipe.get("bilateral_diameter", 7)),
        bilateral_sigma_color=float(pipe.get("bilateral_sigma_color", 35.0)),
        bilateral_sigma_space=float(pipe.get("bilateral_sigma_space", 35.0)),
        wiener_noise_var=pipe.get("wiener_noise_var"),
        unsharp_sigma=float(pipe["unsharp_sigma"]),
        unsharp_amount=float(pipe["unsharp_amount"]),
    )


def _applied_parameters(config_id: str, cfg: PipelineConfig) -> dict[str, Any]:
    if config_id == "B0":
        return {}
    params: dict[str, Any] = {
        "gamma": cfg.gamma,
        "clahe_clip_limit": cfg.clahe_clip_limit,
        "clahe_tile_grid": list(cfg.clahe_tile_grid),
    }
    if config_id in ("B2", "B3"):
        params["denoise_method"] = cfg.denoise_method
        if cfg.denoise_method == "median":
            params["denoise_kernel"] = cfg.denoise_kernel
        elif cfg.denoise_method == "bilateral":
            params["bilateral_diameter"] = cfg.bilateral_diameter
            params["bilateral_sigma_color"] = cfg.bilateral_sigma_color
            params["bilateral_sigma_space"] = cfg.bilateral_sigma_space
        elif cfg.denoise_method == "wiener":
            params["denoise_kernel"] = cfg.denoise_kernel
            params["wiener_noise_var"] = cfg.wiener_noise_var
    if config_id == "B3":
        params["unsharp_sigma"] = cfg.unsharp_sigma
        params["unsharp_lambda"] = cfg.unsharp_amount
    return params


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/samples")
def list_samples():
    samples: list[dict[str, str]] = []
    if SAMPLES_DIR.is_dir():
        for path in sorted(SAMPLES_DIR.iterdir()):
            if path.is_file() and path.suffix.lower() in ALLOWED_SAMPLE_EXTS:
                samples.append({"name": path.name, "url": f"/api/samples/{path.name}"})
    return jsonify({"samples": samples})


@app.get("/prototype")
@app.get("/prototype/")
@app.get("/prototype/<path:filename>")
def prototype(filename: str = "low_light_processing_lab.html"):
    safe_name = Path(filename).name
    prototype_path = PROTOTYPE_DIR / safe_name
    if not prototype_path.is_file():
        return jsonify({"error": "Không tìm thấy prototype."}), 404
    return send_from_directory(PROTOTYPE_DIR, safe_name)


@app.get("/api/samples/<path:filename>")
def get_sample(filename: str):
    safe_name = Path(filename).name
    sample_path = SAMPLES_DIR / safe_name
    if not sample_path.is_file() or sample_path.suffix.lower() not in ALLOWED_SAMPLE_EXTS:
        return jsonify({"error": "Không tìm thấy ảnh mẫu."}), 404
    return send_from_directory(SAMPLES_DIR, safe_name)


@app.post("/api/research")
def run_research_demo():
    denoise_method, denoise_kernel, override_error = _read_denoise_overrides()
    if override_error is not None:
        return jsonify({"error": override_error}), 400

    image_bgr, resized_from, error = decode_uploaded_image()
    if error is not None:
        return jsonify(error[0]), error[1]

    pipeline_config = _build_pipeline_config(denoise_method, denoise_kernel)

    try:
        detector = get_research_detector()
    except (ImportError, RuntimeError) as error:
        return jsonify({"error": str(error)}), 500

    seq_outputs = run_experiment_pipelines_sequential(image_bgr, pipeline_config)
    results = []
    try:
        for config_id in ("B0", "B1", "B2", "B3"):
            enhanced, preprocessing_ms, timings = seq_outputs[config_id]

            detector.synchronize()
            inference_started = perf_counter()
            detections = detector.predict(enhanced)
            detector.synchronize()
            inference_ms = (perf_counter() - inference_started) * 1000.0
            confidence_mean = (
                float(np.mean([detection.confidence for detection in detections]))
                if detections
                else 0.0
            )
            fft2_bgr, hf_ratio = compute_fft2_and_hf_ratio(enhanced, max_side=512)
            entry: dict[str, Any] = {
                "id": config_id,
                "title": CONFIG_DESCRIPTIONS[config_id]["title"],
                "description": CONFIG_DESCRIPTIONS[config_id]["description"],
                "steps": CONFIG_DESCRIPTIONS[config_id]["steps"],
                "parameters": _applied_parameters(config_id, pipeline_config),
                "image": encode_image(draw_detections(enhanced, detections)),
                "histogram": image_histogram(enhanced),
                "fft2": encode_image(fft2_bgr),
                "high_freq_energy_ratio": hf_ratio,
                "detection_count": len(detections),
                "confidence_mean": confidence_mean,
                "image_statistics": image_statistics(enhanced),
                "preprocessing_ms": preprocessing_ms,
                "inference_ms": inference_ms,
                "end_to_end_ms": preprocessing_ms + inference_ms,
                "stage_timings_ms": [
                    {
                        "name": STAGE_LABELS.get(timing.name, timing.name),
                        "milliseconds": timing.milliseconds,
                    }
                    for timing in timings
                ],
            }
            if config_id in ("B0", "B3"):
                entry["clean_image"] = encode_image(enhanced)
            results.append(entry)
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 500

    return jsonify(
        {
            "width": image_bgr.shape[1],
            "height": image_bgr.shape[0],
            "resized_from": list(resized_from) if resized_from is not None else None,
            "detector": experiment_config.detector.model,
            "results": results,
            "note": (
                "mAP và Recall cần ground truth; demo này báo cáo số đối tượng, "
                "confidence trung bình, phổ Fourier 2D và latency theo từng cấu hình (PNG lossless)."
            ),
        }
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Tệp quá lớn. Giới hạn tải lên là 32 MB."}), 413


if __name__ == "__main__":
    app.run(debug=False)
