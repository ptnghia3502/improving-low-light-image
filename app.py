import base64
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from core import (
    PipelineConfig,
    UltralyticsDetector,
    build_experiment_pipelines,
    load_experiment_config,
)
from core.yolo_dataset import COCO_CATEGORY_IDS, COCO_NAMES


ROOT_DIR = Path(__file__).resolve().parent
MAX_IMAGE_PIXELS = 12_000_000

app = Flask(
    __name__,
    static_folder=str(ROOT_DIR / "client"),
    static_url_path="/client",
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

experiment_config = load_experiment_config(ROOT_DIR / "configs" / "experiment.json")
research_detector = None
STAGE_LABELS = {
    "B0": "B0 · Ảnh gốc",
    "gamma": "Gamma",
    "clahe_y": "CLAHE trên Y",
    "median_denoise": "Median denoise",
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
        "description": "Tăng sáng trên kênh Y, sau đó tăng tương phản cục bộ.",
        "steps": [
            "Chuyển BGR → YCrCb",
            "Gamma trên kênh Y",
            "CLAHE trên kênh Y",
            "Ghép lại Cr/Cb và chuyển về BGR",
        ],
    },
    "B2": {
        "title": "B1 → Median",
        "description": "Bổ sung khử nhiễu Median sau Gamma và CLAHE.",
        "steps": [
            "Thực hiện B1",
            "Median blur trên ảnh RGB/BGR",
            "Đưa ảnh đã khử nhiễu vào YOLO",
        ],
    },
    "B3": {
        "title": "B2 → Unsharp",
        "description": "Bổ sung làm nét để tăng chi tiết biên sau khử nhiễu.",
        "steps": [
            "Thực hiện B2",
            "Gaussian blur để tạo ảnh mờ",
            "Tính phần dư edge = ảnh - ảnh mờ",
            "Cộng phần dư theo hệ số amount",
            "Giới hạn giá trị 0–255 và đưa vào YOLO",
        ],
    },
}


def decode_uploaded_image() -> tuple[np.ndarray | None, tuple[dict[str, str], int] | None]:
    uploaded_file = request.files.get("image")
    if uploaded_file is None or not uploaded_file.filename:
        return None, ({"error": "Vui lòng chọn một ảnh để tải lên."}, 400)

    encoded_image = uploaded_file.read()
    if not encoded_image:
        return None, ({"error": "Tệp ảnh đang trống."}, 400)

    image_bgr = cv2.imdecode(
        np.frombuffer(encoded_image, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image_bgr is None:
        return None, ({"error": "Tệp tải lên không phải ảnh được hỗ trợ."}, 400)

    height, width = image_bgr.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        return None, ({"error": "Ảnh quá lớn. Giới hạn tối đa là 12 megapixel."}, 413)
    return image_bgr, None


def encode_image(image_bgr: np.ndarray) -> str:
    success, output_buffer = cv2.imencode(
        ".jpg",
        image_bgr,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )
    if not success:
        raise RuntimeError("Không thể mã hóa ảnh kết quả.")
    result_data = base64.b64encode(output_buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{result_data}"


def get_research_detector() -> UltralyticsDetector:
    global research_detector
    if research_detector is None:
        research_detector = UltralyticsDetector(
            experiment_config.detector.model,
            imgsz=experiment_config.detector.imgsz,
            confidence_threshold=experiment_config.detector.confidence_threshold,
            nms_iou=experiment_config.detector.nms_iou,
            device=experiment_config.detector.device,
        )
        research_detector.configure_categories(
            [
                {"id": category_id, "name": name}
                for category_id, name in zip(
                    COCO_CATEGORY_IDS,
                    COCO_NAMES,
                    strict=True,
                )
            ]
        )
    return research_detector


def draw_detections(image_bgr: np.ndarray, detections: list) -> np.ndarray:
    result = image_bgr.copy()
    category_names = dict(zip(COCO_CATEGORY_IDS, COCO_NAMES, strict=True))
    for detection in detections:
        left, top, right, bottom = map(int, detection.bbox_xyxy)
        label = (
            f"{category_names.get(detection.category_id, 'object')} "
            f"{detection.confidence:.2f}"
        )
        cv2.rectangle(result, (left, top), (right, bottom), (0, 255, 174), 2)
        cv2.putText(
            result,
            label,
            (left, max(top - 6, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 174),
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


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/research")
def run_research_demo():
    image_bgr, error = decode_uploaded_image()
    if error is not None:
        return jsonify(error[0]), error[1]

    pipeline_config = PipelineConfig(
        id=experiment_config.name,
        gamma=float(experiment_config.pipeline["gamma"]),
        clahe_clip_limit=float(experiment_config.pipeline["clahe_clip_limit"]),
        clahe_tile_grid=tuple(experiment_config.pipeline["clahe_tile_grid"]),
        denoise_kernel=int(experiment_config.pipeline["denoise_kernel"]),
        unsharp_sigma=float(experiment_config.pipeline["unsharp_sigma"]),
        unsharp_amount=float(experiment_config.pipeline["unsharp_amount"]),
    )
    pipelines = build_experiment_pipelines(pipeline_config)

    try:
        detector = get_research_detector()
    except (ImportError, RuntimeError) as error:
        return jsonify({"error": str(error)}), 500

    results = []
    try:
        for config_id, pipeline in pipelines.items():
            started = perf_counter()
            enhanced, stage_outputs, timings = pipeline.apply_with_stage_outputs(
                image_bgr
            )
            preprocessing_ms = (perf_counter() - started) * 1000.0

            inference_started = perf_counter()
            detections = detector.predict(enhanced)
            inference_ms = (perf_counter() - inference_started) * 1000.0
            confidence_mean = (
                float(np.mean([detection.confidence for detection in detections]))
                if detections
                else 0.0
            )
            results.append(
                {
                    "id": config_id,
                    "title": CONFIG_DESCRIPTIONS[config_id]["title"],
                    "description": CONFIG_DESCRIPTIONS[config_id]["description"],
                    "steps": CONFIG_DESCRIPTIONS[config_id]["steps"],
                    "parameters": {
                        "gamma": experiment_config.pipeline["gamma"],
                        "clahe_clip_limit": experiment_config.pipeline[
                            "clahe_clip_limit"
                        ],
                        "clahe_tile_grid": experiment_config.pipeline[
                            "clahe_tile_grid"
                        ],
                        "denoise_kernel": experiment_config.pipeline[
                            "denoise_kernel"
                        ],
                        "unsharp_sigma": experiment_config.pipeline[
                            "unsharp_sigma"
                        ],
                        "unsharp_amount": experiment_config.pipeline[
                            "unsharp_amount"
                        ],
                    },
                    "image": encode_image(draw_detections(enhanced, detections)),
                    "stages": [
                        {
                            "id": STAGE_LABELS.get(stage_id, stage_id),
                            "key": stage_id,
                            "image": encode_image(stage_image),
                            "histogram": image_histogram(stage_image),
                        }
                        for stage_id, stage_image in stage_outputs
                    ],
                    "detection_count": len(detections),
                    "confidence_mean": confidence_mean,
                    "image_statistics": image_statistics(enhanced),
                    "preprocessing_ms": preprocessing_ms,
                    "inference_ms": inference_ms,
                    "end_to_end_ms": preprocessing_ms + inference_ms,
                    "stage_timings_ms": [
                        {
                            "name": timing.name,
                            "milliseconds": timing.milliseconds,
                        }
                        for timing in timings
                    ],
                }
            )
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 500

    return jsonify(
        {
            "width": image_bgr.shape[1],
            "height": image_bgr.shape[0],
            "detector": experiment_config.detector.model,
            "results": results,
            "note": (
                "mAP và Recall cần ground truth; demo này báo cáo số đối tượng, "
                "confidence trung bình và latency theo từng cấu hình."
            ),
        }
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Tệp quá lớn. Giới hạn tải lên là 16 MB."}), 413


if __name__ == "__main__":
    app.run(debug=False)
