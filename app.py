import base64
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from core import ImageProcessor


ROOT_DIR = Path(__file__).resolve().parent
MAX_IMAGE_PIXELS = 12_000_000

app = Flask(
    __name__,
    static_folder=str(ROOT_DIR / "client"),
    static_url_path="/client",
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

image_processor = ImageProcessor()


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/modes")
def get_modes():
    return jsonify({"modes": ImageProcessor.MODES})


@app.post("/api/enhance")
def enhance_image():
    uploaded_file = request.files.get("image")
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify({"error": "Vui lòng chọn một ảnh để tải lên."}), 400

    encoded_image = uploaded_file.read()
    if not encoded_image:
        return jsonify({"error": "Tệp ảnh đang trống."}), 400

    image_bgr = cv2.imdecode(
        np.frombuffer(encoded_image, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image_bgr is None:
        return jsonify({"error": "Tệp tải lên không phải ảnh được hỗ trợ."}), 400

    height, width = image_bgr.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        return jsonify(
            {"error": "Ảnh quá lớn. Giới hạn tối đa là 12 megapixel."}
        ), 413

    try:
        result = image_processor.enhance(image_bgr, request.form.get("mode", ""))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    success, output_buffer = cv2.imencode(
        ".jpg",
        result,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )
    if not success:
        return jsonify({"error": "Không thể mã hóa ảnh kết quả."}), 500

    result_data = base64.b64encode(output_buffer.tobytes()).decode("ascii")
    return jsonify(
        {
            "result": f"data:image/jpeg;base64,{result_data}",
            "width": width,
            "height": height,
        }
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Tệp quá lớn. Giới hạn tải lên là 16 MB."}), 413


if __name__ == "__main__":
    app.run(debug=False)
