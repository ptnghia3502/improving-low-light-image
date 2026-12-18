# Improving Low-Light Image — DSP Preprocessing & Object Detection

Ứng dụng demo và bộ mã nguồn thực nghiệm cho đề tài DSP501: **Đánh giá có đối chứng ảnh hưởng của chuỗi tiền xử lý tín hiệu ảnh cổ điển (`B0–B3`) đến bài toán phát hiện đối tượng (YOLO) trong điều kiện thiếu sáng**.

## Kiến trúc thực nghiệm `B0–B3`

Mọi biến thể dùng chung một bộ phát hiện cố định (`yolo26s.pt`, không huấn luyện lại, cố định `imgsz`, `conf`, `nms_iou`) để cô lập tác động của tiền xử lý trên kênh độ sáng `Y` (`YCrCb`):

- **B0**: Ảnh thiếu sáng gốc → YOLO (baseline).
- **B1**: Hiệu chỉnh Gamma (`Y' = Y^γ`, giữ nguyên `Cr, Cb`) + CLAHE cục bộ trên kênh `Y` → YOLO.
- **B2**: `B1` + Khử nhiễu chọn lọc (`median 3×3`, `bilateral`, hoặc `wiener`) trên kênh `Y` → YOLO.
- **B3**: `B2` + Làm nét Unsharp Masking trên kênh `Y` → YOLO.

## Chạy Demo Web (Flask)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Mở `http://127.0.0.1:5000`:
- Hỗ trợ ảnh mẫu sẵn (`/api/samples` từ `images-test/`) hoặc tải ảnh lên (tối đa `32 MB`; ảnh trên `4 MP` được tự động giảm về `2.5 MP`, chặn ảnh trên `64 MP`).
- Trả về 4 kết quả `B0–B3` lossless PNG, số đối tượng, độ tin cậy trung bình, bảng thời gian tiền xử lý / suy luận / tổng độ trễ (đã warm-up detector trước lượt chạy đầu), cùng ảnh phổ **FFT 2D** và chỉ số **HF Energy Ratio** cho từng bước.
- Có thể đặt biến môi trường `DEMO_IMGSZ=640` khi demo trên CPU để tăng tốc suy luận mà không sửa `configs/experiment.json`.

## Chạy Thực nghiệm Batch (`SYN` & `ExDark`)

1. **Tạo `manifest.jsonl` có tái lập** (tự động chia split theo `source_id` trước khi sinh biến thể để tránh rò rỉ dữ liệu):

```bash
# Sinh tập SYN (quét alpha + kịch bản S1-S5, giữ cố định trường chiếu sáng F(p) trên mỗi ảnh nguồn)
python scripts/prepare_manifest.py --source yolo --config configs/experiment.json --images-dir <images_dir> --labels-dir <labels_dir> --output-dir runs/syn_data

# Tạo manifest ExDark (tập kiểm thử ảnh tối thực tế, chỉ giữ các lớp ánh xạ sang COCO)
python scripts/prepare_manifest.py --source exdark --annotations-dir <voc_xml_dir> --images-dir <exdark_images_dir> --output-dir runs/exdark_data
```

2. **Chạy đánh giá batch `B0–B3`** (`mAP@0.5:0.95`, `ΔmAP`, paired bootstrap 95% CI, `Recall@conf`, `PSNR/SSIM` phụ trợ khi có ảnh tham chiếu, median/p95 latency, và tóm tắt đường cong độ sáng):

```bash
python scripts/run_experiment.py --config configs/experiment.json --manifest runs/syn_data/manifest.jsonl --output runs/syn_eval --splits test
```

## Kiểm thử (Unit Tests)

```bash
python -m unittest discover -s tests -v
```

## Cấu trúc thư mục

```text
improving-low-light-image/
├── app.py                        # Flask API + demo B0–B3 (warm-up detector, FFT 2D, /api/samples)
├── configs/experiment.json       # Tham số khóa cho mô phỏng, pipeline B0–B3, detector, benchmark
├── core/
│   ├── enhancers.py              # GammaClaheYEnhancer, Median/Bilateral/Wiener, Unsharp, B0–B3
│   ├── diagnostics.py            # Phổ FFT 2D & chỉ số High-Frequency Energy Ratio
│   ├── simulation.py             # Mô phỏng thiếu sáng Poisson-Gaussian trong tuyến tính + trường F(p)
│   ├── detection.py              # Wrapper UltralyticsDetector + synchronize()
│   ├── evaluation.py             # mAP@0.5:0.95, Recall, brightness curve, PSNR/SSIM, Bootstrap CI
│   ├── benchmark.py              # Đo độ trễ median & p95 theo từng giai đoạn
│   ├── experiment.py             # Bộ chạy đối chứng B0–B3 theo manifest.jsonl
│   ├── datasets.py               # Chia split theo source_id (không rò rỉ)
│   ├── yolo_dataset.py           # Nạp tập nguồn định dạng YOLO
│   └── exdark.py                 # Nạp ExDark VOC XML & ánh xạ sang COCO
├── scripts/
│   ├── prepare_manifest.py       # CLI sinh manifest.jsonl cho SYN và ExDark
│   └── run_experiment.py         # CLI chạy batch thực nghiệm B0–B3
├── client/                       # Giao diện web demo (HTML/CSS/JS)
├── images-test/                  # Ảnh kiểm thử mẫu cho demo
└── tests/test_pipeline_and_eval.py
```
