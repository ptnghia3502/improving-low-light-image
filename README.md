# Low-Light Image Enhancer

Repository gồm hai luồng:

- **Demo web:** tải ảnh lên và so sánh ảnh trước/sau.
- **Research pipeline:** sinh dữ liệu thiếu sáng, chạy YOLO pretrained trên B0–B3, đo mAP/Recall/latency và lưu kết quả tái lập.

## Yêu cầu

- Python 3.10+
- Demo và nghiên cứu: `requirements.txt`

## Cài đặt

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

## Chạy demo web

```powershell
py .\app.py
```

Mở [http://127.0.0.1:5000](http://127.0.0.1:5000).

Nút **Thực hiện thí nghiệm B0–B3** chạy cùng một ảnh qua toàn bộ
pipeline:

- B0: ảnh gốc.
- B1: Gamma → CLAHE.
- B2: B1 → Median.
- B3: B2 → Unsharp.

UI hiển thị ảnh trước/sau, histogram và các số liệu của từng cấu hình:
số đối tượng, confidence trung bình, latency, độ sáng trung bình và độ tương phản.
Demo theo từng ảnh không tính
mAP hoặc Recall vì không có ground truth; các chỉ số đó được tính bởi batch
pipeline từ manifest có annotation.

Ảnh upload tối đa 16 MB và 12 megapixel; xử lý trong bộ nhớ và không lưu trên máy chủ.

## Cấu trúc source

```text
├── app.py                 # Demo Flask
├── configs/
│   └── experiment.json    # Cấu hình thí nghiệm khóa
├── core/
│   ├── benchmark.py       # Median/p95 latency
│   ├── config.py          # Load cấu hình
│   ├── datasets.py        # Split không rò rỉ
│   ├── detection.py       # YOLO adapter
│   ├── enhancers.py       # DSP và B0-B3
│   ├── evaluation.py      # mAP/Recall
│   ├── exdark.py          # Loader VOC ExDark
│   ├── experiment.py      # Runner thí nghiệm
│   └── simulation.py      # Poisson-Gaussian
├── client/
│   ├── index.html
│   ├── app.js
│   └── styles.css
└── requirements*.txt
```

`results/`, checkpoint YOLO và model artifact được bỏ qua Git.
