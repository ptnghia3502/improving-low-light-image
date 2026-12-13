# Low-Light Image Preprocessing - Classical DSP

## 1. Yêu cầu

- Python 3.14.0
- Các thư viện:
  - `opencv-python`
  - `numpy`

## 2. Cấu trúc thư mục

Đặt source và ảnh đầu vào theo cấu trúc tương tự:

```text
.improving-low-light-image/
├── images/
│   ├── test01.jpg
│   └── test02.jpg
├── app.py
└── README.md
```

## 3. Cài đặt thư viện

```powershell
python -m pip install opencv-python numpy

# OR
py -m pip install opencv-python numpy
```

## 4. Chạy chương trình

### 4.1. Xử lý ảnh đầu vào, không mô phỏng thêm thiếu sáng

Dùng cách này khi ảnh đầu vào vốn đã là ảnh thiếu sáng thực tế:

```powershell
py .\app.py --input .\images\test01.jpg --output .\output\test01
```

Ví dụ với ảnh thứ hai:

```powershell
py .\app.py --input .\images\test02.jpg --output .\output\test02
```

### 4.2. Mô phỏng ảnh thiếu sáng M1–M5

Dùng khi có ảnh đầu vào làm ảnh tham chiếu (thường là ảnh đủ sáng) và muốn tạo ảnh thiếu sáng tổng hợp:

```powershell
py .\app.py --input .\images\test02.jpg --simulate M3 --output .\output\test02_M3
```

Các mức mô phỏng được cấu hình trong source:

| Mức | α (alpha) | σ đọc (sigma_read) | Mô tả trong source |
|---|---:|---:|---|
| M1 | 0.50 | 1/255 | Thiếu sáng nhẹ |
| M2 | 0.35 | 2/255 | Hoàng hôn |
| M3 | 0.25 | 3/255 | Ban đêm có đèn đường |
| M4 | 0.15 | 4/255 | Đêm sâu / hầm |
| M5 | 0.05 | 6/255 | Thiếu sáng nghiêm trọng |

Thay `M3` bằng `M1`, `M2`, `M4` hoặc `M5` để chọn mức khác.

**Lưu ý:** Không nên dùng `--simulate` để làm tối thêm một ảnh vốn đã rất tối nếu mục tiêu là đánh giá khả năng cải thiện ảnh thiếu sáng thực tế. Khi đó, hãy chạy theo mục 4.1. Khi mô phỏng, chương trình tạo ảnh thiếu sáng từ ảnh đầu vào rồi dùng ảnh mô phỏng đó làm đầu vào cho các baseline B0–B3.

### 4.3. Chọn bộ lọc Denoising

Mặc định chương trình dùng `bilateral`. Có thể chọn một trong ba phương pháp:

```powershell
# Bilateral (mặc định)
py .\app.py --input .\images\test01.jpg --denoiser bilateral --output .\output\bilateral

# Median
py .\app.py --input .\images\test01.jpg --denoiser median --output .\output\median

# Wiener cục bộ xấp xỉ
py .\app.py --input .\images\test01.jpg --denoiser wiener --output .\output\wiener
```

### 4.4. Thay đổi Gamma và seed mô phỏng

Gamma mặc định là `0.6`. Có thể truyền giá trị khác:

```powershell
py .\app.py --input .\images\test01.jpg --gamma 0.5 --output .\output\gamma05
```

Khi mô phỏng, `--seed` mặc định là `42`, giúp tái lập cùng một lần mô phỏng với cùng ảnh, mức và seed:

```powershell
py .\app.py --input .\images\test02.jpg --simulate M3 --seed 42 --output .\output\M3_seed42
```

## 5. Kết quả đầu ra

Ví dụ sau khi chạy với `--output ..\output\test01`:

```text
test01/
├── baselines/
│   ├── B0_no_processing.jpg
│   ├── B1_global_HE.jpg
│   ├── B2_HE_median.jpg
│   └── B3_full_DSP.jpg
├── stages/
│   ├── input.jpg
│   ├── gamma.jpg
│   ├── clahe.jpg
│   ├── denoise_bilateral.jpg
│   └── unsharp.jpg
├── ablation/
│   ├── without_gamma.jpg
│   ├── without_CLAHE.jpg
│   ├── without_denoising.jpg
│   └── without_unsharp.jpg
├── comparison.jpg
└── metrics.txt
```

Nếu có `--simulate`, chương trình tạo thêm thư mục `simulated/` chứa ảnh thiếu sáng tổng hợp.

Ý nghĩa:

| Thành phần | Nội dung |
|---|---|
| `comparison.jpg` | Ảnh ghép Input và các baseline B0–B3 để quan sát nhanh |
| `baselines/` | Ảnh kết quả riêng của từng baseline |
| `stages/` | Ảnh sau từng bước của pipeline B3 |
| `ablation/` | Kết quả khi lần lượt bỏ một bước khỏi pipeline |
| `simulated/` | Ảnh thiếu sáng tổng hợp, chỉ có khi dùng `--simulate` |
| `metrics.txt` | Tham số cấu hình và thời gian xử lý của một lần chạy |

Mở ảnh so sánh trong PowerShell:

```powershell
Invoke-Item .\output\test01\comparison.jpg
```

Mở file thông tin:

```powershell
Get-Content .\output\test01\metrics.txt
```

## 6. Pipeline và baseline trong source

### Pipeline B3

Thứ tự xử lý:

1. **Gamma Correction:** điều chỉnh độ sáng trên kênh Y của YCrCb.
2. **CLAHE:** tăng tương phản cục bộ trên kênh Y.
3. **Denoising:** lọc nhiễu bằng phương pháp đã chọn (`median`, `bilateral` hoặc `wiener`).
4. **Unsharp Masking:** tăng độ sắc nét.

Tham số mặc định trong source:

| Tham số | Giá trị |
|---|---:|
| Gamma | 0.6 |
| CLAHE clipLimit | 2.0 |
| CLAHE tileGridSize | (8, 8) |
| Bilateral d | 7 |
| Bilateral sigmaColor | 35 |
| Bilateral sigmaSpace | 35 |
| Median kernel | 3 × 3 |
| Unsharp sigma | 1.0 |
| Unsharp amount | 0.5 |
| Photon scale k | 55 |

### Baseline

| Baseline | Phương pháp |
|---|---|
| B0 | Không xử lý |
| B1 | Global Histogram Equalization trên kênh Y |
| B2 | B1 + Median 3 × 3 |
| B3 | Gamma → CLAHE → Denoising → Unsharp Masking |

### Ablation

Chương trình tạo thêm bốn biến thể B3, mỗi biến thể bỏ một bước để hỗ trợ đánh giá đóng góp của từng thành phần:

- `without_gamma`
- `without_CLAHE`
- `without_denoising`
- `without_unsharp`

## 7. Lưu ý khi thực nghiệm và viết báo cáo

- Dùng cùng một tập ảnh đầu vào khi so sánh B0–B3.
- Ảnh đầu vào đủ sáng có thể dùng làm ảnh tham chiếu để mô phỏng M1–M5.
- Không mô phỏng thiếu sáng thêm lên ảnh đã tối nếu không chủ đích nghiên cứu trường hợp suy giảm kép.
- Giữ cố định `--seed` khi cần tái lập kết quả mô phỏng.
- Mỗi lần chạy nên dùng một thư mục `--output` riêng để tránh ghi đè kết quả cũ.
- `comparison.jpg` chỉ hỗ trợ đánh giá trực quan; không thay thế các chỉ số định lượng.
- `metrics.txt` hiện chỉ ghi cấu hình và thời gian của một lần chạy. Thời gian này chưa phải benchmark; cần chạy lặp lại và báo cáo trung bình/độ lệch chuẩn nếu dùng trong báo cáo.
- Source hiện chưa tự tính PSNR, SSIM, NIQE, BRISQUE hoặc mAP/Recall. Các chỉ số này cần được bổ sung bằng quy trình đánh giá và dữ liệu tham chiếu/detector phù hợp.
- Mô phỏng được thực hiện trên ảnh sRGB 8-bit với phép tuyến tính hóa gần đúng lũy thừa 2.2; đây không phải mô phỏng RAW hay mô hình hiệu chuẩn của một camera cụ thể.
- Tham số mặc định là cấu hình khởi đầu để thử nghiệm, không phải tham số đã được chứng minh tối ưu.
