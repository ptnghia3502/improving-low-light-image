# Low-Light Image Enhancer

Ứng dụng web nhỏ để tải ảnh lên, thử các phương pháp cải thiện ảnh thiếu sáng và so sánh ảnh gốc với kết quả.

## Yêu cầu

- Python 3.9+
- Các thư viện trong `requirements.txt`

## Cài đặt và chạy

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py .\app.py
```

Mở [http://127.0.0.1:5000](http://127.0.0.1:5000) trên trình duyệt. `app.py` là điểm chạy ứng dụng; Flask phục vụ giao diện và API xử lý ảnh.

## Chọn phương pháp

- **Làm sáng (Gamma):** tăng độ sáng trên kênh độ chói, hạn chế biến đổi màu.
- **Tăng tương phản cục bộ (CLAHE):** làm rõ chi tiết ở từng vùng ảnh.
- **Làm sáng + tăng tương phản:** chạy Gamma rồi CLAHE.
- **Toàn bộ pipeline:** Gamma → CLAHE → khử nhiễu Bilateral → Unsharp Masking.

Ảnh được tải lên qua `/api/enhance`, xử lý trong bộ nhớ và không lưu vào máy chủ. Kích thước upload tối đa là 16 MB; ảnh tối đa 12 megapixel.

## Phóng to và di chuyển ảnh

Dùng nút `+`/`−` hoặc cuộn chuột trên ảnh để phóng to/thu nhỏ. Khi đã zoom, kéo ảnh để xem vùng khác; thao tác pan được đồng bộ giữa ảnh gốc và kết quả. Nút **Đặt lại** đưa ảnh về khung nhìn ban đầu.

## Cấu trúc source

```text
├── app.py                 # Điểm chạy Flask và API
├── core/
│   ├── __init__.py
│   └── enhancers.py       # Các lớp tăng sáng, tương phản, khử nhiễu và làm nét
├── client/
│   ├── index.html         # Giao diện tải ảnh và so sánh trước/sau
│   ├── app.js             # Upload ảnh và gọi API
│   └── styles.css
└── requirements.txt
```
