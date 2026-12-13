import argparse
import time
from pathlib import Path

import cv2
import numpy as np


# 1. Cấu hình mặc định

DEFAULT_GAMMA = 0.6
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# Các mức mô phỏng theo Bảng 4.2.
# alpha: hệ số suy giảm ánh sáng; sigma_read: độ lệch chuẩn nhiễu đọc.
LOW_LIGHT_LEVELS = {
    "M1": {"alpha": 0.50, "sigma_read": 1 / 255, "description": "Thiếu sáng nhẹ"},
    "M2": {"alpha": 0.35, "sigma_read": 2 / 255, "description": "Hoàng hôn"},
    "M3": {"alpha": 0.25, "sigma_read": 3 / 255, "description": "Ban đêm có đèn đường"},
    "M4": {"alpha": 0.15, "sigma_read": 4 / 255, "description": "Đêm sâu / hầm"},
    "M5": {"alpha": 0.05, "sigma_read": 6 / 255, "description": "Thiếu sáng nghiêm trọng"},
}

PHOTON_SCALE_K = 55.0


# 2. Đọc, chuyển đổi và lưu ảnh

def read_image(image_path: str) -> np.ndarray:
    """Đọc ảnh màu theo thứ tự kênh BGR."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(f"Không thể đọc ảnh: {image_path}")

    return image


def save_image(output_path: Path, image: np.ndarray) -> None:
    """Tạo thư mục nếu cần, rồi lưu ảnh."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), image):
        raise IOError(f"Không thể lưu ảnh: {output_path}")


def srgb_to_linear(image_bgr: np.ndarray) -> np.ndarray:
    """Chuyển sRGB 8-bit sang cường độ tuyến tính bằng lũy thừa 2.2."""
    image = image_bgr.astype(np.float32) / 255.0
    return np.power(image, 2.2)


def linear_to_srgb(image_linear: np.ndarray) -> np.ndarray:
    """Chuyển cường độ tuyến tính về sRGB 8-bit."""
    image_linear = np.clip(image_linear, 0.0, 1.0)
    image_srgb = np.power(image_linear, 1.0 / 2.2)
    return np.clip(np.round(image_srgb * 255.0), 0, 255).astype(np.uint8)


# 3. Mô phỏng ảnh thiếu sáng

def create_illumination_field(height: int, width: int,
                              rng: np.random.Generator) -> np.ndarray:
    """Tạo trường sáng gồm nền suy giảm và năm vùng sáng Gaussian."""
    yy, xx = np.mgrid[0:height, 0:width]
    x = xx / max(width - 1, 1)
    y = yy / max(height - 1, 1)

    # Tạo nền sáng giảm nhẹ từ trên xuống dưới.
    field = 0.75 + 0.25 * (1.0 - y)

    # Đặt năm vùng sáng tại các vị trí định trước.
    light_positions = [
        (0.18, 0.25, 0.10, 0.12),
        (0.48, 0.18, 0.12, 0.10),
        (0.78, 0.30, 0.10, 0.14),
        (0.30, 0.72, 0.14, 0.12),
        (0.76, 0.78, 0.13, 0.11),
    ]

    for cx, cy, sx, sy in light_positions:
        # Dịch nhẹ vị trí nguồn sáng theo seed để tái lập kết quả.
        cx = np.clip(cx + rng.normal(0, 0.015), 0.0, 1.0)
        cy = np.clip(cy + rng.normal(0, 0.015), 0.0, 1.0)

        gaussian = np.exp(
            -0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2)
        )
        field += 0.20 * gaussian

    # Chuẩn hóa để trường sáng có giá trị trung bình bằng 1.
    field = field / max(float(np.mean(field)), 1e-8)

    return field.astype(np.float32)


def simulate_low_light(image_bgr: np.ndarray, level: str,
                       seed: int = 42) -> np.ndarray:
    """Tạo ảnh tối với suy giảm ánh sáng và nhiễu Poisson-Gaussian."""
    if level not in LOW_LIGHT_LEVELS:
        raise ValueError(f"Mức mô phỏng không hợp lệ: {level}. Hãy chọn M1-M5.")

    config = LOW_LIGHT_LEVELS[level]
    alpha = config["alpha"]
    sigma_read = config["sigma_read"]

    rng = np.random.default_rng(seed)

    # Chuyển ảnh sang miền tuyến tính trước khi giảm sáng.
    image_linear = srgb_to_linear(image_bgr)
    height, width = image_linear.shape[:2]

    # Kết hợp trường sáng không đồng nhất với hệ số alpha.
    illumination = create_illumination_field(height, width, rng)
    light_map = alpha * illumination

    # Áp dụng cùng trường sáng lên các kênh màu.
    signal = image_linear * light_map[:, :, np.newaxis]
    signal = np.clip(signal, 0.0, 1.0)

    # Mô phỏng nhiễu photon Poisson.
    photon_expectation = np.clip(PHOTON_SCALE_K * signal, 0.0, None)
    poisson_samples = rng.poisson(photon_expectation).astype(np.float32)
    shot_noisy = poisson_samples / PHOTON_SCALE_K

    # Thêm nhiễu đọc Gaussian trong miền tuyến tính.
    read_noise = rng.normal(
        loc=0.0,
        scale=sigma_read,
        size=signal.shape
    ).astype(np.float32)

    dark_linear = np.clip(shot_noisy + read_noise, 0.0, 1.0)

    return linear_to_srgb(dark_linear)


# 4. Các bước xử lý ảnh

def gamma_correction(image_bgr: np.ndarray,
                     gamma: float = DEFAULT_GAMMA) -> np.ndarray:
    """Điều chỉnh độ sáng trên kênh Y để hạn chế lệch màu."""
    if gamma <= 0:
        raise ValueError("Gamma phải lớn hơn 0.")

    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)

    normalized_y = y_channel.astype(np.float32) / 255.0
    corrected_y = np.power(normalized_y, gamma)
    corrected_y = np.clip(corrected_y * 255.0, 0, 255).astype(np.uint8)

    result = cv2.merge((corrected_y, cr_channel, cb_channel))
    return cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)


def apply_clahe(image_bgr: np.ndarray,
                clip_limit: float = CLAHE_CLIP_LIMIT,
                tile_grid: tuple = CLAHE_TILE_GRID) -> np.ndarray:
    """Tăng tương phản cục bộ trên kênh Y bằng CLAHE."""
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid
    )
    enhanced_y = clahe.apply(y_channel)

    result = cv2.merge((enhanced_y, cr_channel, cb_channel))
    return cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)


def median_denoising(image_bgr: np.ndarray,
                     kernel_size: int = 3) -> np.ndarray:
    """Lọc nhiễu bằng trung vị trong cửa sổ kernel_size."""
    if kernel_size % 2 == 0 or kernel_size < 3:
        raise ValueError("kernel_size của Median phải là số lẻ và >= 3.")

    return cv2.medianBlur(image_bgr, kernel_size)


def bilateral_denoising(image_bgr: np.ndarray) -> np.ndarray:
    """Khử nhiễu bằng Bilateral, giúp giữ lại biên ảnh."""
    return cv2.bilateralFilter(
        image_bgr,
        d=7,
        sigmaColor=35,
        sigmaSpace=35
    )


def wiener_denoising(image_bgr: np.ndarray,
                     noise_variance: float = 0.001) -> np.ndarray:
    """Ước lượng và lọc nhiễu Wiener cục bộ trên từng kênh màu."""
    image = image_bgr.astype(np.float32) / 255.0
    result = np.empty_like(image)

    for channel_index in range(3):
        channel = image[:, :, channel_index]

        # Tính trung bình và bình phương trung bình trong cửa sổ 5x5.
        local_mean = cv2.blur(channel, (5, 5))
        local_mean_square = cv2.blur(channel * channel, (5, 5))

        # Tính phương sai cục bộ.
        local_variance = np.maximum(
            local_mean_square - local_mean * local_mean,
            0.0
        )

        # Tính hệ số lọc, bỏ qua vùng có phương sai gần bằng 0.
        gain = np.zeros_like(local_variance)
        valid = local_variance > 1e-8
        gain[valid] = np.maximum(
            local_variance[valid] - noise_variance, 0.0
        ) / local_variance[valid]

        result[:, :, channel_index] = (
            local_mean + gain * (channel - local_mean)
        )

    return np.clip(result * 255.0, 0, 255).astype(np.uint8)


def denoise(image_bgr: np.ndarray, method: str) -> np.ndarray:
    """Chọn bộ lọc nhiễu cần dùng."""
    if method == "median":
        return median_denoising(image_bgr)
    if method == "bilateral":
        return bilateral_denoising(image_bgr)
    if method == "wiener":
        return wiener_denoising(image_bgr)

    raise ValueError("Denoiser phải là median, bilateral hoặc wiener.")


def unsharp_masking(image_bgr: np.ndarray,
                    sigma: float = 1.0,
                    amount: float = 0.5) -> np.ndarray:
    """Tăng độ nét bằng cách cộng chi tiết ảnh vào ảnh gốc."""
    blurred = cv2.GaussianBlur(
        image_bgr,
        ksize=(0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    image = image_bgr.astype(np.float32)
    sharpened = image + amount * (image - blurred.astype(np.float32))

    return np.clip(sharpened, 0, 255).astype(np.uint8)


# 5. Pipeline, baseline và ablation

def global_histogram_equalization(image_bgr: np.ndarray) -> np.ndarray:
    """Cân bằng histogram toàn cục trên kênh Y (baseline B1)."""
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    equalized_y = cv2.equalizeHist(y)

    result = cv2.merge((equalized_y, cr, cb))
    return cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)


def run_pipeline(image_bgr: np.ndarray,
                 gamma: float = DEFAULT_GAMMA,
                 denoiser: str = "bilateral",
                 use_gamma: bool = True,
                 use_clahe: bool = True,
                 use_denoise: bool = True,
                 use_unsharp: bool = True) -> tuple:
    """Chạy các bước xử lý và trả về ảnh cuối cùng cùng ảnh từng bước."""
    current = image_bgr.copy()
    stages = {"input": current.copy()}

    if use_gamma:
        current = gamma_correction(current, gamma)
        stages["gamma"] = current.copy()

    if use_clahe:
        current = apply_clahe(current)
        stages["clahe"] = current.copy()

    if use_denoise:
        current = denoise(current, denoiser)
        stages[f"denoise_{denoiser}"] = current.copy()

    if use_unsharp:
        current = unsharp_masking(current)
        stages["unsharp"] = current.copy()

    stages["output"] = current.copy()
    return current, stages


def create_baselines(image_bgr: np.ndarray,
                     denoiser: str = "bilateral") -> dict:
    """Tạo bốn ảnh baseline B0-B3 để so sánh."""
    b0 = image_bgr.copy()
    b1 = global_histogram_equalization(image_bgr)
    b2 = median_denoising(b1, kernel_size=3)
    b3, _ = run_pipeline(image_bgr, denoiser=denoiser)

    return {
        "B0_no_processing": b0,
        "B1_global_HE": b1,
        "B2_HE_median": b2,
        "B3_full_DSP": b3,
    }


def create_ablation_results(image_bgr: np.ndarray,
                            denoiser: str = "bilateral") -> dict:
    """Tạo các biến thể B3, mỗi biến thể bỏ một bước xử lý."""
    variants = {
        "without_gamma": {
            "use_gamma": False, "use_clahe": True,
            "use_denoise": True, "use_unsharp": True
        },
        "without_clahe": {
            "use_gamma": True, "use_clahe": False,
            "use_denoise": True, "use_unsharp": True
        },
        "without_denoising": {
            "use_gamma": True, "use_clahe": True,
            "use_denoise": False, "use_unsharp": True
        },
        "without_unsharp": {
            "use_gamma": True, "use_clahe": True,
            "use_denoise": True, "use_unsharp": False
        },
    }

    results = {}

    for name, options in variants.items():
        output, _ = run_pipeline(
            image_bgr,
            denoiser=denoiser,
            **options
        )
        results[name] = output

    return results


# 6. Tạo ảnh so sánh và thông tin thực nghiệm

def create_comparison_image(images: dict,
                            output_path: Path,
                            max_width: int = 480) -> None:
    """Ghép ảnh thành lưới để so sánh; không thay đổi ảnh gốc."""
    if not images:
        return

    panels = []

    for title, image in images.items():
        height, width = image.shape[:2]
        scale = min(max_width / max(width, 1), 1.0)
        resized = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA
        )

        # Thêm tiêu đề cho từng ảnh.
        header = np.full((35, resized.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(
            header,
            title,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA
        )

        panels.append(np.vstack((header, resized)))

    # Căn các ảnh về cùng chiều cao.
    max_height = max(panel.shape[0] for panel in panels)
    normalized_panels = []

    for panel in panels:
        if panel.shape[0] < max_height:
            padding = np.zeros(
                (max_height - panel.shape[0], panel.shape[1], 3),
                dtype=np.uint8
            )
            panel = np.vstack((panel, padding))
        normalized_panels.append(panel)

    # Ghép tối đa ba ảnh trên mỗi hàng.
    rows = []
    for start in range(0, len(normalized_panels), 3):
        row_panels = normalized_panels[start:start + 3]
        rows.append(cv2.hconcat(row_panels))

    # Căn các hàng về cùng chiều rộng.
    max_row_width = max(row.shape[1] for row in rows)
    padded_rows = []

    for row in rows:
        if row.shape[1] < max_row_width:
            padding = np.zeros(
                (row.shape[0], max_row_width - row.shape[1], 3),
                dtype=np.uint8
            )
            row = cv2.hconcat((row, padding))
        padded_rows.append(row)

    save_image(output_path, cv2.vconcat(padded_rows))


def main():
    parser = argparse.ArgumentParser(
        description="Tiền xử lý ảnh thiếu sáng bằng DSP"
    )

    parser.add_argument(
        "--input", required=True,
        help="Đường dẫn ảnh đầu vào"
    )
    parser.add_argument(
        "--output", default="output",
        help="Thư mục lưu kết quả (mặc định: output)"
    )
    parser.add_argument(
        "--simulate", choices=list(LOW_LIGHT_LEVELS.keys()),
        help="Mô phỏng mức thiếu sáng M1-M5 trước khi xử lý"
    )
    parser.add_argument(
        "--denoiser",
        choices=["median", "bilateral", "wiener"],
        default="bilateral",
        help="Bộ lọc trong pipeline B3 (mặc định: bilateral)"
    )
    parser.add_argument(
        "--gamma", type=float, default=DEFAULT_GAMMA,
        help=f"Hệ số gamma (mặc định: {DEFAULT_GAMMA})"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Seed để tái lập nhiễu mô phỏng (mặc định: 42)"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Đọc ảnh nguồn.
    original = read_image(str(input_path))
    working_image = original.copy()

    # Mô phỏng ảnh thiếu sáng nếu được yêu cầu.
    if args.simulate:
        working_image = simulate_low_light(
            original,
            level=args.simulate,
            seed=args.seed
        )
        save_image(
            output_dir / "simulated" / f"{input_path.stem}_{args.simulate}.jpg",
            working_image
        )

    # Tạo baseline và đo thời gian xử lý.
    baseline_images = {}
    baseline_times = {}

    baseline_images["B0_no_processing"] = working_image.copy()
    baseline_times["B0_no_processing"] = 0.0

    start = time.perf_counter()
    baseline_images["B1_global_HE"] = global_histogram_equalization(working_image)
    baseline_times["B1_global_HE"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    baseline_images["B2_HE_median"] = median_denoising(
        baseline_images["B1_global_HE"], kernel_size=3
    )
    baseline_times["B2_HE_median"] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    b3_image, stages = run_pipeline(
        working_image,
        gamma=args.gamma,
        denoiser=args.denoiser
    )
    baseline_times["B3_full_DSP"] = (time.perf_counter() - start) * 1000
    baseline_images["B3_full_DSP"] = b3_image

    # Lưu từng baseline.
    for name, image in baseline_images.items():
        save_image(output_dir / "baselines" / f"{name}.jpg", image)

    # Lưu ảnh sau từng bước của pipeline B3.
    for name, image in stages.items():
        save_image(output_dir / "stages" / f"{name}.jpg", image)

    # Tạo các biến thể ablation.
    ablation_images = create_ablation_results(
        working_image,
        denoiser=args.denoiser
    )

    for name, image in ablation_images.items():
        save_image(output_dir / "ablation" / f"{name}.jpg", image)

    # Tạo ảnh tổng hợp để so sánh.
    comparison_images = {
        "Input": working_image,
        "B0": baseline_images["B0_no_processing"],
        "B1 - HE": baseline_images["B1_global_HE"],
        "B2 - HE + Median": baseline_images["B2_HE_median"],
        "B3 - Full DSP": baseline_images["B3_full_DSP"],
    }
    create_comparison_image(
        comparison_images,
        output_dir / "comparison.jpg"
    )

    # Ghi cấu hình và thời gian để hỗ trợ tái lập thực nghiệm.
    metrics_path = output_dir / "metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as file:
        file.write("LOW-LIGHT DSP EXPERIMENT CONFIGURATION\n")
        file.write("=====================================\n")
        file.write(f"Input: {input_path}\n")
        file.write(f"Image size: {working_image.shape[1]}x{working_image.shape[0]}\n")
        file.write(f"Simulation level: {args.simulate or 'None'}\n")
        file.write(f"Random seed: {args.seed}\n")
        file.write(f"Gamma: {args.gamma}\n")
        file.write(f"CLAHE clipLimit: {CLAHE_CLIP_LIMIT}\n")
        file.write(f"CLAHE tileGridSize: {CLAHE_TILE_GRID}\n")
        file.write(f"Denoiser: {args.denoiser}\n")
        file.write("Unsharp sigma: 1.0\n")
        file.write("Unsharp amount: 0.5\n\n")
        file.write("Processing time (ms, single run; not a benchmark):\n")

        for name, elapsed_ms in baseline_times.items():
            file.write(f"{name}: {elapsed_ms:.3f} ms\n")

        file.write("\n")
        file.write(
            "Note: Run repeated measurements and report mean/std for research.\n"
        )
        file.write(
            "Detection metrics (mAP/Recall) require a fixed detector and labels.\n"
        )

    print("\nDa xu ly xong!")
    print(f"Thu muc ket qua: {output_dir.resolve()}")
    print(f"Anh so sanh: {(output_dir / 'comparison.jpg').resolve()}")
    print(f"Thong tin tham so: {metrics_path.resolve()}")
    print("\nThoi gian xu ly mot lan (chi tham khao):")

    for name, elapsed_ms in baseline_times.items():
        print(f"  {name:20s}: {elapsed_ms:.3f} ms")


if __name__ == "__main__":
    main()
