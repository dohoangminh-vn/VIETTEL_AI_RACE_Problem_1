# 🏗️ Viettel AI Race 2026 — Problem 1: BTS Digital Twin (Novel View Synthesis)

[![Competition](https://img.shields.io/badge/Viettel_AI_Race-2026-blue)](https://airace.viettel.vn)
[![Method](https://img.shields.io/badge/Method-3D_Gaussian_Splatting-green)](https://github.com/graphdeco-inria/gaussian-splatting)
[![Score](https://img.shields.io/badge/Best_Score-68.36-orange)]()
[![Python](https://img.shields.io/badge/Python-3.10+-blue)]()
[![CUDA](https://img.shields.io/badge/CUDA-11.8+-76B900)]()

> **Bài toán:** Xây dựng hệ thống AI có khả năng tái dựng cấu trúc 3D ngầm định của trạm BTS từ tập ảnh drone, và sinh ảnh RGB tại các góc nhìn chưa từng được chụp (Novel View Synthesis).

---

## 📋 Mục lục

- [Tổng quan bài toán](#-tổng-quan-bài-toán)
- [Kiến trúc Pipeline](#-kiến-trúc-pipeline)
- [Thuật toán cốt lõi: 3D Gaussian Splatting](#-thuật-toán-cốt-lõi-3d-gaussian-splatting)
- [Cải tiến kỹ thuật](#-cải-tiến-kỹ-thuật)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [Kết quả thực nghiệm](#-kết-quả-thực-nghiệm)
- [Hướng dẫn chạy](#-hướng-dẫn-chạy)
- [Tài liệu tham khảo](#-tài-liệu-tham-khảo)

---

## 🎯 Tổng quan bài toán

### Mô tả
Cuộc thi yêu cầu thí sinh xây dựng pipeline AI hoàn chỉnh để:
1. **Đầu vào:** Tập 150–300 ảnh RGB chụp drone xung quanh trạm BTS, kèm thông số camera intrinsics, camera poses (COLMAP sparse reconstruction).
2. **Đầu ra:** Sinh 40–70 ảnh RGB tại các góc nhìn mới (novel views) được chỉ định qua file `test_poses.csv`.
3. **Đánh giá:** So sánh ảnh sinh ra với Ground Truth bằng 3 metrics kết hợp.

### Công thức tính điểm

$$\text{Score} = 0.4 \times (1 - \text{LPIPS}) + 0.3 \times \text{SSIM} + 0.3 \times \text{PSNR}_{\text{norm}}$$

Trong đó:
| Metric | Ý nghĩa | Chiều tốt hơn | Trọng số |
|--------|---------|---------------|---------|
| **LPIPS** | Perceptual similarity (deep features) | Càng **thấp** càng tốt | 40% |
| **SSIM** | Structural similarity | Càng **cao** càng tốt | 30% |
| **PSNR** | Peak signal-to-noise ratio | Càng **cao** càng tốt | 30% |

> `PSNR_norm = clamp(PSNR / PSNR_max, 0.0, 1.0)` — PSNR được chuẩn hóa về [0, 1]

### Dữ liệu

| Scene | Loại | Camera Model | Số ảnh train | Số test poses |
|-------|------|-------------|-------------|--------------|
| `bonsai` | Indoor (NeRF Synthetic) | SIMPLE_PINHOLE | ~200 | ~50 |
| `chair` | Indoor (NeRF Synthetic) | SIMPLE_PINHOLE | ~200 | ~50 |
| `HCM0421` | Outdoor (Trạm BTS) | SIMPLE_RADIAL | 150–300 | 40–70 |
| `HCM0539` | Outdoor (Trạm BTS) | SIMPLE_RADIAL | 150–300 | 40–70 |
| `HCM0540` | Outdoor (Trạm BTS) | SIMPLE_RADIAL | 150–300 | 40–70 |
| `HCM0644` | Outdoor (Trạm BTS) | SIMPLE_RADIAL | 150–300 | 40–70 |
| `HCM0674` | Outdoor (Trạm BTS) | SIMPLE_RADIAL | 150–300 | 40–70 |

---

## 🏗️ Kiến trúc Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                    TRAINING PIPELINE (End-to-End)                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │ Dataset  │───▶│ Camera Model │───▶│  Undistort   │              │
│  │ ZIP      │    │ Detection    │    │  (Optional)  │              │
│  └──────────┘    └──────────────┘    └──────┬───────┘              │
│                                             │                       │
│  ┌──────────────────────────────────────────▼───────────────────┐   │
│  │               3D Gaussian Splatting Training                  │   │
│  │  ┌────────────┐  ┌─────────────┐  ┌──────────────────────┐  │   │
│  │  │ SfM Points │  │ Adaptive    │  │ Spherical Harmonics  │  │   │
│  │  │ Init       │──│ Densify &   │──│ Color Optimization   │  │   │
│  │  │ (COLMAP)   │  │ Pruning     │  │ (Degree 3)           │  │   │
│  │  └────────────┘  └─────────────┘  └──────────────────────┘  │   │
│  └──────────────────────────────────────────┬───────────────────┘   │
│                                             │                       │
│  ┌──────────────────────────────────────────▼───────────────────┐   │
│  │               Novel View Rendering                            │   │
│  │  ┌────────────┐  ┌─────────────┐  ┌──────────────────────┐  │   │
│  │  │ Load Test  │  │ Precise     │  │ Redistort            │  │   │
│  │  │ Poses CSV  │──│ Projection  │──│ (Experimental)       │  │   │
│  │  │            │  │ Matrix      │  │                      │  │   │
│  │  └────────────┘  └─────────────┘  └──────────────────────┘  │   │
│  └──────────────────────────────────────────┬───────────────────┘   │
│                                             │                       │
│  ┌──────────────────────────────────────────▼───────────────────┐   │
│  │  submission_round1_v2_optimized.zip                           │   │
│  └──────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Thuật toán cốt lõi: 3D Gaussian Splatting

### Nguyên lý hoạt động

3D Gaussian Splatting (3DGS) biểu diễn một scene 3D dưới dạng tập hợp hàng triệu **ellipsoid Gaussian 3D**, mỗi ellipsoid được mô tả bởi 5 thuộc tính:

| Thuộc tính | Ký hiệu | Mô tả |
|------------|---------|-------|
| **Vị trí** | $\mu \in \mathbb{R}^3$ | Tâm của Gaussian trong không gian 3D |
| **Hiệp phương sai** | $\Sigma \in \mathbb{R}^{3 \times 3}$ | Ma trận xác định hình dạng và hướng (phân rã thành $\Sigma = RSS^TR^T$ với $R$ = quaternion rotation, $S$ = scale) |
| **Độ mờ** | $\alpha \in [0, 1]$ | Mức độ đục/trong suốt |
| **Màu sắc** | $c$ (SH coefficients) | Hệ số Spherical Harmonics bậc 3, cho phép biểu diễn màu phụ thuộc góc nhìn (view-dependent color) |

### Quy trình Rasterization (α-blending)

Khi render một pixel, các Gaussian được sắp xếp theo chiều sâu và tổng hợp theo công thức:

$$C = \sum_{i=1}^{N} c_i \cdot \alpha_i \cdot \prod_{j=1}^{i-1}(1 - \alpha_j)$$

Trong đó:
- $c_i$: màu sắc của Gaussian thứ $i$ tại góc nhìn hiện tại
- $\alpha_i$: trọng số opacity sau khi chiếu 3D Gaussian lên mặt phẳng ảnh (2D Gaussian footprint)

### Quá trình Optimization

```
Iteration 0                    Iteration 7000                  Iteration 20000
(SfM Points Init)            (After Densification)           (Final Convergence)
      ●                        ●●●●●                          ●●●●●●●●●●●
     ● ●                      ●●●●●●●                        ●●●●●●●●●●●●●
    ●   ●         ──────▶     ●●●●●●●●●       ──────▶       ●●●●●●●●●●●●●●●
     ● ●                      ●●●●●●●                        ●●●●●●●●●●●●●
      ●                        ●●●●●                          ●●●●●●●●●●●
  ~50K Gaussians             ~500K Gaussians                ~1M+ Gaussians
```

**Adaptive Density Control (ADC):**
- **Clone:** Khi gradient > threshold nhưng Gaussian nhỏ → nhân đôi và dịch chuyển
- **Split:** Khi gradient > threshold nhưng Gaussian lớn → chia thành 2 Gaussian nhỏ hơn
- **Prune:** Loại bỏ Gaussian có opacity < threshold hoặc quá lớn

### Hyperparameters chính

| Parameter | Giá trị | Ý nghĩa |
|-----------|---------|---------|
| `iterations` | 20,000 | Tổng số vòng lặp tối ưu hóa |
| `densify_grad_threshold` | 0.00018 | Ngưỡng gradient kích hoạt clone/split |
| `densify_until_iter` | 14,000 (70%) | Dừng densification sau bước này |
| `densification_interval` | 70 | Số bước giữa mỗi lần densify |
| `sh_degree` | 3 | Bậc Spherical Harmonics (16 hệ số/kênh) |
| `resolution` | 1 (100%) | Huấn luyện ở độ phân giải gốc |

---

## 🔧 Cải tiến kỹ thuật

### 1. Precise Projection Matrix (`SimpleCamPrecise`)

Pipeline render gốc dùng FoV-based projection — chúng tôi thay bằng **intrinsic-based projection** hỗ trợ đầy đủ `fx, fy, cx, cy` lệch tâm:

```python
def get_projection_matrix_intrinsics(fx, fy, cx, cy, W, H, znear=0.01, zfar=100.0):
    left   = -cx / fx * znear
    right  = (W - cx) / fx * znear
    top    = (H - cy) / fy * znear
    bottom = -cy / fy * znear
    
    P = torch.zeros(4, 4)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    return P
```

**Lý do:** Ma trận chiếu FoV-based giả định `cx = W/2, cy = H/2`, nhưng dữ liệu COLMAP thực tế có principal point lệch tâm. Sử dụng intrinsic-based projection loại bỏ sai lệch 2–5 pixel ở rìa ảnh.

### 2. Camera Model Patching (`SIMPLE_RADIAL` → `PINHOLE`)

Codebase gốc 3DGS chỉ hỗ trợ `PINHOLE` và `SIMPLE_PINHOLE`. Chúng tôi patch `scene/dataset_readers.py` để:

```python
elif intr.model == "SIMPLE_RADIAL" or intr.model == "RADIAL":
    focal_length_x = intr.params[0]
    FovY = focal2fov(focal_length_x, height)
    FovX = focal2fov(focal_length_x, width)
```

### 3. Undistort-Train-Redistort Pipeline (Thử nghiệm)

Phương pháp cải tiến cho các scene ngoài trời (`HCM*`) sử dụng camera `SIMPLE_RADIAL` (có hệ số méo $k \approx 0.008$):

```
Ảnh gốc (bị méo)  ──undistort──▶  Ảnh PINHOLE sạch  ──train──▶  3DGS Model
                                                                       │
                                                                  render test
                                                                       │
Ảnh nộp bài (méo)  ◀──redistort──  Ảnh render PINHOLE sạch  ◀─────────┘
```

**Thuật toán bù méo ngược (Redistortion):**

Cho mô hình méo COLMAP `SIMPLE_RADIAL`:
$$r_d = r_u \cdot (1 + k \cdot r_u^2)$$

Để tìm $r_u$ từ $r_d$, sử dụng **phương pháp Newton-Raphson**:

$$r_u^{(n+1)} = r_u^{(n)} - \frac{k \cdot (r_u^{(n)})^3 + r_u^{(n)} - r_d}{3k \cdot (r_u^{(n)})^2 + 1}$$

Hội tụ sau 5 vòng lặp, vector hóa trên toàn bộ ảnh bằng NumPy.

### 4. Auto-Resume Training

Cơ chế tự động phát hiện checkpoint và tiếp tục huấn luyện khi bị ngắt kết nối:

```python
chkpnts = glob.glob(os.path.join(ckpt_dir, 'chkpnt*.pth'))
iters = [int(os.path.basename(c).replace('chkpnt', '').replace('.pth', '')) for c in chkpnts]
resume_flag = f'--start_checkpoint {ckpt_dir}/chkpnt{max(iters)}.pth' if iters else ""
```

### 5. Distributed Training (7 Colab / 2 Kaggle)

Tối ưu hóa thời gian huấn luyện bằng cách phân tải song song:
- **Google Colab:** 7 tài khoản × 1 scene/tài khoản, chia sẻ checkpoint qua Google Drive
- **Kaggle:** Tối đa 2 session GPU đồng thời, chia nhóm scene theo khối lượng tính toán

---

## 📁 Cấu trúc dự án

```
VIETTEL_AI_RACE/
├── 📄 README.md                              # Báo cáo phân tích (file này)
├── 📄 REPORT.md                              # Báo cáo kỹ thuật chi tiết
│
├── 📓 Notebooks chính
│   ├── Viettel_AI_Race_Kaggle_v2_Optimized.ipynb          # Master notebook Kaggle
│   ├── Viettel_AI_Race_Kaggle_HCM0421_Experimental.ipynb  # Thử nghiệm Undistort-Redistort
│   ├── Viettel_AI_Race_Colab_v2_Optimized.ipynb           # Master notebook Colab
│   └── Viettel_AI_Race_Colab_{scene}.ipynb                # 7 notebooks scene-specific
│
├── 🐍 Scripts hỗ trợ
│   ├── undistort_dataset.py       # Khử méo ảnh SIMPLE_RADIAL → PINHOLE
│   ├── update_notebooks.py        # Tự động tạo 7 notebook từ master
│   ├── analyze_poses.py           # Phân tích phân bố camera poses
│   ├── generate_baseline.py       # Tạo baseline bằng nearest-neighbor
│   └── read_poses_example.py      # Đọc và hiển thị thông số camera
│
├── 📊 Kết quả
│   ├── kết quả nộp lần 1.pdf
│   ├── kết quả train kaggle.pdf
│   ├── kết quả nộp lần train 5 tiếng kaggle.pdf
│   └── kết quả nộp kết hợp.pdf
│
├── 📂 Dữ liệu (không push lên GitHub)
│   ├── bonsai/                    # Scene indoor
│   ├── chair/                     # Scene indoor
│   ├── HCM0421/ ~ HCM0674/       # 5 scenes outdoor (trạm BTS)
│   └── VAI_NVS_DATA_ROUND2.zip   # Dataset gốc (~1.2GB)
│
└── 📄 Tài liệu cuộc thi
    ├── đề bài.pdf
    └── giới thiệu.pdf
```

---

## 📊 Kết quả thực nghiệm

### Lịch sử nộp bài

| # | Phiên bản | Iterations | Điểm số | PSNR | SSIM | LPIPS | Ghi chú |
|---|-----------|-----------|---------|------|------|-------|---------|
| 1 | Baseline (nearest neighbor) | — | 31.53 | 11.25 | 24.02% | 56.06% | Chưa dùng 3DGS |
| 2 | Kaggle 10K (all scenes) | 10,000 | 61.71 | 21.68 | 67.49% | 28.86% | Pipeline v1 |
| 3 | Kaggle 5h (bonsai+chair 20K, HCM 6K) | 20K/6K | 68.10 | 23.29 | 76.68% | 22.20% | Timeout HCM |
| 4 | **Kết hợp (bonsai+chair 20K, HCM 10K)** | 20K/10K | **68.36** | **23.34** | **76.87%** | **21.76%** | ✅ Best score |

### So sánh với bảng xếp hạng

| Hạng | Đội | Điểm |
|------|-----|------|
| 1 | PTITxHUST | 77.73 |
| 2 | Tensara | 77.37 |
| 3 | Hibiscus Company | 77.23 |
| ... | ... | ... |
| — | **Chúng tôi** | **68.36** |

### Phân tích cải thiện qua từng lần

```
Baseline    ████████░░░░░░░░░░░░  31.53
10K iter    ████████████████░░░░  61.71  (+30.18)
20K/6K      ██████████████████░░  68.10  (+6.39)
20K/10K     ██████████████████░░  68.36  (+0.26)   ← Current best
Top 1       ████████████████████  77.73             ← Target
```

---

## 🚀 Hướng dẫn chạy

### Yêu cầu hệ thống
- **GPU:** NVIDIA GPU với ≥ 15GB VRAM (T4/P100/A4000)
- **RAM:** ≥ 16GB
- **CUDA:** 11.8+
- **Python:** 3.10+

### Chạy trên Kaggle (Khuyến nghị)

1. Upload `VAI_NVS_DATA_ROUND2.zip` làm Kaggle Dataset
2. Tạo Kaggle Notebook mới, bật GPU T4 × 2
3. Upload `Viettel_AI_Race_Kaggle_v2_Optimized.ipynb`
4. Chạy tuần tự Cell 1 → Cell 6
5. Tải file `submission_round1_v2_optimized.zip` từ Output

### Chạy song song trên Colab (7 tài khoản)

Xem hướng dẫn chi tiết tại [README_Sync_Instructions.md](README_Sync_Instructions.md).

---

## 📚 Tài liệu tham khảo

1. **3D Gaussian Splatting for Real-Time Radiance Field Rendering**
   - Kerbl, B., Kopanas, G., Leimkühler, T., & Drettakis, G. (2023)
   - ACM Transactions on Graphics (SIGGRAPH 2023)
   - [Paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | [Code](https://github.com/graphdeco-inria/gaussian-splatting)

2. **COLMAP: Structure-from-Motion Revisited**
   - Schönberger, J. L. & Frahm, J.-M. (2016)
   - CVPR 2016

3. **LPIPS: The Unreasonable Effectiveness of Deep Features as a Perceptual Metric**
   - Zhang, R., Isola, P., Efros, A. A., Shechtman, E., & Wang, O. (2018)
   - CVPR 2018

4. **SSIM: Image Quality Assessment**
   - Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004)
   - IEEE Transactions on Image Processing

---

## 📝 License

Dự án này được phát triển cho mục đích thi đấu tại **Viettel AI Race 2026**. Mã nguồn huấn luyện dựa trên [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria & MPII).

---

*Cập nhật lần cuối: 28/07/2026*
