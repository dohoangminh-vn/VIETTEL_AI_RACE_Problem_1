# 🏗️ Viettel AI Race 2026 — BTS Digital Twin (Novel View Synthesis)

[![Score](https://img.shields.io/badge/Best_Score-68.67-orange)]()
[![Target](https://img.shields.io/badge/Target-77+-brightgreen)]()
[![Method](https://img.shields.io/badge/Method-3D_Gaussian_Splatting-blue)](https://github.com/graphdeco-inria/gaussian-splatting)

> Xây dựng hệ thống AI tái dựng 3D trạm BTS từ ảnh drone và sinh ảnh tại các góc nhìn mới.

## 📋 Mục lục
- [1. Tổng quan bài toán](#1-tổng-quan-bài-toán)
- [2. Nghiên cứu thuật toán](#2-nghiên-cứu-thuật-toán)
- [3. Phân tích các phương pháp cải tiến](#3-phân-tích-các-phương-pháp-cải-tiến)
- [4. Chiến lược đề xuất](#4-chiến-lược-đề-xuất-68--77)
- [5. Pipeline hiện tại](#5-pipeline-hiện-tại)
- [6. Kết quả thực nghiệm](#6-kết-quả-thực-nghiệm)
- [7. Cấu trúc dự án](#7-cấu-trúc-dự-án)
- [8. Tài liệu tham khảo](#8-tài-liệu-tham-khảo)

---

## 1. Tổng quan bài toán

### Mô tả
- **Đầu vào:** 150–300 ảnh RGB drone + COLMAP sparse reconstruction (cameras.bin, images.bin, points3D.bin)
- **Đầu ra:** 40–70 ảnh RGB tại novel view poses (test_poses.csv)
- **Đánh giá:** So sánh với Ground Truth

### Công thức tính điểm
$$\text{Score} = 0.4 \times (1 - \text{LPIPS}) + 0.3 \times \text{SSIM} + 0.3 \times \frac{\text{PSNR}}{\text{PSNR}_{max}}$$

| Metric | Trọng số | Ý nghĩa | Chiều tốt |
|--------|---------|---------|-----------|
| LPIPS | **40%** | Perceptual similarity (deep features) | Thấp hơn ↓ |
| SSIM | 30% | Structural similarity | Cao hơn ↑ |
| PSNR | 30% | Pixel-level accuracy | Cao hơn ↑ |

> **Nhận xét:** LPIPS chiếm tỷ trọng lớn nhất → cần ưu tiên **perceptual quality** hơn pixel accuracy.

### Dữ liệu

| Scene | Camera Model | Đặc điểm |
|-------|-------------|----------|
| `bonsai`, `chair` | SIMPLE_PINHOLE | Indoor, không méo |
| `HCM0421`–`HCM0674` | SIMPLE_RADIAL (k≈0.008) | Outdoor BTS, có méo ống kính |

---

## 2. Nghiên cứu thuật toán

### 2.1 3D Gaussian Splatting (Baseline)

**Paper:** *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"*
— Kerbl et al., SIGGRAPH 2023 ([repo](https://github.com/graphdeco-inria/gaussian-splatting))

**Nguyên lý:** Biểu diễn scene bằng tập hợp hàng triệu Gaussian 3D, mỗi Gaussian có:
- Vị trí $\mu \in \mathbb{R}^3$, hiệp phương sai $\Sigma = RSS^TR^T$
- Opacity $\alpha \in [0,1]$, màu sắc (Spherical Harmonics bậc 3)

**Rendering (α-blending):**
$$C(\mathbf{x}) = \sum_{i=1}^{N} c_i \cdot \alpha_i \cdot G'_i(\mathbf{x}) \cdot \prod_{j=1}^{i-1}(1 - \alpha_j \cdot G'_j(\mathbf{x}))$$

**Loss:** $\mathcal{L} = (1-\lambda)\mathcal{L}_1 + \lambda \mathcal{L}_{\text{D-SSIM}}$ với $\lambda=0.2$

**Adaptive Density Control (ADC):**
- Gradient position > threshold → **Clone** (Gaussian nhỏ) hoặc **Split** (Gaussian lớn)
- Opacity < ε → **Prune** (loại bỏ)

**Benchmark Mip-NeRF 360:** ~27.49 dB PSNR

---

### 2.2 Mip-Splatting — Khử aliasing

**Paper:** *"Mip-Splatting: Alias-free 3D Gaussian Splatting"*
— Yu et al., **CVPR 2024 Best Student Paper** ([repo](https://github.com/autonomousvision/mip-splatting))

**Vấn đề giải quyết:** 3DGS gốc coi mỗi pixel là điểm, gây aliasing khi zoom in/out.

**Giải pháp:** Bộ lọc lai (hybrid filtering):
- **3D Smoothing Filter:** Giới hạn kích thước tối thiểu Gaussian dựa trên tần số lấy mẫu → chống aliasing khi zoom in
- **2D Mip Filter:** Lọc anti-aliasing trên mặt phẳng ảnh → chống aliasing khi zoom out

**Tác động:** Cải thiện đáng kể chất lượng render khi camera thay đổi khoảng cách/focal length — **rất phù hợp cho dữ liệu drone** (khoảng cách tới BTS thay đổi liên tục).

> **Đánh giá khả thi cho dự án:** ⭐⭐⭐⭐⭐ — Drop-in replacement, không cần thay đổi pipeline. Cải thiện trực tiếp LPIPS (40% trọng số).

---

### 2.3 GS-MCMC — Densification có cơ sở lý thuyết

**Paper:** *"3D Gaussian Splatting as Markov Chain Monte Carlo"*
— Kheradmand et al., **NeurIPS 2024** ([repo](https://github.com/ubc-vision/3dgs-mcmc))

**Vấn đề giải quyết:** ADC gốc dùng heuristic (clone/split/prune) → dễ bị kẹt tại local optima.

**Giải pháp:**
- Coi tập Gaussian như **mẫu MCMC** từ phân phối xác suất biểu diễn scene
- Thay ADC bằng **Stochastic Gradient Langevin Dynamics (SGLD)** — thêm nhiễu để khám phá không gian tham số
- **Relocalization scheme** thay thế clone — bảo toàn xác suất mẫu
- **L1-regularizer** tự loại bỏ Gaussian dư thừa

**Tác động:**
- Ít phụ thuộc vào khởi tạo SfM → robust hơn cho outdoor scenes
- Kiểm soát tốt hơn số lượng Gaussian
- Cải thiện PSNR trên nhiều benchmark

> **Đánh giá khả thi:** ⭐⭐⭐⭐ — Cần thay thế training loop, nhưng tương thích rendering pipeline hiện tại.

---

### 2.4 Scaffold-GS — Cấu trúc hóa Gaussian

**Paper:** *"Scaffold-GS: Structured 3D Gaussians for View-Adaptive Rendering"*
— Lu et al., **CVPR 2024** ([repo](https://github.com/city-super/Scaffold-GS))

**Giải pháp:**
- Dùng **anchor points** phân bổ Gaussian cục bộ
- MLP dự đoán thuộc tính Gaussian theo góc nhìn + khoảng cách
- Giảm Gaussian dư thừa, xử lý tốt view-dependent effects (phản xạ, bóng)

**Benchmark:** ~27.50 dB trên Mip-NeRF 360 (tương đương 3DGS nhưng hiệu quả hơn về bộ nhớ)

> **Đánh giá khả thi:** ⭐⭐⭐ — Kiến trúc khác biệt lớn, cần refactor pipeline.

---

### 2.5 AbsGS — Khôi phục chi tiết nhỏ

**Paper:** *"AbsGS: Recovering Fine Details for 3D Gaussian Splatting"*
— Ye et al., 2024

**Vấn đề:** "Gradient collision" — gradient ngược chiều khiến Gaussian lớn không split được ở vùng chi tiết cao.

**Giải pháp:** Thay gradient criterion bằng **homodirectional view-space positional gradient** → split hiệu quả hơn tại vùng có cấu trúc phức tạp (antenna, dây cáp BTS).

> **Đánh giá khả thi:** ⭐⭐⭐⭐ — Chỉ thay đổi densification criterion, ít thay đổi code.

---

### 2.6 GaussianPro — Khởi tạo tốt hơn cho outdoor

**Paper:** *"GaussianPro: 3D Gaussian Splatting with Progressive Propagation"*
— Cheng et al., 2024

**Vấn đề:** SfM sparse points khởi tạo kém ở vùng textureless (bầu trời, bê tông).

**Giải pháp:** Dùng **patch matching** kiểu Multi-View Stereo (MVS) để đặt Gaussian mới ở vị trí chính xác hơn, thay vì chỉ clone/split.

**Tác động:** +1.15 dB PSNR trên Waymo dataset (outdoor scenes).

> **Đánh giá khả thi:** ⭐⭐⭐⭐ — Rất phù hợp cho scene BTS outdoor.

---

### 2.7 Depth Regularization — Ổn định hình học

**Papers:**
- *"DRGSplat"* — Kien et al., 2024 (depth-normal regularization)
- *"VCR-GauS"* — NeurIPS 2024 (depth-normal coupling)

**Giải pháp:**
- Sử dụng **Depth-Anything V2** tạo depth map ước lượng cho mỗi ảnh train
- Thêm loss term: $\mathcal{L}_{depth} = \| D_{rendered} - D_{mono} \|$ (depth alignment)
- Thêm **normal consistency loss** cho bề mặt mượt hơn
- Loại bỏ floating artifacts (Gaussian lơ lửng trong không trung)

> **Đánh giá khả thi:** ⭐⭐⭐⭐⭐ — Thêm loss term vào training loop, không thay đổi kiến trúc. **Rất hiệu quả cho outdoor scenes** bị floaters.

---

### 2.8 Exposure Compensation — Bù phơi sáng

**Papers:**
- *"PGSR: Planar-based Gaussian Splatting"* — Chen et al., 2024
- *"SWAG: Splatting in the Wild"* — 2024

**Vấn đề:** Ảnh drone outdoor có phơi sáng thay đổi (AE/AWB camera) → 3DGS "nhét" sai lệch ánh sáng vào hình học.

**Giải pháp:**
- Thêm **learnable exposure affine transform** per-image: $C_{corrected} = a_i \cdot C_{rendered} + b_i$
- Hoặc **appearance embedding** vector per-image qua MLP

> **Đánh giá khả thi:** ⭐⭐⭐⭐ — Thêm vài tham số per-image, ổn định training đáng kể cho outdoor.

---

## 3. Phân tích các phương pháp cải tiến

### Ma trận đánh giá tổng hợp

| Phương pháp | Impact PSNR | Impact LPIPS | Độ phức tạp triển khai | Tương thích pipeline | **Ưu tiên** |
|------------|------------|-------------|----------------------|---------------------|------------|
| **Mip-Splatting** | +0.5–1.0dB | ✅ Giảm mạnh | Thấp (swap repo) | ✅ Drop-in | 🥇 **#1** |
| **Depth Regularization** | +0.5–1.5dB | ✅ Giảm floaters | Trung bình | ✅ Thêm loss | 🥈 **#2** |
| **Undistort-Redistort** | +0.3–1.0dB | ✅ Alignment | Trung bình | ✅ Đã có code | 🥉 **#3** |
| **GaussianPro** | +1.15dB | ✅ | Cao | ⚠️ Thay init | **#4** |
| **AbsGS** | +0.3–0.5dB | ✅ Chi tiết | Thấp | ✅ Thay criterion | **#5** |
| **GS-MCMC** | +0.3–0.8dB | ✅ | Cao | ⚠️ Thay training | **#6** |
| **Exposure Comp.** | +0.2–0.5dB | ✅ | Thấp | ✅ Thêm params | **#7** |

### Phân tích gap điểm số hiện tại

```
                     Chúng tôi (68.36)          Top 1 (77.73)
                     ─────────────────          ─────────────
LPIPS contrib:       31.30 điểm                 ~34.0 điểm     (-2.7)
SSIM  contrib:       23.06 điểm                 ~25.5 điểm     (-2.4)
PSNR  contrib:       14.00 điểm                 ~18.2 điểm     (-4.2)
                                                          Total gap: -9.37
```

**Nhận xét chiến lược:**
1. **PSNR gap lớn nhất (-4.2)** → cần cải thiện pixel accuracy → **Depth regularization + Undistort**
2. **LPIPS gap (-2.7)** → cần cải thiện perceptual quality → **Mip-Splatting + tăng iterations**
3. **SSIM gap (-2.4)** → cần cải thiện structural detail → **AbsGS densification + full resolution**

---

## 4. Chiến lược đề xuất (68 → 77+)

### Lộ trình 3 giai đoạn

```
Giai đoạn 1 (Quick Wins)          Giai đoạn 2 (Core)              Giai đoạn 3 (Polish)
─────────────────────────          ──────────────────              ────────────────────
✅ Undistort-Redistort             🔄 Mip-Splatting                🔄 AbsGS densification
✅ Tăng iterations 30K             🔄 Depth regularization         🔄 Exposure compensation
✅ Tune densify_grad_threshold     🔄 GaussianPro init             🔄 Per-scene hyperparams
                                                                    
Dự kiến: 68 → 71                  Dự kiến: 71 → 75               Dự kiến: 75 → 77+
```

### Giai đoạn 1: Quick Wins (hiện tại)

**1a. Undistort-Train-Redistort** (đã implement)
```
Ảnh gốc (méo) ──undistort──▶ PINHOLE sạch ──train──▶ 3DGS
                                                         │ render
Ảnh nộp (méo) ◀──redistort── Ảnh PINHOLE sạch ◀─────────┘
```
Redistortion dùng Newton-Raphson giải: $r_d = r_u(1 + kr_u^2)$

**1b. Tăng iterations lên 30,000** cho tất cả scenes
- densify_until = 21,000 (70%)
- Save checkpoints tại 9K, 21K, 30K

**1c. Giảm densify_grad_threshold**
- Hiện tại: 0.00018 → Thử: **0.00012** (tạo nhiều Gaussian hơn, bắt chi tiết nhỏ)

### Giai đoạn 2: Core Improvements

**2a. Chuyển sang Mip-Splatting**
```bash
git clone --recursive https://github.com/autonomousvision/mip-splatting.git
# Train command gần như giống 3DGS gốc
python train.py -s data/HCM0421/train --iterations 30000
```

**2b. Thêm Depth Regularization**
- Chạy Depth-Anything V2 trước khi train để tạo pseudo-depth
- Thêm depth loss vào training loop

### Giai đoạn 3: Polish

**3a. Per-scene hyperparameter tuning**

| Scene | densify_grad | iterations | Ghi chú |
|-------|-------------|-----------|---------|
| bonsai | 0.00015 | 30K | Indoor, chi tiết lá |
| chair | 0.00015 | 30K | Indoor, bề mặt phẳng |
| HCM* | 0.00010 | 30K+ | Outdoor, cần dense reconstruction |

---

## 5. Pipeline hiện tại

### Cải tiến đã triển khai

**1. Precise Projection Matrix (`SimpleCamPrecise`)**
```python
# Thay FoV-based bằng intrinsic-based projection
P[0,0] = 2*znear/(right-left)     # Hỗ trợ cx ≠ W/2
P[1,1] = 2*znear/(top-bottom)     # Hỗ trợ cy ≠ H/2
P[0,2] = (right+left)/(right-left) # Off-center frustum
```

**2. Camera Model Patching** — Hỗ trợ SIMPLE_RADIAL trong dataset_readers.py

**3. Auto-Resume Training** — Phát hiện checkpoint và tiếp tục khi disconnect

**4. Distributed Training** — 7 Colab / 2 Kaggle sessions song song

**5. Undistort-Redistort Pipeline** (thử nghiệm cho HCM0421)

---

## 6. Kết quả thực nghiệm

| # | Phiên bản | Iter | Score | PSNR | SSIM | LPIPS |
|---|-----------|------|-------|------|------|-------|
| 1 | Nearest neighbor baseline | — | 31.53 | 11.25 | 24.0% | 56.1% |
| 2 | 3DGS 10K all scenes | 10K | 61.71 | 21.68 | 67.5% | 28.9% |
| 3 | 3DGS 20K/6K mixed | 20K/6K | 68.10 | 23.29 | 76.7% | 22.2% |
| 4 | Hybrid 20K/10K (chưa tối ưu riêng HCM) | 20K/10K | 68.36 | 23.34 | 76.9% | 21.8% |
| 5 | **HCM0421 Tối ưu riêng + Hybrid** | Mixed | **68.67** | **23.54** | **77.4%** | **21.7%** |

```
Baseline    ████░░░░░░░░░░░░░░░░  31.53
10K iter    ████████████░░░░░░░░  61.71  (+30.18)
20K/6K      █████████████████░░░  68.10  (+6.39)
20K/10K     █████████████████░░░  68.36  (+0.26)
HCM0421 Opt ██████████████████░░  68.67  (+0.31)  ← Current
Top 1       ████████████████████  77.73             ← Target
```

---

## 7. Cấu trúc dự án

```
VIETTEL_AI_RACE/
├── README.md                                    # Báo cáo phân tích (file này)
├── REPORT.md                                    # Chi tiết kỹ thuật
├── Viettel_AI_Race_Kaggle_v2_Optimized.ipynb    # Master notebook Kaggle
├── Viettel_AI_Race_Kaggle_HCM0421_Experimental.ipynb  # Thử nghiệm Undistort-Redistort
├── Viettel_AI_Race_Colab_v2_Optimized.ipynb     # Master notebook Colab
├── Viettel_AI_Race_Colab_{scene}.ipynb           # 7 notebooks scene-specific
├── undistort_dataset.py       # Khử méo SIMPLE_RADIAL → PINHOLE
├── update_notebooks.py        # Tạo 7 notebook từ master
├── analyze_poses.py           # Phân tích camera poses
├── generate_baseline.py       # Nearest-neighbor baseline
└── read_poses_example.py      # Đọc thông số camera COLMAP
```

---

## 8. Tài liệu tham khảo

### Bài báo chính

| # | Paper | Venue | Đóng góp chính |
|---|-------|-------|----------------|
| 1 | [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | SIGGRAPH 2023 | Baseline framework |
| 2 | [Mip-Splatting](https://arxiv.org/abs/2311.16493) | **CVPR 2024 Best Student** | Anti-aliasing filter |
| 3 | [3DGS as MCMC](https://arxiv.org/abs/2404.09591) | NeurIPS 2024 | SGLD-based densification |
| 4 | [Scaffold-GS](https://arxiv.org/abs/2312.00109) | CVPR 2024 | Anchor-based structure |
| 5 | [2D Gaussian Splatting](https://arxiv.org/abs/2403.17888) | SIGGRAPH 2024 | Surface reconstruction |
| 6 | [AbsGS](https://arxiv.org/abs/2404.10484) | 2024 | Gradient collision fix |
| 7 | [GaussianPro](https://arxiv.org/abs/2402.14650) | 2024 | MVS propagation init |
| 8 | [DRGSplat](https://openreview.net/) | 2024 | Depth-normal regularization |
| 9 | [PGSR](https://arxiv.org/) | 2024 | Exposure compensation |

### Metrics

| Metric | Paper gốc |
|--------|----------|
| LPIPS | Zhang et al., *"The Unreasonable Effectiveness of Deep Features as a Perceptual Metric"*, CVPR 2018 |
| SSIM | Wang et al., *"Image quality assessment: from error visibility to structural similarity"*, IEEE TIP 2004 |
| PSNR | Chuẩn ISO/IEC |

---

*Cập nhật: 28/07/2026 · Điểm hiện tại: 68.6688 · Mục tiêu: 77+*
