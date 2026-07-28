# 📝 Báo cáo Kỹ thuật Chi tiết — Viettel AI Race 2026, Problem 1

## 1. Giới thiệu

### 1.1 Bối cảnh cuộc thi

Viettel AI Race 2026 (VAR 2026) là cuộc thi công nghệ AI quy mô quốc gia do Tập đoàn Công nghiệp — Viễn thông Quân đội (Viettel) tổ chức. Bài toán 1 — **BTS Digital Twin (Novel View Synthesis)** — yêu cầu thí sinh xây dựng hệ thống AI tái dựng mô hình 3D ngầm định từ ảnh drone chụp xung quanh trạm thu phát sóng BTS (Base Transceiver Station), từ đó sinh ảnh RGB chất lượng cao tại các góc nhìn mới.

### 1.2 Ý nghĩa thực tiễn

Bài toán mang tính ứng dụng cao trong lĩnh vực viễn thông:
- **Giám sát từ xa:** Cho phép kỹ sư kiểm tra trạm BTS từ xa mà không cần cử người lên tháp
- **Bảo trì dự đoán:** Phát hiện hư hỏng thiết bị bằng cách so sánh mô hình 3D theo thời gian
- **Quy hoạch lắp đặt:** Mô phỏng vị trí lắp đặt antenna mới trên mô hình Digital Twin

### 1.3 Thách thức kỹ thuật

| Thách thức | Mô tả | Giải pháp |
|-----------|-------|-----------|
| Camera model hỗn hợp | `bonsai`/`chair` dùng `SIMPLE_PINHOLE`, `HCM*` dùng `SIMPLE_RADIAL` | Patch `dataset_readers.py` + Undistort pipeline |
| Hạn chế tài nguyên | Free-tier Kaggle (9h) và Colab (2h/session) | Distributed training + Auto-resume |
| Độ méo ống kính | Hệ số $k \approx 0.008$ gây lệch 3–5 pixel ở rìa ảnh | Undistort-Train-Redistort pipeline |
| Lệch tâm quang học | Principal point $(c_x, c_y) \neq (W/2, H/2)$ | Intrinsic-based projection matrix |

---

## 2. Phân tích Thuật toán

### 2.1 Tổng quan 3D Gaussian Splatting

3D Gaussian Splatting (3DGS) là phương pháp biểu diễn cảnh 3D dạng rõ ràng (explicit representation), được công bố tại SIGGRAPH 2023. So với Neural Radiance Fields (NeRF) sử dụng mạng neural ngầm định (implicit), 3DGS biểu diễn cảnh bằng tập hợp các Gaussian 3D có thể tối ưu hóa trực tiếp.

**Ưu điểm so với NeRF:**

| Tiêu chí | NeRF | 3D Gaussian Splatting |
|----------|------|----------------------|
| Biểu diễn | Implicit (MLP) | Explicit (Point Cloud) |
| Tốc độ render | ~1 FPS | 100+ FPS |
| Tốc độ train | Hàng giờ | 10–30 phút |
| Chỉnh sửa | Khó | Dễ (thao tác trực tiếp trên point cloud) |
| Chất lượng | Cao | Cao (state-of-the-art) |

### 2.2 Biểu diễn toán học

Mỗi Gaussian $G_i$ trong scene được biểu diễn bởi:

$$G_i = \{\mu_i, \Sigma_i, \alpha_i, \mathbf{c}_i\}$$

Trong đó:
- $\mu_i \in \mathbb{R}^3$: vị trí tâm
- $\Sigma_i \in \mathbb{R}^{3\times3}$: ma trận hiệp phương sai (xác định hình dạng ellipsoid)
- $\alpha_i \in [0, 1]$: độ mờ (opacity)
- $\mathbf{c}_i$: hệ số Spherical Harmonics (SH) bậc $l$ mô tả màu phụ thuộc góc nhìn

**Phân rã hiệp phương sai:**

$$\Sigma = R S S^T R^T$$

Với $R$ là ma trận quay (lưu dưới dạng quaternion $q \in \mathbb{R}^4$) và $S = \text{diag}(s_x, s_y, s_z)$ là ma trận tỉ lệ.

### 2.3 Quá trình Rasterization

**Bước 1: Chiếu 3D → 2D**

Gaussian 3D được chiếu lên mặt phẳng ảnh thông qua:

$$\Sigma' = J W \Sigma W^T J^T$$

Với $W$ là ma trận World-to-Camera và $J$ là Jacobian của phép chiếu phối cảnh.

**Bước 2: Alpha-blending theo chiều sâu**

Các Gaussian được sắp xếp theo depth và tổng hợp theo front-to-back:

$$C(\mathbf{x}) = \sum_{i=1}^{N} \mathbf{c}_i \cdot \alpha_i \cdot G'_i(\mathbf{x}) \cdot T_i$$

$$T_i = \prod_{j=1}^{i-1}(1 - \alpha_j \cdot G'_j(\mathbf{x}))$$

Trong đó $G'_i(\mathbf{x})$ là giá trị 2D Gaussian tại pixel $\mathbf{x}$ và $T_i$ là transmittance tích lũy.

### 2.4 Hàm Loss

$$\mathcal{L} = (1 - \lambda) \cdot \mathcal{L}_1 + \lambda \cdot \mathcal{L}_{\text{D-SSIM}}$$

Với $\lambda = 0.2$ (mặc định), kết hợp:
- $\mathcal{L}_1$: L1 loss cho sai số pixel
- $\mathcal{L}_{\text{D-SSIM}}$: Differentiable SSIM loss cho sai số cấu trúc

### 2.5 Adaptive Density Control (ADC)

Cơ chế tự động điều chỉnh mật độ Gaussian:

```
                    gradient > threshold?
                          │
                    ┌─────┼─────┐
                    │           │
              Gaussian nhỏ  Gaussian lớn
                    │           │
                  CLONE       SPLIT
                    │           │
              ┌─────┘           └─────┐
              ▼                       ▼
        [G] → [G][G']          [G] → [g₁][g₂]
        (nhân đôi +            (chia thành 2
         dịch chuyển)           Gaussian nhỏ hơn)
```

**Các bước trong mỗi densification interval:**
1. Tính gradient trung bình vị trí qua `densification_interval` bước
2. Nếu gradient > `densify_grad_threshold`:
   - **Clone** nếu scale < threshold (under-reconstruction)
   - **Split** nếu scale ≥ threshold (over-reconstruction)
3. **Prune** các Gaussian có $\alpha < \epsilon$ (quá trong suốt)
4. Reset opacity định kỳ để tránh floater

---

## 3. Chi tiết Triển khai

### 3.1 Xử lý Camera Model

Dữ liệu cuộc thi chứa hai loại camera model:

**SIMPLE_PINHOLE (bonsai, chair):**
$$\text{params} = [f, c_x, c_y]$$

Không có méo ống kính. Focal length $f_x = f_y = f$.

**SIMPLE_RADIAL (HCM scenes):**
$$\text{params} = [f, c_x, c_y, k]$$

Có méo xuyên tâm bậc 1:
$$\mathbf{x}_d = \mathbf{x}_u \cdot (1 + k \cdot r^2)$$

Với $r = \sqrt{x_u^2 + y_u^2}$ là khoảng cách tính từ tâm quang học.

### 3.2 Intrinsic-Based Projection Matrix

Thay vì sử dụng FoV-based projection (giả định $c_x = W/2$), chúng tôi xây dựng ma trận chiếu từ thông số nội tại thực tế:

$$P = \begin{bmatrix} \frac{2z_n}{r-l} & 0 & \frac{r+l}{r-l} & 0 \\ 0 & \frac{2z_n}{t-b} & \frac{t+b}{t-b} & 0 \\ 0 & 0 & \frac{z_f}{z_f-z_n} & -\frac{z_f z_n}{z_f-z_n} \\ 0 & 0 & 1 & 0 \end{bmatrix}$$

Với:
$$l = -\frac{c_x}{f_x} z_n, \quad r = \frac{W - c_x}{f_x} z_n, \quad t = \frac{H - c_y}{f_y} z_n, \quad b = -\frac{c_y}{f_y} z_n$$

### 3.3 World-to-View Transform

Sử dụng hàm `getWorld2View2` từ codebase gốc:

```python
R = np.transpose(qvec2rotmat(q))  # COLMAP: W2C rotation → transpose for 3DGS convention
T = np.array([tx, ty, tz])
world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
```

**Lưu ý quan trọng:** COLMAP lưu trữ quaternion ở dạng World-to-Camera (W2C), trong khi 3DGS cần Camera-to-World rotation rồi tính lại W2C. Vì vậy cần transpose: `R = R_colmap^T`.

### 3.4 Pipeline Undistort-Train-Redistort

**Phase 1: Undistort (Tiền xử lý)**
```python
K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
D = np.array([k, 0, 0, 0])
new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha=0, ...)
mapx, mapy = cv2.initUndistortRectifyMap(K, D, None, new_K, (W, H), cv2.CV_32FC1)
undistorted = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)
```

**Phase 2: Train** — Huấn luyện 3DGS trên ảnh đã khử méo (PINHOLE sạch)

**Phase 3: Redistort (Hậu xử lý render)**

Giải phương trình méo bậc 3 bằng Newton-Raphson:

$$f(r_u) = k \cdot r_u^3 + r_u - r_d = 0$$

$$r_u^{(n+1)} = r_u^{(n)} - \frac{f(r_u^{(n)})}{f'(r_u^{(n)})} = r_u^{(n)} - \frac{k \cdot (r_u^{(n)})^3 + r_u^{(n)} - r_d}{3k \cdot (r_u^{(n)})^2 + 1}$$

Khởi tạo: $r_u^{(0)} = r_d$, hội tụ sau 5 iterations.

---

## 4. Hạ tầng huấn luyện

### 4.1 Chiến lược phân tải

```
┌─────────────────────────────────────────────────────────────┐
│                    DISTRIBUTED TRAINING                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Kaggle Session 1          Kaggle Session 2                  │
│  ┌──────────────┐          ┌──────────────┐                 │
│  │ bonsai (20K) │          │ HCM0421      │                 │
│  │ chair  (20K) │          │ HCM0539      │                 │
│  │ HCM0540      │          │ HCM0644      │                 │
│  │              │          │ HCM0674      │                 │
│  └──────────────┘          └──────────────┘                 │
│        │                         │                           │
│        └─────────┬───────────────┘                           │
│                  ▼                                           │
│         Merge checkpoints                                    │
│         Render all scenes                                    │
│         Package submission.zip                               │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 Giới hạn tài nguyên

| Platform | GPU | VRAM | Time Limit | Sessions |
|----------|-----|------|-----------|----------|
| Kaggle | T4 / P100 | 16GB | 9h/session | 2 đồng thời |
| Colab (Free) | T4 | 15GB | ~2h liên tục | 1/tài khoản |

### 4.3 Checkpoint Strategy

- **Save points:** Iteration 6000 (30%), 14000 (70%), 20000 (100%)
- **Auto-resume:** Phát hiện `chkpnt*.pth` và tự động tiếp tục từ checkpoint gần nhất
- **Hybrid merging:** Kết hợp checkpoints tốt nhất từ nhiều session khác nhau

---

## 5. Kết quả và Phân tích

### 5.1 Tiến trình cải thiện

| Milestone | Iterations | Score | Δ Score | Cải tiến chính |
|-----------|-----------|-------|---------|---------------|
| v0 — Nearest neighbor baseline | 0 | 31.53 | — | Copy ảnh train gần nhất |
| v1 — Kaggle 10K pipeline | 10,000 | 61.71 | +30.18 | 3DGS + SimpleCamPrecise |
| v2 — Mixed 20K/6K | 20,000/6,000 | 68.10 | +6.39 | Tăng iterations (timeout HCM) |
| v3 — Hybrid 20K/10K | 20,000/10,000 | **68.36** | +0.26 | Kết hợp best checkpoints |

### 5.2 Phân tích điểm số chi tiết

Áp dụng công thức $\text{Score} = 0.4(1-\text{LPIPS}) + 0.3 \cdot \text{SSIM} + 0.3 \cdot \text{PSNR}_\text{norm}$:

**Lần nộp tốt nhất (v3 — 68.36):**
- Thành phần LPIPS: $0.4 \times (1 - 0.2176) = 0.4 \times 0.7824 = 31.30$ điểm
- Thành phần SSIM: $0.3 \times 76.87 = 23.06$ điểm
- Thành phần PSNR: $0.3 \times \frac{23.34}{50} \times 100 = 14.00$ điểm
- **Tổng ước tính:** $31.30 + 23.06 + 14.00 = 68.36$ ✓

### 5.3 Khoảng cách với Top 1

| Thành phần | Chúng tôi | Top 1 (ước tính) | Gap |
|-----------|-----------|------------------|-----|
| LPIPS contribution | 31.30 | ~34.0 | -2.7 |
| SSIM contribution | 23.06 | ~25.5 | -2.4 |
| PSNR contribution | 14.00 | ~18.2 | -4.2 |
| **Tổng** | **68.36** | **~77.73** | **-9.37** |

**Nhận xét:** PSNR là thành phần có khoảng cách lớn nhất, cho thấy ảnh render vẫn có nhiều sai lệch ở mức pixel. Điều này phù hợp với giả thuyết rằng méo ống kính chưa được xử lý triệt để ở các scene `HCM*`.

---

## 6. Hướng phát triển

### 6.1 Ngắn hạn (Trước deadline 30/07)
- [ ] Hoàn thành thử nghiệm Undistort-Train-Redistort cho `HCM0421`
- [ ] Nếu hiệu quả, áp dụng cho toàn bộ 5 scene HCM
- [ ] Tăng iterations lên 30,000 cho các scene ngoài trời

### 6.2 Trung hạn (Vòng 2: 17–19/08)
- [ ] Tìm hiểu các cải tiến 3DGS: Mip-Splatting, 2DGS, GS-MCMC
- [ ] Tối ưu `densify_grad_threshold` per-scene thay vì cố định
- [ ] Thử nghiệm anti-aliasing và exposure training

---

*Báo cáo được tạo tự động ngày 28/07/2026*
