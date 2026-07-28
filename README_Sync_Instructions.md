# Hướng Dẫn Đồng Bộ Và Huấn Luyện Song Song 7 Scenes (Viettel AI Race 2026)

Để tối ưu hóa thời gian huấn luyện và chia tải cho 7 tài khoản Google Colab khác nhau (mỗi tài khoản chạy 1 scene đơn lẻ), bạn hãy thực hiện theo đúng quy trình 4 bước dưới đây:

---

## BƯỚC 1: Thiết Lập Thư Mục Chia Sẻ (Google Drive Tài Khoản Chính)

1. Đăng nhập vào **Tài khoản Google chính** (ví dụ: Tài khoản sẽ chạy scene `bonsai` hoặc tài khoản bạn dùng để nộp bài chính thức).
2. Truy cập Google Drive và tạo một thư mục mới tên là: **`VAR2026`** ở ngay thư mục gốc Drive (`My Drive`).
3. Tải file dữ liệu **`VAI_NVS_DATA_ROUND2.zip`** lên thư mục `VAR2026` này.
4. Bấm chuột phải vào thư mục `VAR2026` $\rightarrow$ Chọn **Chia sẻ (Share)**:
   * Thêm Email của **6 tài khoản Google phụ** còn lại vào danh sách chia sẻ.
   * Gán quyền cho các tài khoản phụ này là **Người chỉnh sửa (Editor)**.
   * Bấm **Gửi (Send)**.

---

## BƯỚC 2: Thêm Lối Tắt (Google Drive 6 Tài Khoản Phụ)

1. Đăng nhập vào từng **Tài khoản Google phụ**.
2. Mở Google Drive của tài khoản phụ đó, chuyển đến mục **Được chia sẻ với tôi (Shared with me)**.
3. Tìm thư mục **`VAR2026`** đã được chia sẻ từ tài khoản chính.
4. Bấm chuột phải vào thư mục `VAR2026` $\rightarrow$ Chọn **Thêm lối tắt vào Drive (Add shortcut to Drive)**:
   * Chọn vị trí lưu là **Drive của tôi (My Drive)**.
   * Đặt tên lối tắt là **`VAR2026`** (giữ nguyên tên gốc, không thay đổi).
5. **Kiểm tra:** Đảm bảo đường dẫn `/content/drive/MyDrive/VAR2026` khả dụng trên cả 7 tài khoản khi kết nối Google Colab.

---

## BƯỚC 3: Upload Và Chạy Các File Notebook Trên Colab

Bạn có 7 file notebook tương ứng với 7 scene đã được tạo sẵn trong thư mục máy tính:
1. `Viettel_AI_Race_Colab_bonsai.ipynb`
2. `Viettel_AI_Race_Colab_chair.ipynb`
3. `Viettel_AI_Race_Colab_HCM0421.ipynb`
4. `Viettel_AI_Race_Colab_HCM0539.ipynb`
5. `Viettel_AI_Race_Colab_HCM0540.ipynb`
6. `Viettel_AI_Race_Colab_HCM0644.ipynb`
7. `Viettel_AI_Race_Colab_HCM0674.ipynb`

**Cách thực hiện:**
* Mở **tài khoản Google số 1** $\rightarrow$ Tải lên và mở file `Viettel_AI_Race_Colab_bonsai.ipynb` trên Google Colab.
* Mở **tài khoản Google số 2** $\rightarrow$ Tải lên và mở file `Viettel_AI_Race_Colab_chair.ipynb`...
* Làm tương tự cho đến hết 7 tài khoản.
* Chạy toàn bộ các Cell từ **Cell 1** đến **Cell 6** trên cả 7 tab Colab cùng một lúc.
* **Cơ chế giải nén chọn lọc:** Mỗi tab Colab sẽ chỉ giải nén duy nhất dữ liệu của scene được phân công, giúp tốc độ chuẩn bị cực kỳ nhanh (chỉ mất vài giây thay vì vài phút).

---

## BƯỚC 4: Kết Xuất (Render) Ảnh Và Đóng Gói File Submission

Khi tất cả 7 tài khoản đã hoàn thành chạy xong Cell 6 (Huấn luyện):
1. Lúc này, tất cả các checkpoint (`chkpnt*.pth` và thư mục `point_cloud.ply`) đã được tự động lưu chung vào thư mục `VAR2026/checkpoints_v2` trên Drive của tài khoản chính.
2. Bạn hãy chọn **bất kỳ tài khoản Colab nào đang còn mở** (hoặc mở lại tài khoản chính).
3. Chạy **Cell 7** (Cell cuối cùng - *Render ra ảnh và đóng gói submission*).
   * Cell này sẽ tự động giải nén các file `test_poses.csv` bị thiếu của 7 scenes từ file ZIP lớn trên Drive trước khi render, do đó bạn không cần phải giải nén thủ công dữ liệu `test` trước đó.
   * Cell này sẽ tự động đọc toàn bộ 7 checkpoints của 7 scene từ Drive dùng chung.
   * Render các góc nhìn cần kiểm thử theo đúng file `test_poses.csv` của từng scene.
   * Nén tất cả ảnh kết xuất thành file zip duy nhất đặt tại Drive chính:
     `/content/drive/MyDrive/VAR2026/submission_round1_v2_optimized.zip`
4. Tải file ZIP này về và nộp lên hệ thống thi cử!

---

### LƯU Ý KHI GẶP LỖI NGẮT KẾT NỐI (DISCONNECTED)
Do các notebook đều tích hợp sẵn cơ chế **Auto-Resume**, nếu bất kỳ tab Colab nào bị tắt hoặc mất kết nối giữa chừng:
* Bạn chỉ cần mở lại tab đó và chạy lại từ đầu.
* Chương trình sẽ tự phát hiện checkpoint đã chạy trước đó trong Google Drive và tiếp tục huấn luyện từ bước dừng gần nhất thay vì chạy lại từ đầu.
