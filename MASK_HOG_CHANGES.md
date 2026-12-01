# Thay đổi: bổ sung Mask-HOG

Ngày cập nhật: 22/10/2026

## Mục tiêu

Bổ sung thông tin đường bao của đối tượng vào đặc trưng HOG để hỗ trợ phân biệt những động vật có cấu trúc và kết cấu khuôn mặt gần giống nhau, chẳng hạn cáo và sư tử.

HOG vẫn được xem là một nhóm đặc trưng duy nhất, nhưng hiện được trích xuất từ hai biểu diễn:

- Ảnh xám sau khi tách nền: mô tả đường nét bên trong khuôn mặt, mắt, mũi, miệng và kết cấu lông.
- Alpha mask nhị phân: mô tả silhouette, gồm đường bao đầu, tai, má, cổ, vai và bờm.

## Công thức HOG mới

Hai vector HOG được chuẩn hóa L2 độc lập:

\[
\hat H_{gray}=\frac{H_{gray}}{\lVert H_{gray}\rVert_2},
\qquad
\hat H_{mask}=\frac{H_{mask}}{\lVert H_{mask}\rVert_2}.
\]

Vector HOG cuối cùng được tạo bằng cách ghép có trọng số nội bộ:

\[
H=
\left[
\sqrt{0.60}\,\hat H_{gray}
\;\middle\|\;
\sqrt{0.40}\,\hat H_{mask}
\right].
\]

Vì vậy, độ tương đồng cosine của nhóm HOG tương đương:

\[
S_{HOG}=0.60S_{gray}+0.40S_{mask}.
\]

Trọng số của toàn nhóm HOG trong điểm tìm kiếm vẫn là `0.25`. Do đó, mức đóng góp hiệu dụng là:

- HOG ảnh xám: `0.25 × 0.60 = 0.15`.
- HOG alpha mask: `0.25 × 0.40 = 0.10`.

## Cấu hình HOG

Cả hai biểu diễn sử dụng cùng tham số:

```text
Kích thước đầu vào: 128 × 128
Orientations: 9
Pixels per cell: 16 × 16
Cells per block: 2 × 2
Block normalization: L2-Hys
Transform sqrt: false
```

Mỗi biểu diễn tạo vector:

\[
7\times7\times2\times2\times9=1764\text{ chiều}.
\]

Sau khi ghép:

\[
d_{HOG}=1764+1764=3528.
\]

## Thay đổi số chiều

| Nhóm đặc trưng | Số chiều |
|---|---:|
| HSV toàn cục | 288 |
| HSV không gian | 1152 |
| LBP không gian | 160 |
| HOG ảnh xám + alpha mask | 3528 |
| Gabor không gian | 2048 |
| **Tổng** | **7176** |

Mask-HOG ban đầu làm vector hợp nhất tăng từ `3876` lên `5640` chiều. Sau khi đổi lưới Gabor từ `4×4` sang `8×8`, vector hiện tại có `7176` chiều.

## Thử nghiệm Gabor 8×8

Gabor hiện chia ảnh xám `128×128` thành 64 vùng thay vì 16 vùng. Trong mỗi vùng, hệ thống vẫn lưu `mean` và `std` của 16 đáp ứng Gabor:

\[
d_{Gabor}=8\times8\times16\times2=2048.
\]

Thay đổi này giữ vị trí tương đối của sọc và kết cấu chi tiết hơn lưới `4×4`, nhưng cũng nhạy hơn với dịch chuyển hoặc góc nghiêng của khuôn mặt.

## Trọng số tìm kiếm

Trọng số giữa năm nhóm đặc trưng không thay đổi trong lần bổ sung Mask-HOG:

| Nhóm đặc trưng | Trọng số |
|---|---:|
| HSV toàn cục | 0.20 |
| HSV không gian | 0.15 |
| LBP không gian | 0.10 |
| HOG | 0.25 |
| Gabor không gian | 0.30 |
| **Tổng** | **1.00** |

## Phiên bản cấu hình

- `config_version`: `animal-face-v1` → `animal-face-v2` → `animal-face-v3`
- `extractor_version`: `0.1.0` → `0.2.0` → `0.3.0`

Fingerprint cấu hình thay đổi nên chỉ mục cũ không còn tương thích. Ứng dụng cần được khởi động lại để dựng lại chỉ mục.

## Các file đã cập nhật

- `app/search/config.py`
  - Tăng số chiều HOG lên 3528.
  - Thêm `hog_gray_share=0.60` và `hog_mask_share=0.40`.
  - Tăng lưới Gabor lên `8×8` và số chiều Gabor lên 2048.
  - Tăng phiên bản cấu hình và bộ trích xuất.
- `app/search/extractors.py`
  - Tách hàm tính tensor HOG dùng chung.
  - Tính HOG trên ảnh xám và alpha mask.
  - Chuẩn hóa riêng và ghép hai vector bằng căn tỷ trọng nội bộ.
- `app/search/presentation.py`
  - Hiển thị nguồn của từng phần tử HOG là `Ảnh xám` hoặc `Alpha mask`.
  - Cập nhật mô tả tham số HOG.
- `app/ui.py`
  - Tăng giới hạn thanh trượt HOG theo số chiều mới.
  - Phân màu biểu đồ theo nguồn HOG.
- `tests/test_search.py`
  - Cập nhật số chiều HOG.
  - Thêm kiểm thử tỷ trọng chuẩn của hai nửa vector.
- Các script tạo báo cáo trong `tools/`
  - Đồng bộ số chiều, trọng số và phần mô tả HOG mới.

## Kết quả kiểm tra

Toàn bộ 29 kiểm thử của repository đã chạy thành công.

Kiểm tra nhanh trên ảnh thật cho kết quả:

| Cặp ảnh | HOG ảnh xám | Mask-HOG |
|---|---:|---:|
| `red_fox_028` – `red_fox_004` | 0.791 | 0.628 |
| `red_fox_028` – `lion_052` | 0.701 | 0.219 |

Mask-HOG làm giảm mạnh độ tương đồng giữa silhouette cáo và sư tử, trong khi vẫn giữ mức tương đồng cao hơn giữa hai ảnh cáo.

## Cách chạy sau khi cập nhật

1. Dừng tiến trình ứng dụng đang chạy.
2. Khởi động lại ứng dụng.
3. Thực hiện tìm kiếm lại để hệ thống dựng chỉ mục 7176 chiều.

Lần tìm kiếm đầu tiên có thể chậm hơn do phải trích xuất lại đặc trưng và dựng lại PCA. Các file báo cáo đã tạo trước thay đổi này không tự cập nhật; cần chạy lại script tạo báo cáo nếu muốn đồng bộ nội dung.

