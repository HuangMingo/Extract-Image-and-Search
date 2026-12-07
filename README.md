# AnimalCut - tách nền và tìm kiếm ảnh động vật

Ứng dụng triển khai pipeline được mô tả trong báo cáo Nhóm 13:

`Ảnh đầu vào → sửa EXIF → YOLO → bounding box có padding → crop → rembg/BiRefNet + alpha matting → căn giữa không resize → PNG RGBA`

## Vì sao dùng YOLO-World?

AnimalCut dùng YOLO-World với prompt mở `animal` để định vị ổn định nhiều loài mà không buộc YOLO phải phân loại chính xác từng loài. YOLO chỉ định vị đối tượng; mask tách nền do BiRefNet tạo.

## Cài đặt

Khuyến nghị Python 3.11 và môi trường ảo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` cài CLIP trực tiếp từ kho Ultralytics dưới dạng ZIP, vì
YOLO-World cần mô-đun này khi đặt prompt văn bản; máy không cần cài Git.

Lần chạy đầu tiên cần Internet để tải `yolov8s-worldv2.pt` và checkpoint `birefnet-general`. Các lần sau dùng cache cục bộ. BiRefNet ưu tiên chất lượng biên nên tải và chạy chậm hơn U2Net.

## Chạy ứng dụng

```powershell
python run.py
```

Giao diện hiện tại là một trang truy vấn duy nhất. Chọn ảnh, điều chỉnh Top-K/metric nếu cần và nhấn **Trích xuất đặc trưng & tìm kiếm**. Kết quả được chia thành hai tab nội dung: danh sách ảnh tương đồng và chi tiết năm vector/biểu đồ đặc trưng. Xem [FEATURE_UI_PROGRESS.md](FEATURE_UI_PROGRESS.md) để biết kiểm thử và hạn chế.

Trình duyệt sẽ mở giao diện tại địa chỉ Gradio hiển thị trong terminal. Quy trình sử dụng:

1. Chọn ảnh JPG, JPEG, PNG hoặc WEBP.
2. Nhấn **Phát hiện động vật**.
3. Nếu ảnh có nhiều động vật, chọn đúng đối tượng trong danh sách.
4. Nhấn **Tách nền** rồi tải PNG.

### Tìm kiếm ảnh tương đồng

1. Mở tab **Tìm kiếm ảnh**.
2. Chọn ảnh truy vấn. PNG đã có alpha sẽ được dùng trực tiếp; JPG hoặc ảnh còn nền được đưa qua YOLO-World và BiRefNet trước khi trích xuất đặc trưng.
3. Chọn `Cosine similarity` hoặc `Khoảng cách L2`, sau đó chọn số kết quả Top-K.
4. Nhấn **Tìm ảnh tương đồng** để truy vấn kho ảnh. Với backend PostgreSQL, hệ thống dùng mô hình PCA 128 chiều đã lưu khi nạp dữ liệu; với backend local, chỉ mục được xây dựng từ ảnh trong `public` ở lần tìm kiếm đầu tiên.
5. Xem ảnh đã chuẩn hóa 512×512, lưới kết quả và JSON chứa điểm tổng hợp, điểm PCA cùng bốn điểm thành phần.

Pipeline tìm kiếm dùng HSV toàn mặt 288 chiều, HSV lưới 2×2 có 1.152 chiều, LBP lưới 4×4 có 160 chiều, HOG có 1.764 chiều và Gabor đa tỉ lệ/đa hướng lưới 4×4 có 512 chiều. Vector hợp nhất có 3.876 chiều với trọng số tương ứng 0,05 / 0,15 / 0,15 / 0,15 / 0,50. Báo cáo JSON tìm kiếm có `input_file` là đường dẫn tuyệt đối ổn định của ảnh đầu vào; `report.json` của batch cũng ghi thuộc tính này cho từng ảnh. Nếu ảnh được tải lên từ trình duyệt, ứng dụng lưu bản sao theo mã nội dung trong thư mục `input_files` vì trình duyệt không cung cấp đường dẫn gốc trên máy và bản tạm của Gradio có thể bị xóa. Phiên bản local dùng chỉ mục trong bộ nhớ; PostgreSQL/pgvector là bước triển khai sau.

### Xử lý cả thư mục

1. Mở tab **Cả thư mục**.
2. Chọn thư mục chứa ảnh JPG, JPEG, PNG hoặc WEBP.
3. Nhấn **Tách nền toàn bộ thư mục**.
4. Xem thư viện kết quả và báo cáo từng ảnh.
5. Nhấn **Tải toàn bộ kết quả (.zip)** để tải các PNG cùng `report.json`.

Với mỗi ảnh, chương trình tự chọn detection có diện tích lớn nhất. Nếu YOLO không phát hiện, chương trình dùng toàn bộ ảnh làm vùng dự phòng cho BiRefNet; báo cáo ghi `detection_method` là `full_image_fallback`. Nếu một ảnh hỏng hoặc tách nền thất bại, ảnh đó được ghi vào báo cáo và các ảnh còn lại vẫn tiếp tục xử lý. Mỗi lần chạy batch được lưu trong một thư mục riêng để không ghi đè kết quả cũ.

## Cấu hình

Chỉnh các tham số trong `app/config/parameters.py`; `Settings` đọc và kiểm tra các giá trị này khi khởi động. Sau khi chỉnh, cần khởi động lại ứng dụng hoặc phiên notebook để nạp cấu hình mới.

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
| `YOLO_MODEL` | `yolov8s-worldv2.pt` | Checkpoint YOLO-World |
| `YOLO_CLASSES` | `animal` | Prompt YOLO-World; có thể nhập nhiều prompt, phân tách bằng dấu phẩy |
| `YOLO_CONFIDENCE` | `0.10` | Ngưỡng phát hiện; nên hiệu chỉnh sau khi đánh giá từng bộ ảnh |
| `YOLO_IOU` | `0.45` | Ngưỡng IoU/NMS |
| `YOLO_DEVICE` | `auto` | `auto`, `cpu`, `0`, ... |
| `BBOX_PADDING` | `0.15` | Padding 15% quanh bounding box |
| `REMBG_MODEL` | `birefnet-general` | Model tách nền |
| `ALPHA_MATTING` | `true` | Bật alpha matting |
| `ALPHA_FOREGROUND_THRESHOLD` | `240` | Ngưỡng foreground |
| `ALPHA_BACKGROUND_THRESHOLD` | `10` | Ngưỡng background |
| `ALPHA_ERODE_SIZE` | `3` | Kích thước erode cho trimap |
| `POST_PROCESS_MASK` | `False` | Làm sạch mask bằng rembg; có thể mất lông mảnh |
| `DECONTAMINATE` | `False` | Làm sạch màu ám ở viền khi tắt alpha matting; cần rembg hỗ trợ |
| `OUTPUT_DIRECTORY` | tự tìm `BTL/remove_background image/animals` | Thư mục tự động lưu PNG |

Ví dụ đổi thư mục lưu kết quả:

```python
# Trong app/config/parameters.py
OUTPUT_DIRECTORY = r"D:\duong-dan\thu-muc-ket-qua"
```

### Tinh chỉnh viền theo rembg

Ứng dụng dùng API PIL theo [hướng dẫn rembg](https://github.com/danielgatis/rembg/blob/main/USAGE.md): tạo `new_session(REMBG_MODEL)` một lần rồi gọi `remove(image, session=session, ...)` cho mỗi vùng động vật. Kết quả được giữ ở dạng PNG RGBA, không đổi kích thước. Không cần cài thêm thư viện.

Cấu hình mặc định giữ `birefnet-general` và alpha matting để ước lượng độ trong suốt và màu foreground ở viền. `POST_PROCESS_MASK` mặc định tắt: rembg dùng morphology, làm mờ rồi threshold mask; bật có thể làm sạch cảnh sót nhưng cũng mất lông hoặc ria.

- Nếu còn mảng cảnh quanh viền: thử `POST_PROCESS_MASK = True` trên cùng một ảnh và so sánh với `False`.
- Nếu còn ám màu nền: giữ `ALPHA_MATTING = True` trước. Có thể thử riêng `ALPHA_MATTING = False` cùng `DECONTAMINATE = True`; rembg bỏ qua decontaminate khi alpha matting bật, nên ứng dụng chỉ truyền tùy chọn này khi tắt matting.
- Nếu matting nhận nhầm lông là foreground chắc chắn: thử tăng `ALPHA_FOREGROUND_THRESHOLD` từ 240 lên 245. Nếu còn nền mờ: thử tăng `ALPHA_BACKGROUND_THRESHOLD` từ 10 lên 20. Đây là giá trị thử nghiệm, cần kiểm tra mất lông trên ảnh thực tế; không phải thiết lập tốt nhất cho mọi ảnh.
- Giữ `0 <= background < foreground < 255`; ví dụ foreground 270 trong USAGE.md không phù hợp mask 8-bit vì không còn pixel foreground chắc chắn.

Tùy chọn `decontaminate` có trong mã rembg hiện tại nhưng có thể chưa có trong bản bạn cài. Ứng dụng kiểm tra API và báo lỗi rõ ràng nếu bật tùy chọn trên phiên bản không hỗ trợ, thay vì âm thầm bỏ qua. Trong trường hợp đó nâng cấp bằng `python -m pip install --upgrade "rembg[cpu]>=2.0.67,<3"`; nếu bản phát hành vẫn chưa hỗ trợ, dùng alpha matting hoặc tắt `DECONTAMINATE`.

Đánh giá kết quả trên nền trắng, đen và màu nổi ở mức zoom 100%, đặc biệt vùng lông, tai, đuôi và ria. Unit test xác minh API, session, alpha và lỗi; không thay thế đánh giá chất lượng mô hình trên ảnh thật.

## Kiểm thử

```powershell
python -m unittest discover -v
```

Các test lõi không tải model: kiểm tra ảnh thật/ảnh hỏng, bbox có padding, giữ tỉ lệ và alpha, luồng thành công, và fallback toàn ảnh khi YOLO không phát hiện động vật.

## Cấu trúc

```text
app/
  config/settings.py
  search/
    config.py
    preprocess.py
    extractors.py
    pipeline.py
    index.py
    service.py
  services/detector.py
  services/background_remover.py
  services/image_processor.py
  utils/image_utils.py
  utils/validation.py
  ui.py
tests/test_pipeline.py
tests/test_search.py
run.py
```

Ảnh kết quả giữ nguyên kích thước ảnh gốc, chỉ dịch foreground vào giữa canvas trong suốt. Khi xử lý từ giao diện, kết quả được tự động lưu dưới dạng PNG với cùng phần tên, ví dụ `tiger_001.jpg` thành `tiger_001.png`.

### Trích xuất và nạp PostgreSQL

`tools/import_animal_db.py` dùng lại pipeline hiện tại để trích xuất ảnh trong `public`, fit PCA 128 chiều và nạp vào bảng `public.animal` đã tạo. Cài các thư viện trong `requirements.txt`, cấu hình kết nối bằng `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` và `PGPASSWORD` hoặc `pgpass.conf`. Mặc định là `localhost:5432`, database `BTL`, user `postgres`; không lưu mật khẩu trong mã nguồn.

```powershell
.venv/Scripts/python.exe tools/import_animal_db.py --check
.venv/Scripts/python.exe tools/import_animal_db.py
```

Có thể chạy riêng `--extract-only`, sau đó `--load-only` để không trích xuất lại. Kết quả nằm trong `output/database`: `features.npz`, `pca_model.npz` và báo cáo JSON. Giữ `pca_model.npz` để ảnh truy vấn dùng đúng mean/components đã fit; không fit PCA riêng cho ảnh truy vấn. Khi nạp lại, bản ghi cùng `image_path` được cập nhật trong một giao dịch.

`animal.image_path` lưu đường dẫn tương đối so với thư mục gốc dự án, dùng dấu `/`, ví dụ `public/arctic-fox/arctic_fox_001.png`. Khi đọc ảnh, ghép `PROJECT_ROOT / image_path`; không phụ thuộc thư mục làm việc hay tên ổ đĩa của máy.

Nếu chỉ thay đổi `weights` trong `app/search/config.py`, chạy `.venv/Scripts/python.exe tools/reweight_animal_db.py`. Công cụ sao lưu dữ liệu, đọc 5 vector đã chuẩn hóa từ DB, ghép lại vector và fit PCA 128 chiều, cập nhật `combined`, `pca_features`, `pca_model_id`, metadata và file mô hình. Các cột đặc trưng riêng được giữ nguyên; thay đổi tham số trích xuất khác trọng số sẽ bị từ chối.

Nếu chỉ có phiên đăng nhập pgAdmin, chạy `--export-pgadmin` sau bước trích xuất rồi mở `output/database/load_animal_pgadmin.sql` trong Query Tool của database đích. Script này dùng server-side COPY trên PostgreSQL chạy cùng máy và cấu trúc 12 cột như bảng đã tạo trong pgAdmin; PostgreSQL phải có quyền đọc file CSV.

Giao diện tự tách nền (hoặc dùng alpha có sẵn), trích xuất đặc trưng và truy vấn PostgreSQL sau khi upload ảnh. Nút tìm kiếm cho phép chạy lại sau khi thay đổi Top-K/metric. Điền thông tin kết nối trong `.env` (đã loại khỏi Git), hoặc dùng các biến môi trường `PG*`. Trong PostgreSQL, các điểm cosine/L2 của 5 nhóm đặc trưng được tính bằng pgvector, cộng theo trọng số hiện tại và xếp hạng; khoảng cách PCA dùng để phân định khi điểm bằng nhau. Chỉ các hàng khớp `pca_model_id` và fingerprint cấu hình mới tham gia tìm kiếm. Giao diện không tự trích xuất lại kho ảnh hay fit lại PCA khi truy vấn.


## Quy trình trích xuất đặc trưng và nạp vectơ

Các tên hàm tương ứng với sơ đồ quy trình:

1. Đọc ảnh trong `tools/import_animal_db.py::extract_dataset` (số lớp phụ thuộc kho ảnh đầu vào).
2. `standardize_image` (`app/search/service.py`): chuẩn hóa RGBA 512×512, giữ tỉ lệ và alpha. `prepare_image` tạo các ảnh và mask phục vụ trích xuất.
3. `extract_feature_groups` (`app/search/pipeline.py`): trích xuất và chuẩn hóa L2 cho 5 nhóm HSV toàn cục, HSV không gian, LBP không gian, HOG và Gabor không gian.
4. `build_combined_vector` (`app/search/pipeline.py`): nhân mỗi nhóm với căn bậc hai trọng số rồi ghép thành vectơ 7176 chiều. Nhóm không hợp lệ khiến vectơ kết hợp trả về `None`.
5. `fit_pca` (`app/search/pca.py`): fit trên ma trận vectơ kết hợp của kho ảnh, trả về mean và components. Luồng nạp PostgreSQL yêu cầu đủ 128 thành phần; cần ít nhất 129 ảnh hợp lệ và dữ liệu đủ hạng.
6. `transform_with_pca` (`app/search/pca.py`): chiếu các vectơ kết hợp bằng mô hình đã fit. Ảnh truy vấn dùng lại đúng mean/components đã lưu.
7. `tools/import_animal_db.py` lưu mô hình và các vectơ, sau đó nạp vào PostgreSQL + pgvector bằng luồng nhập hiện có.

`extract_features` điều phối bước 3–4 cho cả ảnh kho và ảnh truy vấn. `LocalSearchIndex` gọi bước 5–6 khi xây dựng chỉ mục. Tên cũ `standardize_rgba` tiếp tục được hỗ trợ để tương thích. PCA dùng để phân định các kết quả có điểm tổng bằng nhau; điểm chính vẫn là tổng điểm từng nhóm theo trọng số.
