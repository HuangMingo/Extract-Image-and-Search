# AnimalCut - tách nền và tìm kiếm ảnh động vật

Ứng dụng triển khai pipeline được mô tả trong báo cáo Nhóm 13:

`Ảnh đầu vào → sửa EXIF → rembg/BiRefNet trên toàn ảnh + alpha matting → căn giữa không resize → PNG RGBA`

## Tách nền trực tiếp

Ứng dụng đưa toàn bộ ảnh vào `birefnet-general`, không tải hoặc chạy YOLO-World/CLIP. BiRefNet tạo alpha mask; hệ thống giữ vùng tiền cảnh chính và alpha mềm ở biên. Đầu vào nên có một động vật làm chủ thể.

## Cài đặt

Khuyến nghị Python 3.11 và môi trường ảo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Lần chạy đầu tiên cần Internet nếu chưa có checkpoint `birefnet-general`. Các lần sau dùng cache cục bộ; phiên mô hình được tái sử dụng trong cùng tiến trình. Giữ nguyên alpha matting để so sánh tốc độ sau khi bỏ YOLO.

## Chạy ứng dụng

```powershell
python run.py
```

Giao diện hiện tại là một trang truy vấn duy nhất. Chọn ảnh, điều chỉnh Top-K/metric nếu cần và nhấn **Trích xuất đặc trưng & tìm kiếm**. Kết quả được chia thành hai tab nội dung: danh sách ảnh tương đồng và chi tiết năm vector/biểu đồ đặc trưng. Các kiểm thử tương ứng nằm trong `tests/`.

Trình duyệt sẽ mở giao diện tại địa chỉ Gradio hiển thị trong terminal. Quy trình sử dụng:

1. Chọn ảnh JPG, JPEG, PNG hoặc WEBP.
2. Nhấn **Trích xuất đặc trưng & tìm kiếm**.
3. Xem ảnh đã tách nền và các ảnh tương đồng.

### Tìm kiếm ảnh tương đồng

1. Mở tab **Tìm kiếm ảnh**.
2. Chọn ảnh truy vấn. PNG đã có alpha sẽ được dùng trực tiếp; JPG hoặc ảnh còn nền được đưa trực tiếp qua BiRefNet trước khi trích xuất đặc trưng.

Quy tắc dựa trên sự hiện diện của kênh alpha: ảnh có kênh alpha luôn bỏ qua tách nền, kể cả khi toàn bộ alpha bằng 255. Ảnh không có kênh alpha mới chạy BiRefNet.
3. Chọn `Cosine similarity` hoặc `Khoảng cách L2`, sau đó chọn số kết quả Top-K.
4. Nhấn **Tìm ảnh tương đồng** để truy vấn kho ảnh. Với backend PostgreSQL, hệ thống dùng mô hình PCA 128 chiều đã lưu khi nạp dữ liệu; với backend local, chỉ mục được xây dựng từ ảnh trong `public` ở lần tìm kiếm đầu tiên.
5. Xem ảnh đã chuẩn hóa 512×512, lưới kết quả và JSON chứa điểm tổng hợp, điểm PCA cùng bốn điểm thành phần.

Pipeline tìm kiếm dùng HSV toàn cục 288 chiều, HSV không gian 1.152 chiều, LBP 160 chiều, HOG 3.528 chiều và Gabor bản đồ 4.096 chiều. Vector ghép có 9.224 chiều, PCA 128 chiều. Trọng số tương ứng là 0,02 / 0,13 / 0,22 / 0,28 / 0,35; backend PostgreSQL là mặc định. Ảnh truy vấn được lưu ổn định trong thư mục `input_files` để báo cáo có thể tham chiếu lại.

### Xử lý cả thư mục

1. Mở tab **Cả thư mục**.
2. Chọn thư mục chứa ảnh JPG, JPEG, PNG hoặc WEBP.
3. Nhấn **Tách nền toàn bộ thư mục**.
4. Xem thư viện kết quả và báo cáo từng ảnh.
5. Nhấn **Tải toàn bộ kết quả (.zip)** để tải các PNG cùng `report.json`.

Với mỗi ảnh, chương trình tách nền trên toàn ảnh; báo cáo ghi `preprocessing` là `birefnet_full_image`. Nếu một ảnh hỏng hoặc tách nền thất bại, ảnh đó được ghi vào báo cáo và các ảnh còn lại vẫn tiếp tục xử lý. Mỗi lần chạy batch được lưu trong một thư mục riêng để không ghi đè kết quả cũ.

## Cấu hình

Chỉnh các tham số trong `app/config/parameters.py`; `Settings` đọc và kiểm tra các giá trị này khi khởi động. Sau khi chỉnh, cần khởi động lại ứng dụng hoặc phiên notebook để nạp cấu hình mới.

| Biến | Mặc định | Ý nghĩa |
|---|---:|---|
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

Các test lõi không tải model: kiểm tra ảnh thật/ảnh hỏng, giữ tỉ lệ và alpha, chuyển toàn bộ ảnh vào bộ tách nền, lỗi suy luận và xử lý batch.

Đo tốc độ mô hình thật, chạy hai lần trên cùng ảnh trong một tiến trình:

```powershell
.venv/Scripts/python.exe tools/benchmark_background.py "duong-dan-anh.jpg" --runs 2
```

Lệnh kiểm tra tách riêng thời gian nạp mô hình và thời gian xử lý từng ảnh. Phần hiển thị thời gian trên giao diện được giữ nguyên.

## Cấu trúc thư mục và chức năng các file

```text
./
├── run.py                         # Khởi chạy giao diện Gradio
├── requirements.txt               # Thư viện của ứng dụng
├── .env / .env.example            # Kết nối PostgreSQL trên máy / mẫu cấu hình
├── app/
│   ├── config/                    # Tham số tách nền và Settings
│   ├── services/                  # Tách nền BiRefNet và điều phối xử lý ảnh
│   ├── search/                    # Trích xuất, PCA, tìm kiếm và biểu đồ
│   ├── utils/                     # Kiểm tra đầu vào, xử lý ảnh và lưu input
│   └── ui.py                      # Giao diện tìm kiếm
├── tools/
│   ├── import_animal_db.py         # Trích xuất toàn bộ kho ảnh, fit PCA và import
│   ├── create_report_database.py   # Tạo database mới với schema hiện tại
│   ├── reweight_animal_db.py       # Ghép lại vector và PCA khi đổi trọng số
│   ├── optimize_retrieval_weights.py # Đánh giá và tìm trọng số cosine/L2
│   ├── grid_search_weights.py      # Hàm dùng chung cho đánh giá/grid search
│   └── benchmark_background.py     # Đo thời gian xử lý BiRefNet
├── database/
│   ├── create_report_animal.sql    # Schema một bảng animal hiện tại
│   └── init/01-data.sql            # Dữ liệu dành cho luồng Docker riêng
├── tests/                         # Kiểm thử pipeline, đặc trưng, database và giao diện
├── public/                        # Dataset ảnh theo từng loài
├── output/
│   ├── animal_group20_db/gabor_response_map_v1/ # Vector, PCA và báo cáo đang dùng
│   ├── cleanup/                   # ZIP mã nguồn cũ và danh sách file đã dọn
│   └── ...                        # Báo cáo đã tạo, kết quả đánh giá và bản sao lưu
├── Dockerfile / compose.yaml      # Luồng database Docker tùy chọn
├── README_DOCKER.md               # Hướng dẫn Docker
└── AGENTS.md,.md / rules.md        # Quy tắc phát triển
```

Ứng dụng chạy qua `run.py` → `app/ui.py` → `app/search/service.py`.
Luồng tìm kiếm PostgreSQL dùng `app/search/postgres.py` và cột `gabor_spartial`.
JSON và biểu đồ hiển thị `gabor_spartial`; cấu hình/PCA và file NPZ giữ mã nội bộ
`gabor_response_map` để tương thích với dữ liệu đã nạp.
Các công cụ báo cáo và migration đã hoàn thành được lưu trong
`output/cleanup/*/obsolete_sources.zip` để khôi phục khi cần.

Ảnh kết quả giữ nguyên kích thước ảnh gốc, chỉ dịch foreground vào giữa canvas trong suốt. Khi xử lý từ giao diện, kết quả được tự động lưu dưới dạng PNG với cùng phần tên, ví dụ `tiger_001.jpg` thành `tiger_001.png`.

### Chọn bộ trọng số bằng config_id

Với backend PostgreSQL, đổi `SEARCH_CONFIG_ID` trong `app/search/config.py` thành
mã `metadata.config_fingerprint` trong `public.animal`, rồi khởi động lại ứng dụng:

```python
SEARCH_CONFIG_ID = DEFAULT_CONFIG.fingerprint
```

Ứng dụng đọc `metadata.parameters.weights` và các tham số của hàng đã chọn để trích xuất
ảnh truy vấn, ghép vector và tính điểm trong PostgreSQL. JSON kết quả ghi
`index.config_id` và `index.feature_weights` để kiểm tra bộ trọng số thực sự dùng.
Backend local tiếp tục dùng `DEFAULT_CONFIG`.

Mã cấu hình phải là fingerprint SHA-256 do `FeatureConfig.fingerprint` tính từ
toàn bộ `parameters`. Luồng này hỗ trợ các bộ trọng số khác nhau với cùng bộ
trích xuất hiện tại; không đổi số chiều hay thuật toán bằng cách chọn cấu hình.
Mỗi cấu hình cần file PCA khớp cả `config_id` và `pca_model_id`, cùng dữ liệu
gallery tương ứng. Không chỉnh trọng số trong hàng cũ rồi giữ nguyên mã/PCA.

Database đang dùng là `animal_group20_db`, với một bảng `public.animal` mở rộng từ
Bảng 3.2 trong báo cáo Nhóm 20. Cấu hình đầy đủ và đường dẫn PCA được lưu trong
`metadata.parameters` và `metadata.pca_model_path`; không cần bảng cấu hình riêng.
Luồng tìm kiếm lọc theo `metadata.config_fingerprint` và `pca_model_id`.
Các công cụ import/reweight dùng `DEFAULT_CONFIG` và lưu metadata tương ứng.
Chỉ đổi sang một mã mới khi đã có đủ metadata, file PCA và vector khớp nhau.

Bộ trọng số đang triển khai theo thứ tự HSV toàn cục / HSV không gian / LBP /
HOG / Gabor là **0,02 / 0,13 / 0,22 / 0,28 / 0,35**. Giao diện mặc định dùng L2
(Euclidean), theo cấu hình được đề xuất trong `output/weight_optimization/report.json`.
Đây là bộ tốt nhất trong các ứng viên đã thử trên bộ 583 ảnh trước đó; không phải
kết quả tối ưu lại trên dataset hiện tại. Lần nạp mới gồm 588 ảnh thuộc 16 lớp,
trong đó Chihuahua có 28 ảnh. PCA được fit lại từ các ảnh hiện tại.

### Gabor giữ bản đồ đáp ứng theo vị trí

Từ phiên bản `animal-face-gabor-map-v4`, tìm kiếm dùng bản đồ đáp ứng 4.096 chiều.
Cột database hiện được đặt tên **`gabor_spartial vector(4096)`** theo yêu cầu;
cột `gabor_spatial vector(2048)` cũ đã được xóa sau khi sao lưu.
Tên đặc trưng nội bộ trong code, metadata database và file NPZ vẫn là `gabor_response_map`;
`FEATURE_DB_COLUMNS` ánh xạ tên này sang cột `gabor_spartial`. Nhờ đó phép đổi
tên cột không thay đổi fingerprint, vector, trọng số, PCA hay điểm tìm kiếm.
Mười sáu bộ lọc Gabor 21×21 được áp dụng lên ảnh xám 128×128; lấy trị tuyệt đối
của đáp ứng, đặt các tâm ngoài mask đã co về 0, rồi thu nhỏ từng bản đồ xuống
16×16 bằng `INTER_AREA`. Ghép theo thứ tự bước sóng → hướng → hàng → cột,
sau đó chuẩn hóa L2. Mỗi bộ lọc đóng góp 256 giá trị tại các vị trí cố định.
Phép thu nhỏ vẫn làm mất chi tiết nhỏ hơn một ô; đặc trưng nhạy với căn chỉnh mặt.

Nhóm mới giữ trọng số 0,35; các nhóm còn lại vẫn là 0,02 / 0,13 / 0,22 / 0,28.
Trọng số này được chuyển từ thử nghiệm với Gabor cũ, chưa được tối ưu lại cho
bản đồ mới. Vector `combined` hiện có 9.224 chiều và PCA được fit lại còn 128 chiều.
Backend local dùng mã nội bộ `gabor_response_map`; JSON trả cho giao diện
(feature_groups, feature_weights và components) và biểu đồ hiển thị `gabor_spartial`.
Truy vấn SQL đọc cột `gabor_spartial`.

Database hiện tại đã chuyển sang Gabor bản đồ và chỉ còn cột `gabor_spartial`.
Các script migration cũ đã hoàn thành và được đưa vào ZIP lưu trữ trong
`output/cleanup`. Để cập nhật ảnh, dùng `tools/import_animal_db.py` như hướng dẫn
bên dưới. Model/cache đang dùng nằm trong
`output/animal_group20_db/gabor_response_map_v1`.

Để tạo một database mới cùng cấu trúc và nạp lại từ thư mục `public`:

```powershell
.venv/Scripts/python.exe tools/create_report_database.py --database animal_group20_db
```

Công cụ từ chối ghi đè database đã tồn tại. Schema nằm trong
`database/create_report_animal.sql`. Sau khi tạo một database tên khác, đổi
`PGDATABASE` trong `.env` và khởi động lại ứng dụng.

### Đánh giá và tìm bộ trọng số trên toàn bộ kho ảnh

Chạy `.venv/Scripts/python.exe tools/optimize_retrieval_weights.py` để đánh giá
cả cosine và L2 bằng điểm thành phần hiện tại, không chuẩn hóa Z-score điểm.
Công cụ dùng Numba như `grid_search_weights.py`; môi trường chạy cần có Numba.
Mỗi ảnh làm truy vấn một lần; loại chính ảnh đó và các bản trùng pixel RGBA
khỏi gallery. Nhãn nhóm chỉ dùng để chấm Precision@5, không lọc kết quả.
Mục tiêu chọn trọng số là trung bình Precision@5 của các nhóm (macro), để các
nhóm ít ảnh có tiếng nói ngang với nhóm nhiều ảnh. Không có bảo đảm rằng một
bộ trọng số chung sẽ cải thiện mọi nhóm.

Kết quả nằm trong `output/weight_optimization`: `report.json`, `per_class.csv`,
danh sách ứng viên và Top-5 cho từng truy vấn theo mỗi độ đo. Trọng số được
chọn và đo trên cùng toàn bộ dataset, nên đây là kết quả tinh chỉnh, chưa phải
kết quả kiểm thử trên ảnh độc lập. Bộ tốt nhất là tốt nhất trong các ứng viên
đã thử. Công cụ chỉ tính toán, không sửa database, PCA hoặc `SEARCH_CONFIG_ID`.

### Trích xuất và nạp PostgreSQL

`tools/import_animal_db.py` dùng lại pipeline hiện tại để trích xuất ảnh trong `public`, fit PCA 128 chiều và nạp vào bảng `public.animal` đã tạo. Cài các thư viện trong `requirements.txt`, cấu hình kết nối bằng `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` và `PGPASSWORD` hoặc `pgpass.conf`. Mặc định là `localhost:5432`, database `animal_group20_db`, user `postgres`; không lưu mật khẩu trong mã nguồn.

```powershell
.venv/Scripts/python.exe tools/import_animal_db.py --check
.venv/Scripts/python.exe tools/import_animal_db.py
```

Có thể chạy riêng `--extract-only`, sau đó `--load-only` để không trích xuất lại. Kết quả mặc định nằm trong `output/animal_group20_db/gabor_response_map_v1`: `features.npz`, `pca_model.npz` và báo cáo JSON. Giữ `pca_model.npz` để ảnh truy vấn dùng đúng mean/components đã fit; không fit PCA riêng cho ảnh truy vấn. Khi nạp lại, bản ghi cùng `image_path` được cập nhật trong một giao dịch.

`animal.image_path` lưu đường dẫn tương đối so với thư mục gốc dự án, dùng dấu `/`, ví dụ `public/arctic-fox/arctic_fox_001.png`. Khi đọc ảnh, ghép `PROJECT_ROOT / image_path`; không phụ thuộc thư mục làm việc hay tên ổ đĩa của máy.

Nếu chỉ thay đổi `weights` trong `app/search/config.py`, chạy `.venv/Scripts/python.exe tools/reweight_animal_db.py`. Công cụ sao lưu dữ liệu, đọc 5 vector đã chuẩn hóa từ DB, ghép lại vector và fit PCA 128 chiều, cập nhật `combined`, `pca_features`, `pca_model_id`, metadata và file mô hình. Các cột đặc trưng riêng được giữ nguyên; thay đổi tham số trích xuất khác trọng số sẽ bị từ chối.

Nếu chỉ có phiên đăng nhập pgAdmin, chạy `--export-pgadmin` sau bước trích xuất rồi mở `output/database/load_animal_pgadmin.sql` trong Query Tool của database đích. Script này dùng server-side COPY trên PostgreSQL chạy cùng máy và cấu trúc 12 cột như bảng đã tạo trong pgAdmin; PostgreSQL phải có quyền đọc file CSV.

Giao diện tự tách nền (hoặc dùng alpha có sẵn), trích xuất đặc trưng và truy vấn PostgreSQL sau khi upload ảnh. Nút tìm kiếm cho phép chạy lại sau khi thay đổi Top-K/metric. Điền thông tin kết nối trong `.env` (đã loại khỏi Git), hoặc dùng các biến môi trường `PG*`. Trong PostgreSQL, các điểm cosine/L2 của 5 nhóm đặc trưng được tính bằng pgvector, cộng theo trọng số hiện tại và xếp hạng; khoảng cách PCA dùng để phân định khi điểm bằng nhau. Chỉ các hàng khớp `pca_model_id` và fingerprint cấu hình mới tham gia tìm kiếm. Giao diện không tự trích xuất lại kho ảnh hay fit lại PCA khi truy vấn.


## Quy trình trích xuất đặc trưng và nạp vectơ

Các tên hàm tương ứng với sơ đồ quy trình:

1. Đọc ảnh trong `tools/import_animal_db.py::extract_dataset` (số lớp phụ thuộc kho ảnh đầu vào).
2. `standardize_image` (`app/search/service.py`): chuẩn hóa RGBA 512×512, giữ tỉ lệ và alpha. `prepare_image` tạo các ảnh và mask phục vụ trích xuất.
3. `extract_feature_groups` (`app/search/pipeline.py`): trích xuất và chuẩn hóa L2 cho 5 nhóm HSV toàn cục, HSV không gian, LBP không gian, HOG và Gabor không gian.
4. `build_combined_vector` (`app/search/pipeline.py`): nhân mỗi nhóm với căn bậc hai trọng số rồi ghép thành vectơ 9224 chiều. Nhóm không hợp lệ khiến vectơ kết hợp trả về `None`.
5. `fit_pca` (`app/search/pca.py`): fit trên ma trận vectơ kết hợp của kho ảnh, trả về mean và components. Luồng nạp PostgreSQL yêu cầu đủ 128 thành phần; cần ít nhất 129 ảnh hợp lệ và dữ liệu đủ hạng.
6. `transform_with_pca` (`app/search/pca.py`): chiếu các vectơ kết hợp bằng mô hình đã fit. Ảnh truy vấn dùng lại đúng mean/components đã lưu.
7. `tools/import_animal_db.py` lưu mô hình và các vectơ, sau đó nạp vào PostgreSQL + pgvector bằng luồng nhập hiện có.

`extract_features` điều phối bước 3–4 cho cả ảnh kho và ảnh truy vấn. `LocalSearchIndex` gọi bước 5–6 khi xây dựng chỉ mục. Tên cũ `standardize_rgba` tiếp tục được hỗ trợ để tương thích. PCA dùng để phân định các kết quả có điểm tổng bằng nhau; điểm chính vẫn là tổng điểm từng nhóm theo trọng số.
