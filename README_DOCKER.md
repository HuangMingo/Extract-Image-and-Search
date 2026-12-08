# Triển khai với Docker

Hướng dẫn triển khai dự án trên máy Windows khác bằng PowerShell. Cấu hình hiện tại chạy PostgreSQL 18 và pgvector trong Docker; ứng dụng Python/Gradio chạy trên Windows.

## 1. Chuẩn bị trên máy mới

- Cài Docker Desktop, bật Linux containers và khởi động Docker Engine.
- Cài Python 3.11 để chạy ứng dụng. Không cần cài PostgreSQL trên Windows.
- Có Internet để tải image, thư viện Python và các checkpoint ở lần chạy đầu.
- pgAdmin là tùy chọn; có thể restore bằng công cụ trong container mà không cài pgAdmin.

Kiểm tra:

```powershell
docker version
docker compose version
py -3.11 --version
```

`docker version` cần hiển thị được cả Client và Server.

## 2. Chuyển mã nguồn và dữ liệu sang máy mới

Clone repo hoặc sao chép dự án, bao gồm `Dockerfile` và `compose.yaml`. Gửi kèm các dữ liệu sau:

| Thành phần | Mục đích |
|---|---|
| File backup DB đầy đủ, ưu tiên định dạng Custom của pg_dump/pgAdmin | Khôi phục cấu trúc bảng và dữ liệu |
| Thư mục `public` | Ảnh mà các đường dẫn trong bảng `animal` tham chiếu tới |
| `output/database/pca_model.npz` | Mô hình PCA khớp với dữ liệu trong backup |

Backup DB không chứa ảnh trong `public` hoặc file mô hình PCA. Không fit lại PCA khi chỉ chuyển máy. File PCA cần là bản tương ứng với thời điểm backup DB.

Repo đang bỏ qua thư mục `output` và file `.env` trong Git; chỉ clone repo sẽ không có các file này. Kiểm tra file backup có dung lượng lớn hơn 0; đuôi `.backup` không bảo đảm đó là backup hợp lệ.

Các lệnh tiếp theo đều chạy tại thư mục gốc dự án, nơi chứa `compose.yaml`.

## 3. Tạo cấu hình kết nối trên máy mới

Nếu máy mới chưa có `.env`, tạo từ mẫu:

```powershell
Copy-Item .env.example .env
```

Nếu đã có `.env`, chỉnh file hiện có, không chép đè. Đối với cấu hình Docker hiện tại, sử dụng:

```dotenv
PGHOST='localhost'
PGPORT='5433'
PGDATABASE='BTL'
PGUSER='postgres'
PGPASSWORD='thay_bang_mat_khau_cua_ban'
```

Chọn mật khẩu cho máy mới trước lần khởi tạo container đầu tiên. Compose lấy `PGPASSWORD` để khởi tạo tài khoản PostgreSQL. Đổi giá trị này trong `.env` sau khi volume đã có DB không tự đổi mật khẩu tài khoản trong DB.

Cổng được ánh xạ là `127.0.0.1:5433:5432`: ứng dụng trên Windows kết nối `localhost:5433`, Docker chuyển tới PostgreSQL tại cổng `5432` trong container. PostgreSQL Windows đang dùng cổng `5432` có thể tiếp tục chạy.

Nếu PowerShell đã có biến môi trường `PG*`, chúng được ưu tiên hơn `.env` khi ứng dụng kết nối. Đảm bảo chúng không trỏ tới DB khác.

## 4. Build image và khởi động container

`Dockerfile` hiện tại:

```dockerfile
FROM pgvector/pgvector:pg18
```

`compose.yaml` hiện tại:

```yaml
name: hcsdldpt
services:
  db:
    build: .
    image: hcsdldpt-postgres:18
    container_name: hcsdldpt-db
    environment:
      POSTGRES_DB: BTL
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: ${PGPASSWORD:?Thieu PGPASSWORD trong .env}
    ports:
      - "127.0.0.1:5433:5432"
    volumes:
      - animal_db_data:/var/lib/postgresql
    restart: unless-stopped

volumes:
  animal_db_data:
```

Khởi chạy:

```powershell
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs db
docker compose exec db pg_isready -U postgres -d BTL
```

`--build` yêu cầu build image trước khi chạy; Docker sử dụng cache nếu có. Image nền sẽ được tải khi chưa có trên máy. Project là `hcsdldpt`, image là `hcsdldpt-postgres:18`, container là `hcsdldpt-db`.

Chờ log `database system is ready to accept connections` và kết quả `accepting connections` trước khi restore. Trạng thái `Started` chỉ cho biết container đã khởi động, chưa bảo đảm DB sẵn sàng.

DB `BTL` được tạo ở lần khởi tạo volume đầu tiên. Image đã chứa phần mềm pgvector nhưng chưa chứa dữ liệu dự án. Không chạy `database/create_animal.sql` trước khi restore backup đầy đủ, vì backup sẽ tạo các bảng.

## 5. Restore backup vào BTL

Chỉ thực hiện một trong hai cách sau trên DB đích còn trống. Không restore lặp lại vào DB đã có bảng và dữ liệu.

### Cách A: Dùng công cụ có sẵn trong container

Ví dụ đặt bản backup Custom của bạn tại `database/BTL.backup`. Đây là đường dẫn ví dụ; thay bằng đúng vị trí file thực tế, đặt đường dẫn trong dấu nháy nếu có khoảng trắng.

```powershell
docker compose cp "./database/BTL.backup" db:/tmp/BTL.backup
docker compose exec db pg_restore --list /tmp/BTL.backup
docker compose exec db pg_restore -U postgres -d BTL --no-owner --no-privileges --exit-on-error --single-transaction --verbose /tmp/BTL.backup
```

Lệnh `--list` kiểm tra archive có đọc được không; nếu lỗi thì dừng và kiểm tra đúng file/định dạng. Lệnh restore dùng tài khoản và công cụ PostgreSQL trong container, không cần cài PostgreSQL client trên Windows. Backup đầy đủ sẽ khôi phục cả khai báo extension `vector`.

Nếu backup dạng Plain SQL, sao chép file SQL rồi dùng `psql` thay cho `pg_restore`:

```powershell
docker compose cp "./database/BTL.sql" db:/tmp/BTL.sql
docker compose exec db psql -U postgres -d BTL -v ON_ERROR_STOP=1 -f /tmp/BTL.sql
```

### Cách B: Dùng pgAdmin trên Windows

Trong pgAdmin, chọn **Register → Server**:

| Trường | Giá trị |
|---|---|
| Name | HCSDLDPT Docker |
| Host name/address | localhost |
| Port | 5433 |
| Maintenance database | postgres |
| Username | postgres |
| Password | Mật khẩu đã đặt trong `.env` |

Mở server mới → **Databases → BTL → chuột phải → Restore**. Chọn đúng file và định dạng backup. Với bản Custom, dùng Restore; Plain SQL dùng cách `psql` ở trên. Nếu backup có owner hoặc quyền của tài khoản không tồn tại trên máy mới, chọn bỏ khôi phục Owner/Privileges hoặc dùng Cách A.

Kiểm tra log restore để chắc chắn không có lỗi. Hướng dẫn `localhost` này áp dụng cho pgAdmin chạy trực tiếp trên Windows; pgAdmin chạy trong container cần địa chỉ như `host.docker.internal` và cổng `5433` để truy cập qua Docker Desktop.

## 6. Kiểm tra sau khi restore

```powershell
docker compose exec db psql -U postgres -d BTL -c "SELECT current_database(), version();"
docker compose exec db psql -U postgres -d BTL -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
docker compose exec db psql -U postgres -d BTL -c "SELECT COUNT(*) AS total_images, COUNT(DISTINCT class_name) AS total_classes FROM public.animal;"
docker compose exec db psql -U postgres -d BTL -c "SELECT DISTINCT pca_model_id FROM public.animal;"
```

Đối chiếu số ảnh, số lớp và model ID với DB nguồn tại thời điểm backup. Giữ nguyên cấu hình trích xuất và trọng số tương ứng với backup và mô hình PCA.

## 7. Chạy ứng dụng trên máy mới

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/import_animal_db.py --check
.\.venv\Scripts\python.exe run.py
```

`--check` chỉ kiểm tra kết nối và cấu trúc bảng, không nạp lại dữ liệu. Sau khi restore không cần chạy lại trích xuất, `--load-only` hay fit PCA. Mở địa chỉ Gradio được in trong terminal và thử tìm kiếm một ảnh để kiểm tra cả kết nối DB, ảnh và mô hình PCA.

Lần chạy đầu các chức năng xử lý ảnh có thể tải checkpoint BiRefNet (`birefnet-general`). Ứng dụng không tải hoặc chạy YOLO-World. Có thể gửi kèm checkpoint/cache phù hợp nếu máy đích không có Internet.

## 8. Các lần chạy sau

Khởi động DB rồi ứng dụng:

```powershell
docker compose up -d
.\.venv\Scripts\python.exe run.py
```

Không cần restore lại mỗi lần chạy. Dữ liệu nằm trong volume `hcsdldpt_animal_db_data`, tách khỏi image.

Tạm dừng DB:

```powershell
docker compose stop
```

Gỡ container và network, giữ volume:

```powershell
docker compose down
```

Không dùng `docker compose down -v` khi cần giữ dữ liệu vì `-v` xóa volume. Đổi tên project mặc định cũng đổi tên volume được dùng; giữ `name: hcsdldpt` để các lần chạy dùng cùng volume.

## 9. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| Docker Desktop is unable to start | Khởi động/sửa Docker Desktop trước, kiểm tra `docker version` có Server |
| Pull access denied cho hcsdldpt-postgres | Dùng `docker compose up -d --build` để build image local từ Dockerfile |
| Container name already in use | Kiểm tra `docker ps -a`; nếu là project cũ của chính dự án, chạy `docker compose -p <ten-project-cu> down` trước, không thêm `-v` |
| Port 5433 already allocated | Chọn cổng host còn trống trong `ports`, cập nhật `PGPORT` trên máy mới cho khớp rồi chạy lại Compose |
| Password authentication failed | Kiểm tra mật khẩu thực tế trong DB, `.env` và biến môi trường; sửa `.env` không tự đổi mật khẩu DB đã tạo |
| Relation already exists khi restore | DB đích đã có bảng; không tiếp tục restore lặp lại, kiểm tra dữ liệu đích trước khi quyết định thay thế |
| Không tìm thấy ảnh | Chuyển đủ thư mục `public`, giữ đường dẫn tương đối như DB nguồn |
| Không có hoặc không khớp mô hình PCA | Chuyển đúng `output/database/pca_model.npz` đi kèm backup và dùng cấu hình trích xuất tương ứng |

## Tài liệu tham khảo

- [Docker Compose up](https://docs.docker.com/reference/cli/docker/compose/up/)
- [PostgreSQL 18 pg_restore](https://www.postgresql.org/docs/18/app-pgrestore.html)
- [pgvector Docker image](https://github.com/pgvector/pgvector#docker)
