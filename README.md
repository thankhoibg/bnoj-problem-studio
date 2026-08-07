# BNOJ Problem Studio

Ứng dụng Streamlit biến một ý tưởng bài toán thành gói bài BNOJ hoàn chỉnh bằng API DeepSeek:

- đề Markdown theo format BNOJ;
- lời giải chuẩn C++17 và phần giải thích;
- generator Python sinh dữ liệu vào `MABAI/test01/MABAI.inp`, `MABAI.out`, ...;
- tạo tối đa 3 truy vấn API song song qua hàng đợi nền;
- lưu bền vững mọi lần chạy và mọi phiên bản vào SQLite;
- xem lại, chỉnh sửa thủ công hoặc nhờ AI sửa riêng từng phần;
- preview, chạy kiểm tra generator và tải ZIP.

## Cài đặt

Yêu cầu Python 3.10 trở lên.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Điền API key vào `.env`:

```dotenv
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

Tên model được cấu hình qua biến môi trường vì tên model khả dụng có thể khác theo tài khoản/endpoint. Có thể sửa ngay trong sidebar của app.

Chạy ứng dụng:

```powershell
streamlit run app.py
```

Sau đó mở địa chỉ Streamlit hiển thị trong terminal (thường là `http://localhost:8501`).

## Cấu hình bằng Streamlit secrets

Thay cho `.env`, tạo `.streamlit/secrets.toml`:

```toml
DEEPSEEK_API_KEY = "your_api_key_here"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"
```

Không commit `.env` hoặc `secrets.toml`; cả hai đã được thêm vào `.gitignore`.

## Quy trình sử dụng

1. Nhập ý tưởng, mã bài, số test và giới hạn, rồi bấm **Thêm vào hàng đợi**.
2. Có thể nhập ngay các bài tiếp theo; app xử lý tối đa 3 truy vấn đồng thời.
3. Mở **Lịch sử kết quả**, làm mới trạng thái và chọn một lần chạy để xem lại.
4. Chỉnh trực tiếp rồi lưu phiên bản mới, hoặc chọn đúng các phần cần AI sửa.
5. Đọc lại generator, chạy tạo test và tải ZIP.

## Lịch sử và tối ưu token

Dữ liệu được lưu tại `data/bnoj.sqlite3` (đã bị loại khỏi Git). Mỗi lần sinh bài là một job; kết quả khởi tạo và mọi chỉnh sửa tiếp theo là các revision bất biến. App lưu cả số input/output token do API báo về để theo dõi chi phí.

Chế độ **Sửa có mục tiêu bằng AI** không gửi lại toàn bộ gói bài. Người dùng chọn một hoặc vài trường như đề bài, code lời giải hoặc generator; request chỉ chứa giá trị hiện tại của các trường đó và phản hồi chỉ được phép chứa đúng các trường đã chọn. Các phần còn lại được ghép lại cục bộ rồi toàn bộ package được validation lại. Để tiết kiệm nhất, chỉ chọn đúng phần thực sự cần thay đổi.

API key không được lưu vào SQLite. Các job đang chạy chỉ giữ key trong bộ nhớ. Nếu tiến trình app bị tắt, những job đang chờ/chạy được đánh dấu thất bại khi khởi động lại và có thể gửi lại thủ công.

## An toàn và xử lý lỗi

Generator do AI sinh là code chưa đáng tin cậy. App giảm rủi ro bằng cách chạy Python isolated trong thư mục tạm, giới hạn thời gian, chỉ chuyển một số biến môi trường cần thiết và kiểm tra chính xác danh sách file đầu ra. Đây không phải sandbox bảo mật cấp hệ điều hành; chỉ chạy app trong môi trường/container không chứa dữ liệu nhạy cảm.

Lớp API có timeout, retry, thông báo lỗi dễ hiểu, bóc JSON dự phòng và validation bắt buộc cho các mục BNOJ/code. Nếu model trả nội dung sai schema, app dừng và hiển thị nguyên nhân để người dùng sinh lại.

## Cấu trúc dự án

```text
app.py                    Giao diện Streamlit
bnoj_app/models.py        Schema và validation
bnoj_app/prompts.py       Prompt/hợp đồng JSON
bnoj_app/deepseek.py      Client API và xử lý lỗi
bnoj_app/artifacts.py     Chạy generator, kiểm tra và đóng ZIP
bnoj_app/jobs.py          Hàng đợi worker chạy song song
bnoj_app/storage.py       SQLite lưu job và lịch sử phiên bản
```
