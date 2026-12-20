# BNOJ Problem Studio

Ứng dụng Streamlit biến một ý tưởng bài toán — dạng chữ hoặc ảnh chụp đề — thành gói bài BNOJ hoàn chỉnh bằng API DeepSeek:

- nhận đề bài dạng ảnh (PNG/JPEG/WebP/GIF) hoặc PDF, tối đa 12 trang/ảnh mỗi bài, kèm hoặc thay cho mô tả chữ;
- tải đề nhiều bài cùng lúc (nhiều file, mỗi file một hay nhiều bài) và tự tách thành từng bài, tự điền mã bài đọc được trong đề;
- kiểm chứng kiểu AutoCode: validator, test 4 chiến lược, đối chiếu std với lời giải trâu, tự sửa khi lệch, đo độ mạnh bộ test bằng lời giải sai điển hình;
- đề Markdown theo format BNOJ;
- lời giải chuẩn C++17 và phần giải thích;
- generator Python sinh dữ liệu vào `MABAI/test01/MABAI.inp`, `MABAI.out`, ...;
- tạo tối đa 3 truy vấn API song song qua hàng đợi nền;
- lưu bền vững mọi lần chạy và mọi phiên bản vào SQLite;
- xem lại, chỉnh sửa thủ công hoặc nhờ AI sửa riêng từng phần;
- preview, chạy kiểm tra generator và tải ZIP.

## Cài đặt

Yêu cầu Python 3.10 trở lên. Bước kiểm chứng cần thêm trình biên dịch C++17 (`g++` của MinGW-w64 trên Windows, hoặc `clang++`); có thể chỉ định đường dẫn bằng biến môi trường `BNOJ_CXX`.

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
DEEPSEEK_MODEL=deepseek-flash
```

Model mặc định là `deepseek-flash` (DeepSeek-V4.1-Flash): đây là model DeepSeek duy nhất đọc được ảnh và cũng là model rẻ nhất (off-peak $0.15/1M input cache miss, $0.6/1M output; giờ cao điểm gấp đôi). Mỗi ảnh tính tối đa ~1024 token input. `deepseek-v4-pro` không nhận ảnh — app sẽ báo lỗi nếu chọn nó cho truy vấn có ảnh. Tên cũ `deepseek-v4-flash` vẫn được API chấp nhận và chuyển sang cùng model.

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
DEEPSEEK_MODEL = "deepseek-flash"
```

Không commit `.env` hoặc `secrets.toml`; cả hai đã được thêm vào `.gitignore`.

## Quy trình sử dụng

1. Chế độ **Một bài**: nhập ý tưởng và/hoặc tải ảnh/PDF đề bài, mã bài, số test và giới hạn, rồi bấm **Thêm vào hàng đợi**.
   Với đề nhiều bài: chọn chế độ **Nhiều bài cùng lúc**, tải các file, chọn cách nhóm file, bấm **Phân tích bộ đề**, sửa bảng (mã bài, trang, TL/ML) rồi đưa các bài đã chọn vào hàng đợi.
2. Có thể nhập ngay các bài tiếp theo; app xử lý tối đa 3 truy vấn đồng thời.
3. Mở **Lịch sử kết quả**, làm mới trạng thái và chọn một lần chạy để xem lại.
4. Chỉnh trực tiếp rồi lưu phiên bản mới, hoặc chọn đúng các phần cần AI sửa.
5. Đọc lại generator, chạy tạo test và tải ZIP.

## Tải đề nhiều bài cùng lúc

PDF được render thành ảnh JPEG ngay trên máy (thư viện `pypdfium2`, không cần cài thêm phần mềm), tối đa 40 trang mỗi file. Có hai cách nhóm file:

- **Mỗi file là một đề riêng** (mặc định, tối đa 30 file, tổng 120 trang): mỗi file được phân tích riêng và song song (tối đa 4 lời gọi cùng lúc), nên file chỉ có một bài và file chứa nhiều bài đều được xử lý đúng. Nếu đề không ghi mã bài, mã lấy theo tên file (`tong chu so.png` → `TONG_CHU_SO`; file nhiều bài → `TEN_1`, `TEN_2`...). File nào phân tích lỗi thì cả file được coi là một bài và có cảnh báo. Cột *File* cho biết bài nằm ở file nào.
- **Tất cả file là các trang của cùng một bộ đề**: dùng khi một bộ đề được chụp thành nhiều ảnh hoặc một bài trải trên nhiều file. Các file được ghép theo đúng thứ tự tải lên (tối đa 40 trang).

Trong bảng, số trang được đánh liên tục qua mọi file, bắt đầu từ 1 (xem số trang dưới mỗi ảnh xem trước).

Mỗi lời gọi phân tích gửi tất cả các trang của file (hoặc của bộ đề) (mỗi trang tối đa ~1024 token input) và chỉ nhận về danh sách bài ngắn gọn: mã bài, tiêu đề, các trang liên quan, tóm tắt, TL/ML nếu đề có ghi. Cột *Nguồn mã* cho biết mã được đọc từ đề (📄) hay do AI tự đặt (🤖). Mã sai ký tự được chuẩn hóa, mã trùng được thêm hậu tố.

Khi đưa vào hàng đợi, mỗi bài là một job riêng và chỉ gửi kèm các trang của bài đó. Mã bài vẫn sửa được về sau trong **Lịch sử kết quả** (nút **Đổi mã bài**); tên file test và ZIP dùng mã mới.

## Tạo contest Themis

Trang **Tạo contest Themis** liệt kê các bài đã sinh xong. Tick chọn bài, sửa TL/ML/điểm nếu cần, đặt tên contest và thư mục chứa (mặc định `generated/themis`, đổi bằng biến `BNOJ_THEMIS_DIR`), rồi bấm **Tạo contest**. App ghi ra:

```
<Tên contest>/
  Problem/<MÃ>/Settings.cfg            cấu hình bài (XML nén zlib, giống file Themis tạo)
  Problem/<MÃ>/001/<MÃ>.inp, <MÃ>.out
  Problem/<MÃ>/002/...
  Participant/Unverified-Jury/<MÃ>.cpp lời giải của từng bài
```

- Bài đã kiểm chứng dùng bộ test đã kiểm chứng; bài chưa kiểm chứng được chạy generator của phiên bản mới nhất (theo số test và seed của bài).
- Điểm mỗi test = điểm của bài / số test. Trình chấm mặc định `C1LinesWordsIgnoreCase.dll` (so từng dòng/từ, không phân biệt hoa thường).
- Mặc định đọc/ghi file `<MÃ>.INP`/`<MÃ>.OUT` như kỳ thi HSG: lời giải Jury được tự thêm `freopen` (chỉ khi file input tồn tại, nên vẫn chạy được với stdin). Bỏ chọn để dùng stdin/stdout.
- Bài có nhiều đáp án đúng hoặc output số thực được tạo checker riêng theo trình chấm **C7External** của Themis (tài liệu Themis: checker đặt tên `Check<MÃ>.exe` trong thư mục bài, nhận 2 dòng stdin là thư mục test và thư mục hoạt động, in nhận xét và dòng cuối là điểm 0..1):
  - Bài số thực: checker C++ mẫu so token với cùng sai số như lúc kiểm chứng.
  - Bài nhiều đáp án: AI chuyển checker Python đã kiểm chứng sang C++ dùng testlib bản hỗ trợ Themis (`bnoj_app/vendor/`). Bản C++ chỉ được dùng khi cho cùng kết luận với checker Python trên mọi test, trên các output bị làm hỏng có chủ đích và trên các output thay thế do AI đề xuất; lệch thì gửi lại AI sửa (tối đa 3 lần). Sau đó được biên dịch tĩnh (`-DTHEMIS -static`) và chạy thử theo đúng giao thức Themis.
  - Checker được lưu theo phiên bản bài và bộ test, lần xuất sau dùng lại ngay. Mã nguồn và header nằm trong `Checkers/` của contest; biên dịch không có `-DTHEMIS` sẽ được checker testlib thường cho các OJ khác.
- Không ghi đè folder contest đã có nội dung. Có nút tải contest dạng ZIP.

## Kiểm chứng kiểu AutoCode

Cài đặt lại từ mô tả thuật toán của [AutoCode](https://arxiv.org/abs/2510.12803) (ICLR 2026; bài báo không công bố mã nguồn hay prompt), cộng thêm vài bước để xử lý đề đọc từ ảnh. Có hai cách chạy:

- Tích **🧪 Tự kiểm chứng sau khi sinh** khi tạo truy vấn hoặc khi đưa bộ đề đã tách vào hàng đợi (mặc định bật nếu máy có g++).
- Bấm **🧪 Kiểm chứng phiên bản đang xem** trong **Lịch sử kết quả**, ví dụ sau khi sửa tay.

Tác vụ chạy nền, thường mất 3–8 phút và vài cent mỗi bài. Danh sách bài hiển thị trạng thái 🧪 của lần kiểm chứng gần nhất.

1. **Đối chiếu với đề gốc** (chỉ khi bài có ảnh/PDF): một lời gọi đọc ảnh độc lập chép nguyên văn ví dụ và liệt kê sai khác nội dung (ràng buộc, format, modulo...) giữa đề viết lại và đề gốc. Lớp chữ của PDF được gửi kèm làm bằng chứng phụ. Ví dụ chép từ ảnh là đáp án chuẩn: output sai trong đề viết lại bị thay, ví dụ bị thiếu được thêm vào bộ kiểm tra.
2. **Ví dụ trong đề**: lời giải (std) phải khớp.
3. **Validator** (Alg. 1): 40 input mẫu (10 hợp lệ, 30 gần hợp lệ) và 3 validator; chọn validator phân loại đúng nhiều nhất và chấp nhận mọi ví dụ.
4. **Cách chấm / Checker** (Alg. 3): LLM phân loại bài so chính xác, so số thực (kèm sai số) hay có nhiều đáp án. Bài nhiều đáp án có 3 checker ứng viên, được chọn bằng khoảng 40 tình huống chấm sẵn (output chuẩn của tình huống do std tính). Mọi phép so sau đó đều đi qua checker.
5. **Generator** (Alg. 2): 4 chiến lược `small` / `random` / `extreme` / `tle`; mọi input được lọc bằng validator và khử trùng.
6. **Kiểm chứng kép**: std so với lời giải trâu (Python, viết độc lập, không xem std); brute được phép quá giờ trên test lớn.
7. **Tự sửa** (khác AutoCode, vốn loại bài): khi lệch, gửi phản ví dụ nhỏ nhất cho LLM phân xử bên nào sai và sửa, tối đa 2 vòng.
8. **Mutation**: LLM viết 6 lời giải sai điển hình (tràn số, sai biên, thiếu trường hợp đặc biệt, tham lam sai, O(n²)...). Mutant lọt qua mọi test thì sinh thêm test nhắm mục tiêu.
9. **Time limit**: đo lại std tuần tự trên các test nặng nhất. TL đề xuất = 2.5 × thời gian lâu nhất, làm tròn 100 ms, tối thiểu 0.5 s. Các mutant "chậm" (luôn đúng nhưng bị TLE) phải TLE với TL đề xuất. Nút **Áp dụng TL đề xuất** cập nhật cấu hình bài.
10. **Chọn bộ test cuối**: ví dụ, rồi các test bắt được mỗi mutant, rồi chia theo chiến lược, ưu tiên output khác nhau. Output tính bằng std đã kiểm chứng.

Kết quả lưu thành phiên bản mới, kèm `brute.py`, `validator.py`, `gen_tests.py`, `checker.py` trong thư mục `verify/` của ZIP. Bộ test lưu trong SQLite.

Hạn chế đã biết:
- Std và brute đều do LLM viết nên vẫn có thể sai giống nhau. Đối chiếu ví dụ với ảnh gốc giảm rủi ro này với bài từ ảnh.
- Mutant "lọt qua" có thể thực ra tương đương lời giải đúng: giao diện hiển thị code để người ra đề tự xem.
- Thời gian đo trên máy chạy app, chỉ để tham khảo so với máy chấm.
- Trên Windows, chương trình C++ được biên dịch với stack 256 MB; đặt `BNOJ_STACK_MB` bằng stack của máy chấm (ví dụ 63 cho cấu hình `--stack,66060288`) để bắt được lời giải đệ quy tràn stack.
- Khi đối chiếu phát hiện sai khác nội dung (ràng buộc, format...), nút **🪄 Nhờ AI sửa đề theo đề gốc** gửi riêng phần đề cùng ảnh gốc để sửa; nên kiểm chứng lại phiên bản mới.
- Checker là script Python theo hợp đồng `checker.py input output answer`; cần chuyển sang định dạng của hệ thống chấm nếu khác.
- Chưa hỗ trợ bài tương tác (Alg. 4).

## Lịch sử và tối ưu token

Dữ liệu được lưu tại `data/bnoj.sqlite3` (đã bị loại khỏi Git). Mỗi lần sinh bài là một job; kết quả khởi tạo và mọi chỉnh sửa tiếp theo là các revision bất biến. App lưu cả số input/output token do API báo về để theo dõi chi phí.

Chế độ **Sửa có mục tiêu bằng AI** không gửi lại toàn bộ gói bài. Người dùng chọn một hoặc vài trường như đề bài, code lời giải hoặc generator; request chỉ chứa giá trị hiện tại của các trường đó và phản hồi chỉ được phép chứa đúng các trường đã chọn. Các phần còn lại được ghép lại cục bộ rồi toàn bộ package được validation lại. Để tiết kiệm nhất, chỉ chọn đúng phần thực sự cần thay đổi.

Ảnh đề bài được lưu cùng job (bảng `job_images`) để xem lại. Khi nhờ AI sửa, ảnh gốc chỉ được gửi lại nếu bật ô **Gửi kèm ảnh đề gốc**.

API key không được lưu vào SQLite. Các job đang chạy chỉ giữ key trong bộ nhớ. Nếu tiến trình app bị tắt, những job đang chờ/chạy được đánh dấu thất bại khi khởi động lại và có thể gửi lại thủ công.

## An toàn và xử lý lỗi

Generator do AI sinh là code chưa đáng tin cậy. App giảm rủi ro bằng cách chạy Python isolated trong thư mục tạm, giới hạn thời gian, chỉ chuyển một số biến môi trường cần thiết và kiểm tra chính xác danh sách file đầu ra. Đây không phải sandbox bảo mật cấp hệ điều hành; chỉ chạy app trong môi trường/container không chứa dữ liệu nhạy cảm.

Lớp API có timeout, retry, thông báo lỗi dễ hiểu, bóc JSON dự phòng và validation bắt buộc cho các mục BNOJ/code. Nếu model trả nội dung sai schema, app dừng và hiển thị nguyên nhân để người dùng sinh lại.

## Cấu trúc dự án

```text
app.py                    Giao diện Streamlit
bnoj_app/models.py        Schema và validation
bnoj_app/images.py        Kiểm tra ảnh, render PDF thành ảnh trang
bnoj_app/prompts.py       Prompt/hợp đồng JSON
bnoj_app/deepseek.py      Client API và xử lý lỗi
bnoj_app/artifacts.py     Chạy generator, kiểm tra và đóng ZIP
bnoj_app/themis.py        Xuất contest Themis (Settings.cfg, test, lời giải Jury)
bnoj_app/themis_checker.py Checker C7External cho Themis (dịch từ checker Python + đối chiếu)
bnoj_app/runner.py        Biên dịch/chạy C++ và Python, so output, tách ví dụ trong đề
bnoj_app/autocode.py      Pipeline kiểm chứng kiểu AutoCode
bnoj_app/jobs.py          Hàng đợi worker chạy song song
bnoj_app/storage.py       SQLite lưu job và lịch sử phiên bản
```
