# Nghiệm thu: đề bằng ảnh/PDF, tách bộ đề và kiểm chứng kiểu AutoCode

Nhánh: `feature/vision-split-autocode`. Mọi số liệu dưới đây lấy từ lần chạy thật với API DeepSeek (`deepseek-flash`) trên máy phát triển (Windows, MinGW g++ 12), tháng 12/2026.

## 1. Chức năng đã thêm

| Chức năng | Ở đâu trong app |
|---|---|
| Gửi ảnh đề bài (PNG/JPEG/WebP/GIF, tối đa 12 ảnh), model mặc định `deepseek-flash` (model DeepSeek duy nhất đọc ảnh, rẻ nhất) | **Tạo truy vấn** |
| Tách bộ đề PDF/nhiều ảnh thành từng bài: mã bài đọc từ đề, trang của từng bài, TL/ML; sửa trong bảng rồi đưa vào hàng đợi | **Tách bộ đề (PDF/nhiều ảnh)** |
| Đổi mã bài sau khi sinh | **Lịch sử kết quả** → ô *Mã bài* |
| Kiểm chứng kiểu AutoCode (chạy nền, lưu thành phiên bản mới, bộ test đã kiểm chứng lưu trong SQLite) | **Lịch sử kết quả** → *🧪 Kiểm chứng*; hoặc tích *Tự kiểm chứng sau khi sinh* |
| Áp dụng TL đề xuất, nhờ AI sửa đề theo đề gốc từ kết quả kiểm chứng | Khu vực kết quả kiểm chứng |

Các bước của pipeline kiểm chứng được mô tả trong README, mục *Kiểm chứng kiểu AutoCode*.

## 2. Thử nghiệm thật

Đề thử: PVHOI mùa 5 – 2024, ngày 1 (7 trang, 3 bài), tải từ oj.vnoi.info. Ở mọi thử nghiệm, kết quả của pipeline đều được tôi **kiểm tra độc lập** bằng lời giải trâu tự viết từ đề gốc, không dùng code do LLM sinh.

| # | Thử nghiệm | Kết quả của pipeline | Kiểm tra độc lập |
|---|---|---|---|
| 1 | Tách bộ đề 7 trang | Đúng 3 mã bài ROADSIGNS / DOUBLESEA / GEOMETRIC, đúng trang (kể cả trang 6 dùng chung), ML 512; 5 giây, ~$0.001 | Đối chiếu tay với PDF |
| 2 | GEOMETRIC, cài lỗi vào std (ví dụ trong đề vẫn đúng, sai từ n = 63) | Phát hiện 15 test lệch; LLM chỉ đúng nguyên nhân, sửa std; vòng 2 khớp toàn bộ | Std đã sửa khớp brute của tôi với n = 1..300 |
| 3 | ROADSIGNS: sinh từ ảnh rồi kiểm chứng | Đạt; mutation bắt 5/6 lời giải sai; 1 mutant "sống sót" | Std khớp 1500/1500 test ngẫu nhiên. Mutant sống sót được chứng minh là tương đương lời giải đúng (cảnh báo nhầm), không phải test yếu |
| 4 | PAIRSUM (bài nhiều đáp án, đề do tôi đặt) | Tự nhận ra cần checker, chọn checker 42/42 tình huống; bắt 6/6 mutant; TL đề xuất 0.5 s, lời giải O(n²) bị TLE | Checker đúng 939/939 trường hợp tôi tự liệt kê (mọi cặp đúng/sai, -1) |
| 5 | GEOMETRIC, cố ý chép sai ví dụ trong đề (`7 8` → `7 9`) | Bước đối chiếu ảnh gốc phát hiện, dùng `7 8` làm đáp án chuẩn. Vòng sửa xác định đúng **brute sai, std đúng** và chỉ sửa brute | Std không bị thay đổi |
| 6 | DOUBLESEA (khó nhất: cây, n, q ≤ 5·10⁵, có hình vẽ), chạy đúng chuỗi trong app: tách đề → sinh → tự kiểm chứng | Bước đối chiếu bắt được **lỗi thật do LLM khi sinh đề**: đề gốc S = max(Σk, Σm), đề viết lại S = Σk + Σm. Nút sửa đề sửa đúng, giữ nguyên ví dụ | Std khớp brute của tôi 400/400. Đối chiếu tay với trang 4 của PDF |

| 7 | Hồi quy cuối với code cuối cùng: ROADSIGNS chạy trọn chuỗi trong app | Mọi bước đạt; đối chiếu đề gốc không có sai khác; bắt 5/6 mutant; 10,5 phút | Std khớp 1500/1500. Mutant sống sót (`if` thay `while` khi thu hẹp cửa sổ) không sai ở test nào trong 1500 test nhỏ: nhiều khả năng tương đương |

Chi phí và thời gian (giờ thấp điểm): sinh một bài khoảng $0.02–0.03 và 0.5–3 phút; kiểm chứng khoảng $0.04–0.08 và 4–7 phút mỗi bài.

## 3. Lỗi tìm ra và đã sửa trong quá trình thử

- **Treo vô hạn khi chạy chương trình với input lớn trên Windows.** `subprocess.run(input=…, timeout=…)` ghi stdin trước khi đếm giờ, nên chương trình không đọc hết input làm treo mãi. Đã chuyển sang truyền stdin bằng file và thêm test hồi quy.
- **"Sửa có mục tiêu bằng AI" (chức năng cũ) bị cắt JSON.** Giới hạn `max_tokens` cũ quá thấp với model có suy luận. Đã nâng giới hạn, báo lỗi rõ khi bị cắt và chịu được phản hồi bọc trong object khác hoặc thừa khóa.
- **Bước mutation chạy hơn 10 phút với DOUBLESEA.** Đã chuyển sang dừng chạy một mutant khi đã có 3 test bắt được nó; bước này giờ còn 9 giây.
- **Đo thời gian std bị nhiễu do chạy song song.** Đã đo lại tuần tự trên các test nặng nhất.

## 4. Cách tự kiểm tra

```powershell
git checkout feature/vision-split-autocode
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q          # 27 test, khoảng 2 phút (cần g++ cho phần kiểm chứng)
streamlit run app.py
```

Gợi ý kịch bản nghiệm thu:
1. **Tách bộ đề**: tải PDF đề PVHOI, bấm *Phân tích bộ đề*, kiểm tra bảng, để tích *Tự kiểm chứng từng bài*, đưa vào hàng đợi.
2. **Lịch sử kết quả**: theo dõi trạng thái 🧪, xem báo cáo từng bước, bảng mutant, TL đề xuất, ZIP (có `verify/`).
3. **DOUBLESEA**: nếu báo cáo có sai khác lớn với đề gốc, bấm *Nhờ AI sửa đề theo đề gốc*, rồi kiểm chứng lại phiên bản mới.

## 5. Hạn chế còn lại

- Std và brute đều do LLM viết. Bước đối chiếu với ảnh gốc và mutation giảm rủi ro nhưng không loại bỏ hoàn toàn.
- Mutant "sống sót" có thể là cảnh báo nhầm (thử nghiệm 3), cần người xem code.
- Thời gian đo trên máy chạy app, không phải máy chấm. Đặt `BNOJ_STACK_MB` theo stack của máy chấm để bắt lỗi tràn stack.
- Checker là script Python theo hợp đồng `checker.py input output answer`; cần chuyển định dạng nếu hệ thống chấm khác.
- Chưa hỗ trợ bài tương tác (Algorithm 4 của AutoCode).
- Lớp chữ PDF chỉ dùng làm bằng chứng phụ khi đối chiếu, không đưa vào prompt sinh đề (chỉ số trên bị hỏng, bảng bị trộn cột).
