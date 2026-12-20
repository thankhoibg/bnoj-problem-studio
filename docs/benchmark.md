# Đo pipeline trên đề có sẵn đáp án (CodeContests)

Công cụ: `bench/codecontests_bench.py`. Pipeline chỉ được xem đề; đáp án tham chiếu là **bài nộp thật** trong
bộ dữ liệu CodeContests của DeepMind (bài nộp đúng + bài nộp đã bị Codeforces chấm sai trên bộ test đầy đủ),
nên không tốn token sinh code mẫu.

```
python bench/codecontests_bench.py evaluate --index 22 --only-official   # không tốn token
python bench/codecontests_bench.py run --index 22 --budget-usd 0.07 --skip-mutation
```

- `--budget-usd`: trần chi phí; ước tính theo bảng giá deepseek-flash (giờ cao điểm/thấp điểm), mọi token input
  tính là cache miss nên ước tính hơi cao hơn thực tế. Hết trần thì dừng gọi API.
- `--skip-mutation`: bỏ bước thử lời giải sai do AI viết (bài nộp sai thật đã thay vai trò này), tiết kiệm token.
- Chấm bài nộp với TL = 2 × TL gốc (`--tl-factor`) cho cả hai bộ test.

## Kết quả 20/12/2026: 1580C "Train Maintenance" (Codeforces, rating 2200)

| | Bộ test chính thức (CodeContests) | Bộ test pipeline sinh |
|---|---|---|
| Số test | 204 (input dài nhất 226 ký tự) | 40 (input dài nhất ~6 MB) |
| Bài nộp sai bị bắt | 72/138 (52%) | **138/138 (100%)**: 125 WA, 13 TLE |
| Bài nộp đúng bị đánh trượt | 0/15 | **0/15** |

- Lời giải chuẩn do pipeline viết qua **204/204** test chính thức; std và brute khớp 76 test; không cần vòng sửa.
- 66 bài nộp sai chỉ bộ test của pipeline bắt được; không bài nào chỉ bộ test chính thức bắt được.
- Lưu ý: test chính thức trong CodeContests của bài này bị cắt ngắn (Codeforces chỉ công khai phần đầu test lớn),
  nên mốc "chính thức" yếu hơn bộ test thật trên Codeforces.
- Chi phí: **~$0,048** (số dư thật giảm $0,05), giờ thấp điểm (Chủ nhật). Sinh bài 38,5 nghìn token output
  ($0,023, bước đắt nhất), kiểm chứng 39,8 nghìn token output. Thời gian: 126 s sinh + 147 s kiểm chứng.

Một bài chưa đủ để kết luận về mọi bài; nên chạy thêm các bài khác (nhất là bài nhiều đáp án, hình học,
số thực) khi có ngân sách.
