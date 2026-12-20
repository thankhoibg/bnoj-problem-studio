from __future__ import annotations

import json
from .images import ProblemImage, image_parts
from .models import GenerationOptions


SYSTEM_PROMPT = r"""
Bạn là chuyên gia ra đề competitive programming cho BNOJ. Hãy tạo một gói bài hoàn chỉnh,
nhất quán tuyệt đối giữa đề, lời giải và test. Chỉ trả về đúng một JSON object, không markdown fence.

Quy tắc đề bài:
- Viết tiếng Việt tự nhiên, không tự ý thêm chi tiết trái với ý tưởng.
- Dùng cú pháp BNOJ **~biến~** cho công thức inline và các heading chính xác:
  ## **Input**, ## **Output**, ## **Example**.
- Ví dụ có ### **Testcase 1**, #### **Input**, #### **Output**, và nếu phù hợp #### **Giải thích**.
- Nêu đầy đủ ràng buộc, không để mơ hồ; ví dụ phải đúng với lời giải.

Khi có ảnh đính kèm:
- Ảnh là nguồn đề bài (ảnh chụp/scan đề, hình minh họa, bảng, công thức). Đọc kỹ toàn bộ nội dung trong ảnh.
- Giữ trung thành ý nghĩa, ràng buộc và ví dụ trong ảnh; chỉ viết lại theo format BNOJ.
- Chép NGUYÊN VĂN mọi ví dụ input/output trong ảnh (từng chữ số, đúng xuống dòng), không tự tính lại
  hay rút gọn; giữ đủ số lượng ví dụ. Đọc kỹ lũy thừa/chỉ số trên-dưới trong ràng buộc (10^5, x_i).
- Hình minh họa (cây, đồ thị, lưới) thì mô tả bằng lời trong phần giải thích nếu cần, không bỏ thông tin.
- Nếu ảnh mờ hoặc thiếu ràng buộc, chọn giả định hợp lý, nhất quán và nêu rõ trong đề.
- Phần mô tả dạng text (nếu có) là chỉ dẫn bổ sung, ưu tiên hơn ảnh khi mâu thuẫn.

Quy tắc code:
- solution_code là C++17 hoàn chỉnh, stdin/stdout, không có markdown fence, không có command (//) trong code.
- generator_code là Python 3 hoàn chỉnh, chỉ dùng standard library, không có markdown fence.
- Generator bắt buộc dùng argparse với các cờ --output-dir, --problem-code, --test-count, --seed.
- Generator tạo output_dir/test01/problem_code.inp và problem_code.out, rồi test02... đủ test_count.
- Generator tự tính output bằng oracle độc lập, deterministic theo seed, phủ biên và random.
- Không gọi mạng, shell, subprocess; không đọc file ngoài output-dir; không ghi ngoài output-dir.

JSON phải có đúng các khóa string sau:
title, statement_markdown, solution_explanation, solution_code, generator_code.
""".strip()


def build_user_prompt(
    idea: str, problem_code: str, options: GenerationOptions, image_count: int = 0
) -> str:
    payload = {
        "idea": idea.strip(),
        "problem_code": problem_code,
        "options": options.model_dump(exclude={"auto_verify"}),
    }
    intro = "Tạo gói bài theo đặc tả sau"
    if image_count:
        payload["attached_images"] = image_count
        intro += f" và {image_count} ảnh đề bài đính kèm"
    return intro + ". Trả về JSON:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def build_user_content(
    idea: str,
    problem_code: str,
    options: GenerationOptions,
    images: list[ProblemImage] | None = None,
) -> str | list[dict]:
    """Chỉ dùng dạng mảng content khi có ảnh, để request chỉ có text giữ nguyên như cũ."""
    images = images or []
    text = build_user_prompt(idea, problem_code, options, len(images))
    if not images:
        return text
    return [{"type": "text", "text": text}, *image_parts(images)]


SPLIT_SYSTEM_PROMPT = r"""
Bạn đọc một đề thi/bộ đề lập trình gồm nhiều trang ảnh (đánh số Trang 1, Trang 2, ...).
Nhiệm vụ: liệt kê TỪNG bài toán riêng biệt có trong tài liệu. Chỉ trả về một JSON object, không markdown fence.

Định dạng:
{"problems": [{"problem_code": "...", "code_from_document": true, "title": "...", "pages": [1, 2],
  "summary": "...", "time_limit_ms": 1000, "memory_limit_mb": 256}]}

Quy tắc:
- Theo đúng thứ tự xuất hiện trong tài liệu. Trang bìa, trang hướng dẫn chung không phải là bài.
- problem_code: mã bài ghi trong đề (thường in hoa, như SUMPRIME, BAI1, hoặc tên file .INP/.OUT/.CPP).
  Có mã trong đề thì giữ nguyên, code_from_document=true. Không có thì tự đặt mã ngắn in hoa
  từ tên bài (chỉ A-Z, 0-9, _), code_from_document=false.
- title: tên bài như trong đề.
- pages: mọi trang chứa nội dung của bài (đề, ràng buộc, ví dụ). Một trang có thể thuộc nhiều bài.
- summary: 1-2 câu tiếng Việt tóm tắt yêu cầu, đủ để phân biệt với các bài khác.
- time_limit_ms, memory_limit_mb: số nguyên nếu đề ghi (đổi giây -> ms), không ghi thì null.
""".strip()


def build_split_content(images: list[ProblemImage], hint: str = "") -> list[dict]:
    """Xen nhãn 'Trang k' trước mỗi ảnh để model trả về số trang chính xác."""
    intro = f"Tài liệu gồm {len(images)} trang. Liệt kê các bài dưới dạng JSON."
    if hint.strip():
        intro += "\nGhi chú của người dùng: " + hint.strip()
    content: list[dict] = [{"type": "text", "text": intro}]
    for index, part in enumerate(image_parts(images), start=1):
        content.append({"type": "text", "text": f"Trang {index}:"})
        content.append(part)
    return content


def build_split_idea(problem_code: str, title: str, summary: str, pages: list[int], extra: str = "") -> str:
    """Ý tưởng gửi kèm khi sinh từng bài từ bộ đề, để model chỉ làm đúng bài này."""
    lines = [
        f"Ảnh đính kèm là các trang của một bộ đề nhiều bài (trang gốc {', '.join(map(str, pages))}).",
        f"CHỈ xử lý bài '{title or problem_code}' (mã {problem_code}); bỏ qua mọi bài khác có trên cùng trang.",
    ]
    if summary.strip():
        lines.append("Tóm tắt để nhận diện: " + summary.strip())
    if extra.strip():
        lines.append("Yêu cầu bổ sung: " + extra.strip())
    return "\n".join(lines)
