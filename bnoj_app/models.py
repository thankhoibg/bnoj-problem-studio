from __future__ import annotations

import re
from pydantic import BaseModel, Field, field_validator


class GenerationOptions(BaseModel):
    language: str = "C++17"
    difficulty: str = "Trung bình"
    test_count: int = Field(default=20, ge=1, le=100)
    time_limit_ms: int = Field(default=1000, ge=100, le=10000)
    memory_limit_mb: int = Field(default=256, ge=16, le=1024)
    seed: int = 2026
    extra_requirements: str = ""
    # Không gửi lên API: chỉ điều khiển việc tự chạy kiểm chứng sau khi sinh.
    auto_verify: bool = False


class ProblemPackage(BaseModel):
    title: str = Field(min_length=3, max_length=150)
    statement_markdown: str = Field(min_length=100)
    solution_explanation: str = Field(min_length=30)
    solution_code: str = Field(min_length=30)
    generator_code: str = Field(min_length=50)
    # Sinh bởi pipeline kiểm chứng kiểu AutoCode; rỗng với revision cũ/chưa kiểm chứng.
    brute_code: str = ""
    validator_code: str = ""
    test_generator_code: str = ""
    checker_code: str = ""

    @field_validator("statement_markdown")
    @classmethod
    def validate_statement(cls, value: str) -> str:
        required = ("## **Input**", "## **Output**", "## **Example**")
        missing = [heading for heading in required if heading not in value]
        if missing:
            raise ValueError(f"Thiếu mục BNOJ: {', '.join(missing)}")
        return value.strip()

    @field_validator("solution_code")
    @classmethod
    def validate_cpp(cls, value: str) -> str:
        if "main" not in value or "#include" not in value:
            raise ValueError("Code lời giải phải là chương trình C++ hoàn chỉnh")
        return value.strip()

    @field_validator("generator_code")
    @classmethod
    def validate_generator(cls, value: str) -> str:
        required = ("argparse", "--output-dir", "--problem-code", "--test-count", "--seed")
        missing = [token for token in required if token not in value]
        if missing:
            raise ValueError(f"Generator thiếu giao diện bắt buộc: {', '.join(missing)}")
        return value.strip()


PROBLEM_CODE_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def validate_problem_code(code: str) -> str:
    code = code.strip()
    if not PROBLEM_CODE_RE.fullmatch(code):
        raise ValueError("Mã bài chỉ gồm chữ, số, dấu gạch ngang/gạch dưới (tối đa 40 ký tự).")
    return code



class DetectedProblem(BaseModel):
    """Một bài tìm thấy khi tách đề nhiều bài."""

    problem_code: str = ""
    code_from_document: bool = False
    title: str = ""
    pages: list[int] = Field(default_factory=list)
    summary: str = ""
    time_limit_ms: int | None = None
    memory_limit_mb: int | None = None
    source: str = ""  # tên file chứa bài (khi tải nhiều file)

    @field_validator("pages")
    @classmethod
    def unique_pages(cls, value: list[int]) -> list[int]:
        return sorted({page for page in value if page >= 1})


def suggest_problem_code(raw: str, fallback: str) -> str:
    """Chuẩn hóa mã bài do model đọc được về dạng hợp lệ; dùng fallback nếu không còn gì."""
    code = re.sub(r"[^A-Za-z0-9_-]", "", raw.strip().replace(" ", "_"))[:40]
    return code if PROBLEM_CODE_RE.fullmatch(code) else fallback


def parse_pages(text: str, page_count: int) -> list[int]:
    """'1,2, 4-6' -> [1, 2, 4, 5, 6]; báo lỗi nếu trang ngoài phạm vi."""
    pages: set[int] = set()
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                start, end = (int(x) for x in part.split("-", 1))
                pages.update(range(start, end + 1))
            else:
                pages.add(int(part))
        except ValueError as exc:
            raise ValueError(f"Danh sách trang không hợp lệ: '{text}'") from exc
    bad = [p for p in pages if not 1 <= p <= page_count]
    if bad:
        raise ValueError(f"Trang {bad[0]} nằm ngoài phạm vi 1..{page_count}.")
    if not pages:
        raise ValueError("Mỗi bài cần ít nhất một trang.")
    return sorted(pages)
