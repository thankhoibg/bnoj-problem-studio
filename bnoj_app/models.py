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


class ProblemPackage(BaseModel):
    title: str = Field(min_length=3, max_length=150)
    statement_markdown: str = Field(min_length=100)
    solution_explanation: str = Field(min_length=30)
    solution_code: str = Field(min_length=30)
    generator_code: str = Field(min_length=50)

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

