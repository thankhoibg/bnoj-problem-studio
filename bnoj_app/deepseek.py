from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI
from pydantic import ValidationError

from .models import GenerationOptions, ProblemPackage
from .prompts import SYSTEM_PROMPT, build_user_prompt


class GenerationError(RuntimeError):
    pass


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1]).strip()
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise GenerationError("API không trả về JSON hợp lệ.") from exc
        try:
            result = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as inner:
            raise GenerationError("Không thể phân tích JSON từ phản hồi API.") from inner
    if not isinstance(result, dict):
        raise GenerationError("Phản hồi phải là một JSON object.")
    return result


def generate_package(
    idea: str,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
) -> ProblemPackage:
    package, _ = generate_package_with_usage(
        idea, problem_code, options, api_key, base_url, model
    )
    return package


def generate_package_with_usage(
    idea: str,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
) -> tuple[ProblemPackage, dict[str, int | None]]:
    if not api_key:
        raise GenerationError("Chưa cấu hình DEEPSEEK_API_KEY.")
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=2)
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.25,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(idea, problem_code, options)},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or ""
        package = ProblemPackage.model_validate(_extract_json(content))
        usage = getattr(response, "usage", None)
        return package, {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }
    except ValidationError as exc:
        details = "; ".join(str(item["msg"]) for item in exc.errors())
        raise GenerationError(f"Nội dung API chưa đạt schema: {details}") from exc
    except GenerationError:
        raise
    except Exception as exc:
        raise GenerationError(f"Lỗi khi gọi DeepSeek: {exc}") from exc


FIELD_LABELS = {
    "title": "tiêu đề",
    "statement_markdown": "đề bài Markdown",
    "solution_explanation": "giải thích lời giải",
    "solution_code": "code lời giải C++17",
    "generator_code": "generator Python",
}


def refine_package(
    package: ProblemPackage,
    fields: list[str],
    instruction: str,
    problem_code: str,
    api_key: str,
    base_url: str,
    model: str,
) -> tuple[ProblemPackage, dict[str, int | None]]:
    allowed = [field for field in fields if field in FIELD_LABELS]
    if not allowed:
        raise GenerationError("Hãy chọn ít nhất một phần cần sửa.")
    if not api_key:
        raise GenerationError("Chưa cấu hình DEEPSEEK_API_KEY.")
    current = package.model_dump(include=set(allowed))
    system = (
        "Bạn sửa có mục tiêu một gói bài BNOJ. Chỉ trả JSON object chứa đúng các khóa được yêu cầu; "
        "không markdown fence, không lặp lại trường khác. Giữ nguyên mọi chi tiết không được yêu cầu. "
        "Đề phải giữ heading ## **Input**, ## **Output**, ## **Example**; code phải hoàn chỉnh."
    )
    user_payload = {
        "problem_code": problem_code,
        "fields_to_change": allowed,
        "instruction": instruction.strip(),
        "current_values": current,
    }
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=2)
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.15,
            max_tokens=min(12000, sum({
                "title": 120,
                "statement_markdown": 3000,
                "solution_explanation": 1800,
                "solution_code": 4000,
                "generator_code": 6000,
            }[field] for field in allowed)),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
        )
        patch = _extract_json(response.choices[0].message.content or "")
        unexpected = set(patch) - set(allowed)
        missing = set(allowed) - set(patch)
        if unexpected or missing:
            raise GenerationError("API trả về sai phạm vi trường cần sửa.")
        merged = package.model_copy(update=patch)
        merged = ProblemPackage.model_validate(merged.model_dump())
        usage = getattr(response, "usage", None)
        return merged, {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }
    except GenerationError:
        raise
    except ValidationError as exc:
        details = "; ".join(str(item["msg"]) for item in exc.errors())
        raise GenerationError(f"Nội dung chỉnh sửa chưa hợp lệ: {details}") from exc
    except Exception as exc:
        raise GenerationError(f"Lỗi khi gọi DeepSeek để chỉnh sửa: {exc}") from exc


def load_api_config(secrets: Any | None = None) -> tuple[str, str, str]:
    def get(name: str, default: str = "") -> str:
        if secrets is not None:
            try:
                value = secrets.get(name)
                if value:
                    return str(value)
            except Exception:
                pass
        return os.getenv(name, default)

    return (
        get("DEEPSEEK_API_KEY"),
        get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
    )
