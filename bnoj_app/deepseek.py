from __future__ import annotations

import json
import os
from typing import Any

from openai import BadRequestError, OpenAI
from pydantic import ValidationError

from .images import ProblemImage, image_parts
from .models import DetectedProblem, GenerationOptions, ProblemPackage, suggest_problem_code
from .prompts import SPLIT_SYSTEM_PROMPT, SYSTEM_PROMPT, build_split_content, build_user_content


# deepseek-flash (DeepSeek-V4.1-Flash) là model duy nhất của DeepSeek nhận ảnh và cũng rẻ nhất.
DEFAULT_MODEL = "deepseek-flash"
# Các model đã biết là KHÔNG nhận ảnh; báo lỗi sớm thay vì đợi API trả 400.
NON_VISION_MODELS = {"deepseek-v4-pro", "deepseek-chat", "deepseek-reasoner"}
# Giới hạn output (gồm cả token suy luận) cho các lời gọi có trần.
REFINE_MAX_TOKENS = 48_000
SPLIT_MAX_TOKENS = 16_000


class GenerationError(RuntimeError):
    pass


def ensure_vision_model(model: str, images: list[ProblemImage] | None) -> None:
    if images and model.strip() in NON_VISION_MODELS:
        raise GenerationError(
            f"Model {model} không đọc được ảnh. Hãy dùng {DEFAULT_MODEL} cho truy vấn có ảnh."
        )


def _complete_json(client: OpenAI, has_images: bool, **kwargs: Any) -> Any:
    """Gọi API ở chế độ JSON. Đã kiểm thử 12/2026: deepseek-flash nhận JSON mode cùng ảnh.
    Tài liệu chưa cam kết điều này, nên nếu API từ chối thì thử lại một lần không có
    response_format (prompt vẫn yêu cầu JSON)."""
    try:
        return client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except BadRequestError:
        if not has_images:
            raise
        return client.chat.completions.create(**kwargs)


def call_json(
    system: str,
    user_content: str | list[dict],
    api_key: str,
    base_url: str,
    model: str,
    *,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    timeout: float = 300.0,
) -> tuple[dict[str, Any], dict[str, int | None]]:
    """Một lần gọi API trả JSON object, dùng chung cho các bước kiểm chứng."""
    if not api_key:
        raise GenerationError("Chưa cấu hình DEEPSEEK_API_KEY.")
    has_images = isinstance(user_content, list) and any(
        part.get("type") == "image_url" for part in user_content
    )
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=2)
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    try:
        response = _complete_json(client, has_images, **kwargs)
        data = _extract_json(_content_of(response))
    except GenerationError:
        raise
    except Exception as exc:
        raise GenerationError(f"Lỗi khi gọi DeepSeek: {exc}") from exc
    usage = getattr(response, "usage", None)
    return data, {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }


def _content_of(response: Any) -> str:
    choice = response.choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        raise GenerationError("Phản hồi bị cắt do chạm giới hạn token output. Hãy thử lại hoặc chọn ít phần hơn.")
    content = (choice.message.content or "").strip()
    if not content:
        raise GenerationError("API trả về nội dung rỗng. Hãy thử lại.")
    return content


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
    images: list[ProblemImage] | None = None,
) -> ProblemPackage:
    package, _ = generate_package_with_usage(
        idea, problem_code, options, api_key, base_url, model, images
    )
    return package


def generate_package_with_usage(
    idea: str,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
    images: list[ProblemImage] | None = None,
) -> tuple[ProblemPackage, dict[str, int | None]]:
    if not api_key:
        raise GenerationError("Chưa cấu hình DEEPSEEK_API_KEY.")
    ensure_vision_model(model, images)
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=2)
    try:
        response = _complete_json(
            client, bool(images),
            model=model,
            temperature=0.25,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_content(idea, problem_code, options, images)},
            ],
        )
        package = ProblemPackage.model_validate(_extract_json(_content_of(response)))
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
    images: list[ProblemImage] | None = None,
) -> tuple[ProblemPackage, dict[str, int | None]]:
    allowed = [field for field in fields if field in FIELD_LABELS]
    if not allowed:
        raise GenerationError("Hãy chọn ít nhất một phần cần sửa.")
    if not api_key:
        raise GenerationError("Chưa cấu hình DEEPSEEK_API_KEY.")
    ensure_vision_model(model, images)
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
    user_text = json.dumps(user_payload, ensure_ascii=False)
    user_content: str | list[dict] = user_text
    if images:
        user_payload["original_problem_images"] = len(images)
        user_text = "Ảnh đính kèm là đề gốc để đối chiếu. JSON:\n" + json.dumps(
            user_payload, ensure_ascii=False
        )
        user_content = [{"type": "text", "text": user_text}, *image_parts(images)]
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=2)
    try:
        response = _complete_json(
            client, bool(images),
            model=model,
            temperature=0.15,
            # deepseek-flash tính cả token suy luận vào output (sinh bài thường 30-50k token), nên giới hạn
            # thấp làm JSON bị cắt giữa chừng. Chi phí vẫn thấp vì chỉ gửi/nhận các trường được chọn.
            max_tokens=REFINE_MAX_TOKENS,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
        )
        patch = _extract_json(_content_of(response))
        patch = _select_fields(patch, allowed)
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


def _select_fields(patch: dict[str, Any], allowed: list[str]) -> dict[str, str]:
    """Chỉ lấy đúng các trường được phép sửa. Model đôi khi bọc kết quả trong một object
    (ví dụ {"current_values": {...}}) hoặc trả thêm khóa thừa: bóc lớp bọc, bỏ khóa thừa.
    Trường không được chọn không bao giờ được ghi đè."""
    if not set(allowed) <= set(patch):
        for value in patch.values():
            if isinstance(value, dict) and set(allowed) <= set(value):
                patch = value
                break
    missing = [field for field in allowed if not isinstance(patch.get(field), str)]
    if missing:
        raise GenerationError(f"API không trả đủ phần cần sửa: {', '.join(missing)}. Hãy thử lại.")
    return {field: patch[field] for field in allowed}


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
        get("DEEPSEEK_MODEL", DEFAULT_MODEL),
    )


def split_problem_set(
    pages: list[ProblemImage],
    api_key: str,
    base_url: str,
    model: str,
    hint: str = "",
) -> tuple[list[DetectedProblem], dict[str, int | None]]:
    """Gửi toàn bộ trang một lần, nhận về danh sách bài (mã, tên, trang). Không sinh lời giải."""
    if not pages:
        raise GenerationError("Chưa có trang nào để phân tích.")
    if not api_key:
        raise GenerationError("Chưa cấu hình DEEPSEEK_API_KEY.")
    ensure_vision_model(model, pages)
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=180.0, max_retries=2)
    try:
        response = _complete_json(
            client, True,
            model=model,
            temperature=0.0,
            max_tokens=SPLIT_MAX_TOKENS,
            messages=[
                {"role": "system", "content": SPLIT_SYSTEM_PROMPT},
                {"role": "user", "content": build_split_content(pages, hint)},
            ],
        )
        raw = _extract_json(_content_of(response)).get("problems")
        if not isinstance(raw, list) or not raw:
            raise GenerationError("Không tìm thấy bài nào trong tài liệu.")
        problems = [DetectedProblem.model_validate(item) for item in raw if isinstance(item, dict)]
    except GenerationError:
        raise
    except ValidationError as exc:
        details = "; ".join(str(item["msg"]) for item in exc.errors())
        raise GenerationError(f"Kết quả tách đề chưa hợp lệ: {details}") from exc
    except Exception as exc:
        raise GenerationError(f"Lỗi khi gọi DeepSeek để tách đề: {exc}") from exc

    used: set[str] = set()
    for index, problem in enumerate(problems, start=1):
        problem.pages = [p for p in problem.pages if p <= len(pages)] or list(range(1, len(pages) + 1))
        code = suggest_problem_code(problem.problem_code, f"BAI{index}")
        if code != problem.problem_code.strip():
            problem.code_from_document = False
        base, suffix = code, 2
        while code.upper() in used:  # tránh trùng mã trong cùng bộ đề
            code, suffix = f"{base[:37]}_{suffix}", suffix + 1
        used.add(code.upper())
        problem.problem_code = code
    usage = getattr(response, "usage", None)
    return problems, {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }


def _stem_code(name: str, fallback: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    return suggest_problem_code(stem.upper(), fallback)


def split_files(
    groups: list[tuple[str, list[ProblemImage]]],
    api_key: str,
    base_url: str,
    model: str,
    hint: str = "",
    max_workers: int = 4,
) -> tuple[list[DetectedProblem], list[ProblemImage], dict[str, int | None], list[str]]:
    """Mỗi file là một đề riêng (có thể chứa 1 hoặc nhiều bài): phân tích song song từng file.

    Trả về (các bài với số trang đánh theo danh sách trang gộp, danh sách trang gộp, usage, cảnh báo).
    File nào phân tích lỗi thì coi cả file là một bài, mã lấy theo tên file.
    """
    from concurrent.futures import ThreadPoolExecutor

    if not groups:
        raise GenerationError("Chưa có file nào để phân tích.")
    if not api_key:
        raise GenerationError("Chưa cấu hình DEEPSEEK_API_KEY.")
    for _, pages in groups:
        ensure_vision_model(model, pages)

    def analyze(group: tuple[str, list[ProblemImage]]):
        try:
            return split_problem_set(group[1], api_key, base_url, model, hint), None
        except GenerationError as exc:
            return None, str(exc)

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(groups)))) as pool:
        results = list(pool.map(analyze, groups))

    all_pages: list[ProblemImage] = []
    problems: list[DetectedProblem] = []
    warnings: list[str] = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    for file_index, ((name, pages), (result, error)) in enumerate(zip(groups, results), start=1):
        offset = len(all_pages)
        all_pages.extend(pages)
        file_code = _stem_code(name, f"BAI{file_index}")
        if result is None:
            warnings.append(f"{name}: không phân tích được ({error}); coi cả file là một bài.")
            found = [DetectedProblem(problem_code=file_code, pages=list(range(1, len(pages) + 1)))]
        else:
            found, usage = result
            for key in usage_total:
                usage_total[key] += usage.get(key) or 0
        for local_index, problem in enumerate(found, start=1):
            if not problem.code_from_document:  # mã do AI đặt: ưu tiên tên file
                problem.problem_code = file_code if len(found) == 1 else f"{file_code[:36]}_{local_index}"
            problem.pages = [offset + p for p in problem.pages]
            problem.source = name
            problems.append(problem)

    used: set[str] = set()
    for problem in problems:  # mã có thể trùng giữa các file
        code, base, suffix = problem.problem_code, problem.problem_code, 2
        while code.upper() in used:
            code, suffix = f"{base[:37]}_{suffix}", suffix + 1
        used.add(code.upper())
        problem.problem_code = code
    return problems, all_pages, usage_total, warnings
