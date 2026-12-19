from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .deepseek import generate_package_with_usage
from .images import ProblemImage
from .models import GenerationOptions, ProblemPackage
from .storage import (
    add_revision, create_job, create_verification, set_job_status, update_verification,
)


_EXECUTOR = ThreadPoolExecutor(max_workers=3, thread_name_prefix="bnoj-api")


def submit_generation(
    idea: str,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
    images: list[ProblemImage] | None = None,
) -> str:
    images = list(images or [])
    job_id = create_job(problem_code, idea, options, model, images)
    _EXECUTOR.submit(
        _run_generation, job_id, idea, problem_code, options, api_key, base_url, model, images
    )
    return job_id


def _run_generation(
    job_id: str,
    idea: str,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
    images: list[ProblemImage],
) -> None:
    set_job_status(job_id, "running")
    try:
        package, usage = generate_package_with_usage(
            idea, problem_code, options, api_key, base_url, model, images
        )
        revision_id = add_revision(
            job_id, package, "Khởi tạo",
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
        )
        set_job_status(job_id, "completed")
    except Exception as exc:
        set_job_status(job_id, "failed", str(exc)[:4000])
        return
    if options.auto_verify:
        submit_verification(
            job_id, revision_id, package, problem_code, options, api_key, base_url, model,
        )



def submit_verification(
    job_id: str,
    source_revision_id: int,
    package: ProblemPackage,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
) -> int:
    """Đưa pipeline kiểm chứng kiểu AutoCode vào hàng đợi nền."""
    verification_id = create_verification(job_id, source_revision_id)
    _EXECUTOR.submit(
        _run_verification, verification_id, job_id, package, problem_code, options,
        api_key, base_url, model,
    )
    return verification_id


def _run_verification(
    verification_id: int,
    job_id: str,
    package: ProblemPackage,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
) -> None:
    from .autocode import run_autocode  # import muộn: module nặng, chỉ cần khi kiểm chứng

    from .runner import find_cpp_compiler
    from .storage import get_job_images

    if not find_cpp_compiler():
        update_verification(verification_id, status="failed",
                            error="Không tìm thấy g++/clang++ để biên dịch lời giải. Cài MinGW-w64 hoặc đặt BNOJ_CXX.")
        return
    update_verification(verification_id, status="running", progress="Bắt đầu...")
    try:
        updated, report, tests_zip = run_autocode(
            package, problem_code, options, api_key, base_url, model,
            progress=lambda message: update_verification(verification_id, progress=message),
            images=get_job_images(job_id),
        )
        revision_id = None
        if report.verdict != "failed" or updated != package:
            revision_id = add_revision(
                job_id, updated, f"Kiểm chứng AutoCode: {report.verdict}",
                report.prompt_tokens, report.completion_tokens,
            )
        update_verification(
            verification_id, status="completed", progress="Hoàn tất", verdict=report.verdict,
            report_json=report.model_dump_json(), tests_zip=tests_zip, result_revision_id=revision_id,
        )
    except Exception as exc:
        update_verification(verification_id, status="failed", error=str(exc)[:4000])
