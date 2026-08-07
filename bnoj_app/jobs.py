from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .deepseek import generate_package_with_usage
from .models import GenerationOptions
from .storage import add_revision, create_job, set_job_status


_EXECUTOR = ThreadPoolExecutor(max_workers=3, thread_name_prefix="bnoj-api")


def submit_generation(
    idea: str,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
) -> str:
    job_id = create_job(problem_code, idea, options, model)
    _EXECUTOR.submit(
        _run_generation, job_id, idea, problem_code, options, api_key, base_url, model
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
) -> None:
    set_job_status(job_id, "running")
    try:
        package, usage = generate_package_with_usage(
            idea, problem_code, options, api_key, base_url, model
        )
        add_revision(
            job_id, package, "Khởi tạo",
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
        )
        set_job_status(job_id, "completed")
    except Exception as exc:
        set_job_status(job_id, "failed", str(exc)[:4000])

