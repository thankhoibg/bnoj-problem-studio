from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from .models import ProblemPackage, validate_problem_code


class GeneratorError(RuntimeError):
    pass


def _safe_env() -> dict[str, str]:
    allowed = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
    return {key: os.environ[key] for key in allowed if key in os.environ}


def run_generator(code: str, problem_code: str, test_count: int, seed: int, timeout: int = 45) -> bytes:
    problem_code = validate_problem_code(problem_code)
    with tempfile.TemporaryDirectory(prefix="bnoj_gen_") as temp_name:
        root = Path(temp_name).resolve()
        script = root / "generator.py"
        output = root / problem_code
        script.write_text(code, encoding="utf-8")
        output.mkdir()
        command = [
            sys.executable, "-I", str(script), "--output-dir", str(output),
            "--problem-code", problem_code, "--test-count", str(test_count), "--seed", str(seed),
        ]
        try:
            completed = subprocess.run(
                command, cwd=root, env=_safe_env(), capture_output=True, text=True,
                timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GeneratorError(f"Generator vượt quá thời gian {timeout} giây.") from exc
        if completed.returncode != 0:
            message = (completed.stderr or completed.stdout or "Không có log")[-4000:]
            raise GeneratorError(f"Generator kết thúc với mã {completed.returncode}:\n{message}")
        _validate_tests(output, problem_code, test_count)
        return _zip_directory(output, problem_code)


def _validate_tests(output: Path, code: str, count: int) -> None:
    expected: set[Path] = set()
    for index in range(1, count + 1):
        folder = output / f"test{index:02d}"
        expected.update({folder / f"{code}.inp", folder / f"{code}.out"})
    actual = {path for path in output.rglob("*") if path.is_file()}
    missing = expected - actual
    extras = actual - expected
    if missing:
        sample = ", ".join(str(path.relative_to(output)) for path in sorted(missing)[:5])
        raise GeneratorError(f"Thiếu file test: {sample}")
    if extras:
        sample = ", ".join(str(path.relative_to(output)) for path in sorted(extras)[:5])
        raise GeneratorError(f"Generator tạo file ngoài cấu trúc cho phép: {sample}")
    for path in actual:
        if path.stat().st_size > 100 * 1024 * 1024:
            raise GeneratorError(f"File quá lớn (>100 MB): {path.name}")


def _zip_directory(root: Path, top_name: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, Path(top_name) / path.relative_to(root))
    return buffer.getvalue()


def build_source_zip(package: ProblemPackage, problem_code: str, tests_zip: bytes | None = None) -> bytes:
    problem_code = validate_problem_code(problem_code)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{problem_code}/statement.md", package.statement_markdown)
        archive.writestr(f"{problem_code}/solution.cpp", package.solution_code)
        archive.writestr(f"{problem_code}/solution.md", package.solution_explanation)
        archive.writestr(f"{problem_code}/generator.py", package.generator_code)
        for name, code in (
            ("brute.py", package.brute_code),
            ("validator.py", package.validator_code),
            ("gen_tests.py", package.test_generator_code),
            ("checker.py", package.checker_code),
        ):
            if code.strip():
                archive.writestr(f"{problem_code}/verify/{name}", code)
        if tests_zip:
            with zipfile.ZipFile(io.BytesIO(tests_zip)) as tests:
                for name in tests.namelist():
                    archive.writestr(name, tests.read(name))
    return buffer.getvalue()


def retarget_tests_zip(tests_zip: bytes, problem_code: str) -> bytes:
    """Đổi tên thư mục/file trong zip test theo mã bài hiện tại (khi mã bài bị đổi sau kiểm chứng)."""
    problem_code = validate_problem_code(problem_code)
    source = zipfile.ZipFile(io.BytesIO(tests_zip))
    buffer = io.BytesIO()
    with source, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in source.namelist():
            parts = name.split("/")
            if len(parts) != 3:
                continue
            extension = Path(parts[2]).suffix
            archive.writestr(f"{problem_code}/{parts[1]}/{problem_code}{extension}", source.read(name))
    return buffer.getvalue()
