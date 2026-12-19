"""Biên dịch và chạy chương trình (C++/Python) do AI sinh, dùng cho bước kiểm chứng.

Đây KHÔNG phải sandbox bảo mật cấp hệ điều hành: chỉ giới hạn thời gian, thư mục làm việc
tạm và biến môi trường. Xem README phần "An toàn".
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


class CompileError(RuntimeError):
    pass


@dataclass
class RunResult:
    status: str  # "ok" | "tle" | "re"
    stdout: str
    stderr: str
    seconds: float
    returncode: int | None = None


def safe_env() -> dict[str, str]:
    allowed = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
    return {key: os.environ[key] for key in allowed if key in os.environ}


def find_cpp_compiler() -> str | None:
    return os.environ.get("BNOJ_CXX") or shutil.which("g++") or shutil.which("clang++")


def compile_cpp(code: str, workdir: Path, name: str, timeout: int = 90) -> list[str]:
    """Biên dịch C++17, trả về lệnh để chạy. Ném CompileError kèm log nếu lỗi."""
    compiler = find_cpp_compiler()
    if not compiler:
        raise CompileError("Không tìm thấy trình biên dịch C++ (g++/clang++). Cài MinGW-w64 hoặc đặt BNOJ_CXX.")
    source = workdir / f"{name}.cpp"
    exe = workdir / (f"{name}.exe" if os.name == "nt" else name)
    source.write_text(code, encoding="utf-8")
    command = [compiler, "-std=c++17", "-O2", "-pipe", str(source), "-o", str(exe)]
    if os.name == "nt":
        command.insert(-2, "-Wl,--stack,268435456")  # stack 256 MB như đa số OJ
    try:
        done = subprocess.run(
            command, cwd=workdir, capture_output=True, text=True, timeout=timeout,
            env=safe_env(), check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CompileError(f"Biên dịch {name}.cpp quá {timeout} giây.") from exc
    if done.returncode != 0 or not exe.exists():
        raise CompileError(f"Lỗi biên dịch {name}.cpp:\n{(done.stderr or done.stdout)[-3000:]}")
    return [str(exe)]


def python_command(code: str, workdir: Path, name: str) -> list[str]:
    script = workdir / f"{name}.py"
    script.write_text(code, encoding="utf-8")
    return [sys.executable, "-I", str(script)]


def run_program(
    command: list[str], stdin: str, timeout: float, cwd: Path, args: list[str] | None = None
) -> RunResult:
    # stdin lấy từ file tạm, KHÔNG qua pipe: trên Windows, subprocess.run(input=...) ghi stdin trước khi
    # bắt đầu đếm timeout, nên chương trình không đọc hết input lớn sẽ làm treo vô hạn.
    handle, name = tempfile.mkstemp(prefix="stdin_", suffix=".txt", dir=cwd)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(stdin.encode("utf-8"))
        with open(name, "rb") as stdin_file:
            start = time.perf_counter()
            try:
                done = subprocess.run(
                    command + (args or []), stdin=stdin_file, capture_output=True,
                    timeout=timeout, cwd=cwd, env=safe_env(), check=False,
                )
            except subprocess.TimeoutExpired as exc:
                out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else ""
                return RunResult("tle", out, "", time.perf_counter() - start)
            seconds = time.perf_counter() - start
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass
    status = "ok" if done.returncode == 0 else "re"
    stdout = done.stdout.decode("utf-8", errors="replace")
    stderr = done.stderr.decode("utf-8", errors="replace")
    return RunResult(status, stdout, stderr[-2000:], seconds, done.returncode)


_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")


def outputs_match(expected: str, actual: str, eps: float = 1e-6) -> bool:
    """So sánh theo token, bỏ qua khoảng trắng; số thực có '.' được so với sai số eps."""
    a, b = expected.split(), actual.split()
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        if ("." in x or "." in y) and _FLOAT_RE.match(x) and _FLOAT_RE.match(y):
            fx, fy = float(x), float(y)
            if abs(fx - fy) <= eps * max(1.0, abs(fx)):
                continue
        return False
    return True


def normalize_input(text: str) -> str:
    """Chuẩn hóa để khử trùng: bỏ khoảng trắng cuối dòng và dòng trống ở cuối."""
    return "\n".join(line.rstrip() for line in text.strip().splitlines()) + "\n"


_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def extract_samples(statement: str) -> list[tuple[str, str]]:
    """Lấy các cặp (input, output) từ mục Example theo format BNOJ:
    #### **Input** + code fence, rồi #### **Output** + code fence."""
    samples: list[tuple[str, str]] = []
    pattern = re.compile(
        r"#+\s*\*\*Input\*\*\s*\n\s*```[^\n]*\n(.*?)```\s*#+\s*\*\*Output\*\*\s*\n\s*```[^\n]*\n(.*?)```",
        re.S | re.I,
    )
    example_start = statement.find("## **Example**")
    body = statement[example_start:] if example_start >= 0 else statement
    for match in pattern.finditer(body):
        samples.append((normalize_input(match.group(1)), match.group(2).strip() + "\n"))
    return samples
