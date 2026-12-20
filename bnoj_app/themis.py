"""Xuất các bài đã sinh test thành một folder contest Themis.

Cấu trúc (theo contest Themis thật):

    <Contest>/
      Problem/<MÃ>/Settings.cfg          XML <ExamInformation> nén zlib
      Problem/<MÃ>/001/<MÃ>.inp, <MÃ>.out
      Problem/<MÃ>/002/...
      Participant/Unverified-Jury/<MÃ>.cpp
      Problem/<MÃ>/Check<MÃ>.exe         chỉ với bài cần checker riêng (trình chấm C7External)
      Checkers/                          mã nguồn checker + header để biên dịch lại
"""
from __future__ import annotations

import io
import re
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from xml.sax.saxutils import quoteattr

from .models import validate_problem_code
from .themis_checker import THEMIS_EVALUATOR, ThemisChecker, vendor_files

PROBLEM_DIR = "Problem"
PARTICIPANT_DIR = "Participant"
JURY_DIR = "Unverified-Jury"
DEFAULT_EVALUATOR = "C1LinesWordsIgnoreCase.dll"
DEFAULT_POINTS = 4.0
CHECKER_DIR = "Checkers"
CHECKER_README = (
    "Checker rieng cho cac bai co nhieu dap an dung / output so thuc (trinh cham C7External cua Themis).\r\n"
    "File Check<MA>.exe da duoc dat san trong Problem/<MA>/. Bien dich lai neu sua ma nguon:\r\n"
    "  g++ -std=c++17 -O2 -DTHEMIS -static -I. Check<MA>.cpp -o Check<MA>.exe\r\n"
    "Bien dich khong co -DTHEMIS se duoc checker testlib thuong (argv: input output answer).\r\n"
)
_CONTEST_NAME_RE = re.compile(r'^[^<>:"/\\|?*\x00-\x1f]{1,80}$')


@dataclass
class ThemisProblem:
    code: str
    solution_code: str
    tests: list[tuple[bytes, bytes]] = field(default_factory=list)
    time_limit_ms: int = 1000
    memory_limit_mb: int = 256
    points: float = DEFAULT_POINTS
    checker: ThemisChecker | None = None


def validate_contest_name(name: str) -> str:
    name = name.strip().rstrip(".")
    if not _CONTEST_NAME_RE.fullmatch(name):
        raise ValueError("Tên contest không hợp lệ (không chứa < > : \" / \\ | ? * và tối đa 80 ký tự).")
    return name


def tests_from_zip(tests_zip: bytes) -> list[tuple[bytes, bytes]]:
    """Đọc ZIP test của app (<MÃ>/testNN/<MÃ>.inp|.out) thành danh sách (input, output) theo thứ tự."""
    folders: dict[str, dict[str, bytes]] = {}
    with zipfile.ZipFile(io.BytesIO(tests_zip)) as archive:
        for name in archive.namelist():
            path = PurePosixPath(name)
            if len(path.parts) != 3 or path.suffix.lower() not in {".inp", ".out"}:
                continue
            folders.setdefault(path.parts[1], {})[path.suffix.lower()] = archive.read(name)

    def order(folder: str):
        digits = re.findall(r"\d+", folder)
        return (int(digits[-1]) if digits else 0, folder)

    tests = []
    for folder in sorted(folders, key=order):
        files = folders[folder]
        if ".inp" not in files or ".out" not in files:
            raise ValueError(f"Test {folder} thiếu file .inp hoặc .out.")
        tests.append((files[".inp"], files[".out"]))
    if not tests:
        raise ValueError("Bộ test rỗng.")
    return tests


def _number(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def settings_xml(problem: ThemisProblem, file_io: bool = True, evaluator: str = DEFAULT_EVALUATOR) -> str:
    code = problem.code
    count = len(problem.tests)
    mark = problem.points / count if count else 0.0
    head = (
        f"<ExamInformation Name={quoteattr(code)} InputFile={quoteattr(code + '.INP')} "
        f'UseStdIn="{str(not file_io).lower()}" OutputFile={quoteattr(code + ".OUT")} '
        f'UseStdOut="{str(not file_io).lower()}" EvaluatorName={quoteattr(evaluator)} '
        f'Mark="{_number(mark)}" TimeLimit="{_number(problem.time_limit_ms / 1000)}" '
        f'MemoryLimit="{int(problem.memory_limit_mb)}">'
    )
    cases = "".join(
        f'<TestCase Name="{index:03d}" Mark="-1" TimeLimit="-1" MemoryLimit="-1"/>'
        for index in range(1, count + 1)
    )
    return head + cases + "</ExamInformation>\r\n"


def encode_settings(xml: str) -> bytes:
    """Settings.cfg của Themis là XML nén zlib."""
    return zlib.compress(xml.encode("utf-8"))


def decode_settings(data: bytes) -> str:
    return zlib.decompress(data).decode("utf-8")


def add_file_io(source: str, code: str) -> str:
    """Thêm đọc/ghi <MÃ>.INP/<MÃ>.OUT (chỉ khi file tồn tại) cho lời giải đọc stdin.

    Đoạn mã được nối vào cuối file và chạy trước main() nhờ khởi tạo biến tĩnh, nên không phải sửa main;
    tên biến lạ để không đụng macro/biến của lời giải.
    """
    if "freopen" in source:
        return source
    inp, out = f"{code}.INP", f"{code}.OUT"
    return source.rstrip() + f"""

// Themis: đọc/ghi file {inp}/{out} nếu có (BNOJ Problem Studio tự thêm).
#include <cstdio>
static const bool bnoj_themis_file_io_ = [] {{
    if (std::FILE* bnoj_fp_ = std::fopen("{inp}", "r")) {{
        std::fclose(bnoj_fp_);
        std::freopen("{inp}", "r", stdin);
        std::freopen("{out}", "w", stdout);
    }}
    return true;
}}();
"""


def build_contest(
    problems: list[ThemisProblem],
    file_io: bool = True,
    evaluator: str = DEFAULT_EVALUATOR,
) -> dict[str, bytes]:
    """Trả về {đường dẫn tương đối trong contest: nội dung}."""
    if not problems:
        raise ValueError("Chưa chọn bài nào.")
    files: dict[str, bytes] = {}
    seen: set[str] = set()
    for problem in problems:
        code = validate_problem_code(problem.code)
        if code.upper() in seen:  # Windows không phân biệt hoa/thường
            raise ValueError(f"Mã bài {code} bị trùng.")
        seen.add(code.upper())
        if not problem.tests:
            raise ValueError(f"Bài {code} chưa có test.")
        if problem.points <= 0:
            raise ValueError(f"Điểm của bài {code} phải lớn hơn 0.")
        base = f"{PROBLEM_DIR}/{code}"
        problem_evaluator = THEMIS_EVALUATOR if problem.checker else evaluator
        files[f"{base}/Settings.cfg"] = encode_settings(settings_xml(problem, file_io, problem_evaluator))
        if problem.checker:
            files[f"{base}/Check{code}.exe"] = problem.checker.exe
            files[f"{CHECKER_DIR}/Check{code}.cpp"] = problem.checker.source.encode("utf-8")
            for name, data in vendor_files().items():
                files[f"{CHECKER_DIR}/{name}"] = data
            files[f"{CHECKER_DIR}/README.txt"] = CHECKER_README.encode("utf-8")
        for index, (inp, out) in enumerate(problem.tests, start=1):
            files[f"{base}/{index:03d}/{code}.inp"] = inp
            files[f"{base}/{index:03d}/{code}.out"] = out
        solution = add_file_io(problem.solution_code, code) if file_io else problem.solution_code
        files[f"{PARTICIPANT_DIR}/{JURY_DIR}/{code}.cpp"] = solution.encode("utf-8")
    return files


def write_contest(files: dict[str, bytes], parent_dir: str | Path, contest_name: str) -> Path:
    """Ghi contest ra <parent_dir>/<contest_name>; từ chối ghi đè folder đã có nội dung."""
    target = Path(parent_dir).expanduser().resolve() / validate_contest_name(contest_name)
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Folder {target} đã tồn tại và không rỗng; hãy đổi tên contest.")
    for relative, data in files.items():
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return target


def zip_contest(files: dict[str, bytes], contest_name: str) -> bytes:
    top = validate_contest_name(contest_name)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for relative, data in sorted(files.items()):
            archive.writestr(f"{top}/{relative}", data)
    return buffer.getvalue()
