"""Checker riêng cho Themis (trình chấm C7External).

Themis không chạy được checker Python của pipeline kiểm chứng, nên mỗi bài cần checker riêng được chuyển
thành chương trình C++ `Check<MÃ>.exe` theo giao thức C7External (tài liệu Themis, mục "C7External"):
stdin gồm 2 dòng (thư mục dữ liệu test, thư mục hoạt động, đều có '\\' cuối), stdout là nhận xét và dòng
cuối là điểm 0..1. Mã nguồn dùng testlib bản hỗ trợ Themis (vendor/testlib_themis_cms.h, MIT) qua lớp
`vendor/bnoj_checker.h`, nên cùng một file .cpp vẫn là checker testlib bình thường khi biên dịch không có
-DTHEMIS.

Bản C++ không được tin ngay: nó phải cho cùng kết luận (chấp nhận/từ chối) với checker tham chiếu
(checker Python đã qua kiểm chứng, hoặc phép so số thực của app) trên mọi test, trên các output bị làm hỏng
có chủ đích và trên các output thay thế do LLM đề xuất. Lệch ở bất kỳ trường hợp nào thì gửi lại cho LLM sửa.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .runner import find_cpp_compiler, outputs_match, python_command, run_program, safe_env

VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
VENDOR_HEADERS = ("bnoj_checker.h", "testlib_themis_cms.h")
THEMIS_EVALUATOR = "C7External.dll"
MAX_ATTEMPTS = 3
MAX_PERTURBED = 160
MAX_EXAMPLES_FOR_LLM = 4
EXAMPLE_CHAR_LIMIT = 400

LLM = Callable[..., tuple[dict[str, Any], dict[str, int | None]]]


class CheckerBuildError(Exception):
    pass


@dataclass
class ThemisChecker:
    kind: str  # float | custom
    source: str  # Check<MÃ>.cpp (dùng bnoj_checker.h)
    exe: bytes  # Check<MÃ>.exe, biên dịch -DTHEMIS -static
    summary: str


def float_checker_source(code: str, epsilon: float) -> str:
    """Checker so số thực giống hệt phép so của app (runner.outputs_match)."""
    return f"""#include "bnoj_checker.h"

// So token; token có dấu '.' và đều là số thì so với sai số tương đối/tuyệt đối EPS.
static bool bnoj_is_number(const std::string& s, double& value) {{
    char* end = nullptr;
    value = std::strtod(s.c_str(), &end);
    return !s.empty() && end == s.c_str() + s.size();
}}

int main(int argc, char* argv[]) {{
    registerChecker(argc, argv, "{code}");
    const double EPS = {epsilon!r};
    int count = 0;
    while (!ans.seekEof()) {{
        std::string expected = ans.readToken();
        if (ouf.seekEof()) quitf(_wa, "output is missing token %d", count + 1);
        std::string got = ouf.readToken();
        ++count;
        if (expected == got) continue;
        double x, y;
        bool dotted = expected.find('.') != std::string::npos || got.find('.') != std::string::npos;
        if (dotted && bnoj_is_number(expected, x) && bnoj_is_number(got, y)
                && std::fabs(x - y) <= EPS * std::max(1.0, std::fabs(x))) continue;
        quitf(_wa, "token %d differs: expected %s, found %s", count,
              compress(expected).c_str(), compress(got).c_str());
    }}
    if (!ouf.seekEof()) quitf(_wa, "output has extra tokens");
    quitf(_ok, "%d tokens", count);
}}
"""


TRANSLATE_SYSTEM = """Bạn chuyển một checker Python của bài lập trình thi đấu sang checker C++17 dùng testlib.
Checker Python đã được kiểm chứng; bản C++ phải cho CÙNG kết luận (chấp nhận/từ chối) với mọi output,
kể cả output sai định dạng, thiếu/thừa token, số rất lớn hoặc âm.

Quy ước checker Python: argv[1] = input, argv[2] = output thí sinh, argv[3] = đáp án của lời giải chuẩn;
thoát mã 0 = chấp nhận, khác 0 = từ chối.

Yêu cầu bản C++:
- Dòng đầu tiên: #include "bnoj_checker.h" (đã include testlib). Không include testlib.h hay file khác của testlib.
- Lệnh đầu tiên trong main: registerChecker(argc, argv, "<MÃ BÀI>"); rồi dùng inf (input), ouf (output thí sinh),
  ans (đáp án) như testlib. Kết thúc bằng quitf(_ok, ...) khi chấp nhận, quitf(_wa, ...) khi từ chối.
  Dùng quitf(_fail, ...) chỉ khi input/đáp án hỏng (lỗi của ban tổ chức).
- Đọc output thí sinh an toàn: dùng ouf.readToken()/ouf.seekEof() và tự kiểm tra định dạng nếu Python dùng regex
  hoặc so chuỗi; không dùng readInt(min,max) với giới hạn mà Python không có. Cẩn thận tràn số: Python có số
  nguyên lớn tùy ý; nếu Python chấp nhận số rất dài thì phải xử lý như Python (so sánh chuỗi, hoặc từ chối
  đúng như Python sẽ từ chối vì vượt giới hạn logic).
- Thông báo trong quitf chỉ dùng ký tự ASCII (không dấu tiếng Việt).
- Không đọc/ghi file nào khác, không dùng thư viện ngoài chuẩn C++17.

Ngoài ra đề xuất các output thay thế để kiểm tra checker: với một số test ví dụ được cho, viết output KHÁC
đáp án nhưng vẫn đúng (nếu bài có nhiều đáp án), và vài output sai tinh vi (đúng định dạng nhưng sai logic).

Trả về JSON:
{"checker_cpp": "...", "extra_outputs": [{"example": <số thứ tự ví dụ, từ 1>, "output": "..."}]}"""


def _translate_prompt(code: str, statement: str, python_checker: str, examples: list[tuple[str, str]],
                      feedback: str = "") -> str:
    parts = [f"MÃ BÀI: {code}", "ĐỀ BÀI:", statement[:12000], "CHECKER PYTHON:", python_checker]
    for index, (inp, out) in enumerate(examples, start=1):
        parts.append(f"VÍ DỤ {index}:\n[input]\n{inp}\n[đáp án]\n{out}")
    if feedback:
        parts.append("LẦN TRƯỚC BẢN C++ CHƯA ĐẠT, HÃY SỬA:\n" + feedback)
    return "\n\n".join(parts)


def _compile(source: str, workdir: Path, name: str, themis: bool) -> Path:
    compiler = find_cpp_compiler()
    if not compiler:
        raise CheckerBuildError("Không tìm thấy trình biên dịch C++ (g++). Cài MinGW-w64 hoặc đặt BNOJ_CXX.")
    src = workdir / f"{name}.cpp"
    src.write_text(source, encoding="utf-8")
    exe = workdir / (f"{name}.exe" if os.name == "nt" else name)
    command = [compiler, "-std=c++17", "-O2", "-pipe", "-I", str(VENDOR_DIR), str(src), "-o", str(exe)]
    if themis:
        command[1:1] = ["-DTHEMIS", "-static"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=180, env=safe_env(), cwd=workdir)
    except subprocess.TimeoutExpired as exc:
        raise CheckerBuildError("Biên dịch checker quá 180 giây.") from exc
    if done.returncode != 0:
        raise CheckerBuildError((done.stderr or done.stdout)[-3000:])
    return exe


def _write_case(workdir: Path, index: int, inp: str, out: str, ans: str) -> list[str]:
    folder = workdir / "cases"
    folder.mkdir(exist_ok=True)
    paths = []
    for suffix, content in (("in", inp), ("out", out), ("ans", ans)):
        path = folder / f"{index}.{suffix}"
        path.write_text(content, encoding="utf-8")
        paths.append(str(path))
    return paths


def themis_score(exe: Path, code: str, inp: str, ans: str, out: str | None, workdir: Path) -> tuple[float, str]:
    """Chạy checker theo đúng giao thức Themis C7External; trả (điểm 0..1, nhận xét)."""
    root = Path(tempfile.mkdtemp(prefix="themis_", dir=workdir))
    data, work = root / "Problem" / code / "001", root / "work"
    data.mkdir(parents=True)
    work.mkdir()
    (data / f"{code}.inp").write_text(inp, encoding="utf-8")
    (data / f"{code}.out").write_text(ans, encoding="utf-8")
    if out is not None:
        (work / f"{code}.OUT").write_text(out, encoding="utf-8")
    stdin = f"{data}{os.sep}\n{work}{os.sep}\n".encode("utf-8")
    done = subprocess.run([str(exe)], input=stdin, capture_output=True, cwd=work, timeout=30, env=safe_env())
    lines = done.stdout.decode("utf-8", "replace").strip().splitlines()
    if done.returncode != 0 or not lines:
        raise CheckerBuildError(f"Checker Themis lỗi (mã {done.returncode}): {done.stderr[-500:]!r}")
    try:
        return float(lines[-1]), "\n".join(lines[:-1])
    except ValueError as exc:
        raise CheckerBuildError(f"Dòng cuối của checker Themis không phải số: {lines[-1]!r}") from exc


def perturbations(answer: str, rng: random.Random, count: int = 4) -> list[str]:
    """Các output bị làm hỏng từ đáp án đúng: đổi số, xóa/thêm/đảo token, rỗng, cắt cụt, chữ lạ."""
    tokens = answer.split()
    if not tokens:
        return ["1\n"]
    variants: set[str] = set()

    def emit(items: list[str]) -> None:
        variants.add(" ".join(items) + "\n")

    for _ in range(count * 3):
        if len(variants) >= count:
            break
        items = list(tokens)
        pos = rng.randrange(len(items))
        choice = rng.randrange(7)
        if choice == 0 and re.fullmatch(r"-?\d+", items[pos]):
            items[pos] = str(int(items[pos]) + rng.choice([-1, 1]))
        elif choice == 1 and re.fullmatch(r"-?\d+", items[pos]):
            items[pos] = str(-int(items[pos]) - 1)
        elif choice == 2 and len(items) > 1:
            del items[pos]
        elif choice == 3:
            items.append(items[pos])
        elif choice == 4 and len(items) > 1:
            other = rng.randrange(len(items))
            items[pos], items[other] = items[other], items[pos]
        elif choice == 5:
            items[pos] = rng.choice(["abc", "1e9", "0x1", "-", "99999999999999999999999"])
        else:
            items = items[: len(items) // 2]
        if " ".join(items) != " ".join(tokens):
            emit(items)
    variants.add("")
    return sorted(variants)


def _small_examples(tests: list[tuple[str, str]]) -> list[tuple[str, str]]:
    small = [t for t in tests if len(t[0]) + len(t[1]) <= EXAMPLE_CHAR_LIMIT]
    small.sort(key=lambda t: len(t[0]) + len(t[1]))
    return small[:MAX_EXAMPLES_FOR_LLM]


class _Reference:
    """Checker tham chiếu: checker Python đã kiểm chứng, hoặc phép so số thực của app."""

    def __init__(self, kind: str, epsilon: float, python_checker: str, workdir: Path):
        self.kind, self.epsilon = kind, epsilon
        self.command = python_command(python_checker, workdir, "reference_checker") if kind == "custom" else None
        self.workdir = workdir

    def accepts(self, index: int, inp: str, out: str, ans: str) -> bool:
        if self.command is None:
            return outputs_match(ans, out, self.epsilon)
        paths = _write_case(self.workdir, index, inp, out, ans)
        return run_program(self.command, "", timeout=30, cwd=self.workdir, args=paths).status == "ok"


def _differential(exe: Path, reference: _Reference, cases: list[tuple[str, str, str, str]], workdir: Path
                  ) -> tuple[int, list[str]]:
    """So kết luận của checker C++ (chế độ testlib argv) với checker tham chiếu trên mọi trường hợp."""

    def judge(item: tuple[int, tuple[str, str, str, str]]):
        index, (label, inp, out, ans) = item
        expected = reference.accepts(index, inp, out, ans)
        paths = _write_case(workdir, 100000 + index, inp, out, ans)
        result = subprocess.run([str(exe), *paths], capture_output=True, text=True, timeout=30, env=safe_env())
        got = result.returncode == 0
        if got == expected:
            return None
        return (f"[{label}] checker Python {'CHẤP NHẬN' if expected else 'TỪ CHỐI'}, C++ "
                f"{'CHẤP NHẬN' if got else 'TỪ CHỐI'} ({result.stderr.strip()[:200]})\n"
                f"input: {inp[:300]!r}\nđáp án: {ans[:300]!r}\noutput: {out[:300]!r}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        problems = [p for p in pool.map(judge, enumerate(cases)) if p]
    return len(cases) - len(problems), problems


def build_themis_checker(
    code: str,
    kind: str,
    tests: list[tuple[str, str]],
    *,
    epsilon: float = 1e-6,
    python_checker: str = "",
    statement: str = "",
    llm: LLM | None = None,
    cached_source: str = "",
    progress: Callable[[str], None] | None = None,
    seed: int = 2026,
) -> ThemisChecker:
    """Tạo checker C++ cho Themis, kiểm tra đối chiếu với checker tham chiếu rồi biên dịch Check<MÃ>.exe."""
    if kind not in {"float", "custom"}:
        raise ValueError(f"Bài {code} không cần checker riêng.")
    if kind == "custom" and not python_checker.strip():
        raise CheckerBuildError(f"Bài {code} cần checker riêng nhưng phiên bản này không có checker Python.")
    if not tests:
        raise CheckerBuildError(f"Bài {code} chưa có test để kiểm tra checker.")
    say = progress or (lambda message: None)
    rng = random.Random(seed)

    with tempfile.TemporaryDirectory(prefix="bnoj_themis_chk_") as temp_name:
        workdir = Path(temp_name)
        reference = _Reference(kind, epsilon, python_checker, workdir)
        identity = [(f"test {i} đúng", inp, ans, ans) for i, (inp, ans) in enumerate(tests, start=1)]
        bad = [i for i, (label, inp, out, ans) in enumerate(identity) if not reference.accepts(i, inp, out, ans)]
        if bad:
            raise CheckerBuildError(f"Checker tham chiếu từ chối chính đáp án của {len(bad)} test; hãy kiểm chứng lại bài.")
        perturbed = []
        for i, (inp, ans) in enumerate(tests, start=1):
            perturbed += [(f"test {i} bị làm hỏng", inp, out, ans) for out in perturbations(ans, rng)]
        rng.shuffle(perturbed)
        base_cases = identity + perturbed[:MAX_PERTURBED]
        examples = _small_examples(tests)

        feedback = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            extra: list[tuple[str, str, str, str]] = []
            if kind == "float":
                source = float_checker_source(code, epsilon)
            elif cached_source and attempt == 1:
                source = cached_source
            else:
                if llm is None:
                    raise CheckerBuildError("Cần API key để AI chuyển checker Python sang C++.")
                say(f"{code}: AI đang chuyển checker sang C++ (lần {attempt})...")
                data, _ = llm(TRANSLATE_SYSTEM, _translate_prompt(code, statement, python_checker, examples, feedback),
                              temperature=0.1 if attempt == 1 else 0.3)
                source = str(data.get("checker_cpp") or "")
                for item in data.get("extra_outputs") or []:
                    try:
                        inp, ans = examples[int(item.get("example")) - 1]
                    except (TypeError, ValueError, IndexError, AttributeError):
                        continue
                    extra.append((f"output thay thế cho ví dụ {item.get('example')}", inp, str(item.get("output", "")), ans))
            if "registerChecker" not in source:
                feedback = "Thiếu registerChecker(argc, argv, \"<MÃ BÀI>\") ở đầu main."
                continue
            say(f"{code}: đang biên dịch và đối chiếu checker C++...")
            try:
                argv_exe = _compile(source, workdir, f"argv{attempt}", themis=False)
            except CheckerBuildError as exc:
                if kind == "float":
                    raise
                say(f"{code}: bản C++ lần {attempt} lỗi biên dịch, gửi lại AI sửa.")
                feedback = f"Lỗi biên dịch:\n{exc}"
                continue
            cases = base_cases + extra
            agreed, mismatches = _differential(argv_exe, reference, cases, workdir)
            if mismatches:
                say(f"{code}: bản C++ lần {attempt} lệch {len(mismatches)}/{len(cases)} trường hợp, gửi lại AI sửa.")
                if kind == "float":
                    raise CheckerBuildError("Checker số thực lệch với phép so của app:\n" + mismatches[0])
                feedback = f"Lệch {len(mismatches)}/{len(cases)} trường hợp, ví dụ:\n" + "\n\n".join(mismatches[:4])
                continue
            say(f"{code}: đang biên dịch Check{code}.exe cho Themis...")
            exe = _compile(source, workdir, f"Check{code}", themis=True)
            inp, ans = tests[0]
            score, comment = themis_score(exe, code, inp, ans, ans, workdir)
            if score != 1.0:
                raise CheckerBuildError(f"Check{code}.exe chấm đáp án đúng được {score} điểm: {comment}")
            wrong = next(((i, o, a) for _, i, o, a in perturbed if not reference.accepts(-1, i, o, a)), None)
            if wrong is not None:
                score, comment = themis_score(exe, code, wrong[0], wrong[2], wrong[1], workdir)
                if score != 0.0:
                    raise CheckerBuildError(f"Check{code}.exe cho điểm {score} với output sai: {comment}")
            missing_score, _ = themis_score(exe, code, inp, ans, None, workdir)
            if missing_score != 0.0:
                raise CheckerBuildError(f"Check{code}.exe cho điểm {missing_score} khi thí sinh không có output.")
            accepted_alt = sum(1 for _, i, o, a in extra if o.split() != a.split() and reference.accepts(-2, i, o, a))
            summary = (f"Khớp checker {'Python' if kind == 'custom' else 'số thực của app'} {agreed}/{len(cases)} "
                       f"trường hợp ({len(identity)} test đúng, {len(cases) - len(identity)} output sai/thay thế"
                       + (f", {accepted_alt} output khác đáp án nhưng đúng" if accepted_alt else "")
                       + f"); chạy thử giao thức Themis đạt (lần {attempt}).")
            return ThemisChecker(kind=kind, source=source, exe=exe.read_bytes(), summary=summary)
        raise CheckerBuildError(f"Không tạo được checker C++ khớp checker Python sau {MAX_ATTEMPTS} lần. {feedback[:1500]}")


def vendor_files() -> dict[str, bytes]:
    return {name: (VENDOR_DIR / name).read_bytes() for name in VENDOR_HEADERS}


def fingerprint(kind: str, epsilon: float, python_checker: str, tests: list[tuple[str, str]]) -> str:
    """Khóa cache: checker đã tạo chỉ dùng lại khi cách chấm, checker Python và bộ test không đổi."""
    digest = hashlib.sha256()
    for part in (kind, repr(epsilon), python_checker, (VENDOR_DIR / "bnoj_checker.h").read_text("utf-8")):
        digest.update(part.encode("utf-8") + b"\0")
    for inp, ans in tests:
        digest.update(inp.encode("utf-8") + b"\0" + ans.encode("utf-8") + b"\0")
    return digest.hexdigest()[:32]
