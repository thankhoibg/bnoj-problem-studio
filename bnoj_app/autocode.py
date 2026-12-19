"""Pipeline kiểm chứng bài toán theo hướng AutoCode (Zhou et al., ICLR 2026, arXiv 2510.12803).

AutoCode không công bố mã nguồn/prompt; đây là bản cài đặt lại từ mô tả thuật toán trong bài báo,
điều chỉnh cho BNOJ:

1. Ví dụ trong đề là "sự thật": lời giải chuẩn (std) phải khớp.
2. Validator (Alg. 1): LLM sinh 40 input mẫu (10 hợp lệ + 30 gần hợp lệ) và 3 validator ứng viên;
   chọn validator phân loại đúng nhiều nhất (ví dụ trong đề được tính là hợp lệ).
3. Generator (Alg. 2): 4 chiến lược small / random / extreme / tle; lọc bằng validator, khử trùng
   theo nội dung, chọn bộ test cân bằng giữa các chiến lược.
4. Kiểm chứng kép: std vs brute (brute được phép TLE trên test lớn).
5. Khác AutoCode: khi lệch, gửi phản ví dụ nhỏ nhất cho LLM phân xử và sửa (tối đa N vòng)
   thay vì loại bài.
6. Output test do std đã kiểm chứng tính, không dùng oracle trong generator.
"""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from .deepseek import GenerationError, call_json
from .models import GenerationOptions, ProblemPackage, validate_problem_code
from .runner import (
    CompileError, RunResult, compile_cpp, extract_samples, normalize_input, outputs_match,
    python_command, run_program,
)

STRATEGIES = {
    # tên: (số file yêu cầu, có chạy brute không, tỉ trọng trong bộ test cuối)
    "small": (40, True, 0.20),
    "random": (40, True, 0.30),
    "extreme": (15, False, 0.25),
    "tle": (10, False, 0.25),
}
EVAL_VALID, EVAL_NEAR_VALID = 10, 30
VALIDATOR_CANDIDATES = 3
MAX_REPAIR_ROUNDS = 2
MAX_TEST_BYTES = 30 * 1024 * 1024
BRUTE_TIMEOUT = 3.0
PARALLEL_RUNS = 4

LLM = Callable[..., tuple[dict[str, Any], dict[str, int | None]]]


# --------------------------------------------------------------------------- prompts

COMMON_RULES = """
Bối cảnh: bài lập trình thi đấu trên BNOJ, đọc stdin, ghi stdout. Đề bài (Markdown, công thức trong ~...~)
được cung cấp đầy đủ. Chỉ trả về đúng một JSON object, không markdown fence. Code đặt trong chuỗi JSON,
không có markdown fence bên trong.
""".strip()

EVAL_CASES_SYSTEM = COMMON_RULES + f"""

Nhiệm vụ: tạo bộ input mẫu để CHẤM các validator (chương trình kiểm tra input có hợp lệ theo đề không).
Tạo đúng {EVAL_VALID} input HỢP LỆ và {EVAL_NEAR_VALID} input GẦN HỢP LỆ.
- Input gần hợp lệ: trông giống hợp lệ nhưng vi phạm ĐÚNG MỘT ràng buộc một cách tinh vi: vượt biên đúng
  1 đơn vị (0 thay vì 1, 10^9+1...), số phần tử không khớp n, thiếu/thừa dòng hoặc token, vi phạm điều kiện
  cấu trúc (phải phân biệt, phải tăng dần, đồ thị phải là cây/liên thông, tổng vượt giới hạn, chỉ số ngoài
  phạm vi...), sai kiểu (số thực thay vì số nguyên). Mỗi ràng buộc trong đề nên bị thử ít nhất một lần.
- Mọi input phải NHỎ (tối đa ~30 dòng). Với giới hạn kích thước lớn (n <= 10^5) vẫn dùng n nhỏ; để vi
  phạm giới hạn kích thước, cho n vượt giới hạn mà vẫn giữ input ngắn là chấp nhận được (input sẽ bị coi
  là không hợp lệ ở bước kiểm tra n).
Định dạng: {{"cases": [{{"input": "...", "valid": true, "violates": "ràng buộc bị vi phạm hoặc rỗng"}}]}}
""".strip()

VALIDATOR_SYSTEM = COMMON_RULES + f"""

Nhiệm vụ: viết {VALIDATOR_CANDIDATES} validator Python 3 ĐỘC LẬP, mỗi cái kiểm tra một input có hợp lệ
tuyệt đối theo đề không. Viết theo các cách khác nhau (ví dụ: đọc theo dòng / đọc theo token có kiểm tra
cấu trúc dòng / kiểm tra cấu trúc đồ thị bằng DSU hoặc BFS) để giảm lỗi chung.
Hợp đồng:
- Đọc toàn bộ sys.stdin. Exit code 0 nếu hợp lệ; exit code 1 nếu không hợp lệ và in lý do ngắn ra stderr.
- Kiểm tra MỌI ràng buộc: số dòng, số token mỗi dòng, số nguyên hợp lệ, miền giá trị, điều kiện cấu trúc
  (phân biệt, tăng dần, cây/liên thông, tổng giới hạn...), không thừa token. Chấp nhận khoảng trắng thừa
  cuối dòng và dòng trống ở cuối file.
- Chỉ dùng thư viện chuẩn, chạy O(kích thước input) để xử lý được input lớn nhất (đọc nhanh bằng
  sys.stdin.buffer nếu cần). Không đọc/ghi file, không mạng.
Định dạng: {{"validators": ["code 1", "code 2", "code 3"]}}
""".strip()

BRUTE_SYSTEM = COMMON_RULES + """

Nhiệm vụ: viết LỜI GIẢI TRÂU bằng Python 3 để đối chiếu với lời giải chuẩn.
- Đơn giản nhất có thể và HIỂN NHIÊN ĐÚNG: vét cạn, thử mọi khả năng, mô phỏng trực tiếp theo định nghĩa
  trong đề. KHÔNG dùng ý tưởng tối ưu, công thức hay cấu trúc dữ liệu thông minh nào nếu không bắt buộc.
- Không cần nhanh: chỉ chạy với input rất nhỏ. Nhưng phải xử lý đúng mọi trường hợp biên của input nhỏ.
- Đọc stdin, ghi stdout đúng format Output của đề. Chỉ dùng thư viện chuẩn.
Định dạng: {"approach": "mô tả ngắn cách vét cạn", "brute_code": "..."}
""".strip()

GENERATOR_SYSTEM = COMMON_RULES + """

Nhiệm vụ: viết MỘT chương trình Python 3 sinh INPUT test (không cần tính output).
Giao diện bắt buộc (argparse): --strategy {small,random,extreme,tle} --seed INT --count INT --output-dir DIR.
Ghi tối đa `count` file DIR/001.in, DIR/002.in, ... Mọi file PHẢI thỏa tuyệt đối mọi ràng buộc của đề
(sẽ bị validator loại nếu sai). Deterministic theo seed (random.Random(seed)). Chỉ thư viện chuẩn,
không mạng, không ghi ngoài DIR. Mỗi file <= 30 MB; ghi nhanh (join chuỗi rồi ghi một lần).
Các chiến lược (theo AutoCode):
- small: vét cạn/liệt kê có hệ thống các input RẤT NHỎ (mọi cấu hình nhỏ nhất có thể, các trường hợp
  biên như n=1, giá trị nhỏ nhất/lớn nhất, tất cả bằng nhau). Lời giải trâu sẽ chạy trên các test này.
  Nếu đề có nhiều testcase/truy vấn trong một file, gom nhiều trường hợp nhỏ vào một file (vẫn đúng giới hạn).
- random: ngẫu nhiên với kích thước đa dạng; khoảng 2/3 số file đủ nhỏ để lời giải trâu (vét cạn) chạy
  trong vài giây, phần còn lại cỡ trung bình đến lớn.
- extreme: biên và cực trị: kích thước tối đa, giá trị lớn nhất/nhỏ nhất (nguy cơ tràn số), tất cả bằng
  nhau, đã sắp xếp/ngược, cấu trúc đặc biệt (cây dạng đường thẳng, hình sao, đồ thị dày...), trường hợp
  phá thuật toán tham lam, va chạm hash, sai số số thực.
- tle: input kích thước TỐI ĐA được thiết kế để làm lời giải chậm hoặc ngây thơ bị quá thời gian
  (trường hợp xấu nhất của độ phức tạp, đệ quy sâu, nhiều truy vấn nặng nhất).
Định dạng: {"notes": "tóm tắt các loại test", "generator_code": "..."}
""".strip()

ARBITER_SYSTEM = COMMON_RULES + """

Nhiệm vụ: phân xử khi lời giải chuẩn (std, C++17) và lời giải trâu (brute, Python) cho kết quả khác nhau
hoặc một trong hai chạy lỗi. Nếu có "expected_output" thì đó là đáp án trong đề, là sự thật.
Hãy tự giải tay input được cung cấp, xác định chương trình nào sai và SỬA nó (trả về code đầy đủ).
Không đổi format input/output. std phải giữ độ phức tạp đủ nhanh cho giới hạn trong đề, C++17 hoàn chỉnh,
không có comment //.
Định dạng: {"analysis": "lý do ngắn", "wrong": "std" | "brute" | "both",
 "solution_code": "code C++ mới nếu std sai, ngược lại để rỗng",
 "brute_code": "code Python mới nếu brute sai, ngược lại để rỗng"}
""".strip()


MUTANT_COUNT = 6

MUTANT_SYSTEM = COMMON_RULES + f"""

Nhiệm vụ: đóng vai thí sinh mắc lỗi. Cho đề và lời giải ĐÚNG (std), viết {MUTANT_COUNT} lời giải C++17 SAI
một cách tinh vi, mỗi cái đại diện một lỗi điển hình khác nhau mà bộ test tốt phải bắt được. Chọn các lỗi
hợp lý nhất cho bài này, ví dụ:
- tràn số (int thay long long, quên modulo, nhân trước khi mod);
- sai biên / off-by-one, xử lý sai n nhỏ nhất hoặc giá trị lớn nhất;
- thiếu trường hợp đặc biệt mà đề nêu (đáp án -1, vô số nghiệm, không tồn tại...);
- tham lam / heuristic sai, chỉ đúng với dữ liệu ngẫu nhiên;
- đúng nhưng chậm (O(n^2) hoặc tệ hơn khi đề cần nhanh hơn) để phải bị TLE;
- hiểu sai một chi tiết của đề.
Mỗi mutant phải VƯỢT QUA ví dụ trong đề (lỗi khó thấy), biên dịch được, đọc stdin/ghi stdout.
Định dạng: {{"mutants": [{{"name": "tên ngắn", "bug": "mô tả lỗi", "code": "..."}}]}}
""".strip()

TARGETED_SYSTEM = COMMON_RULES + """

Nhiệm vụ: các lời giải SAI dưới đây vẫn vượt qua toàn bộ bộ test hiện có, tức bộ test còn yếu. Viết MỘT
chương trình Python 3 sinh input nhắm thẳng vào các lỗi đó (dữ liệu có cấu trúc được "cài" sẵn, không phải
ngẫu nhiên thuần), bao gồm cả cỡ nhỏ và cỡ lớn tối đa. Giao diện giống generator thông thường:
argparse --strategy (luôn là "targeted") --seed INT --count INT --output-dir DIR, ghi DIR/001.in...
Mọi file phải thỏa tuyệt đối ràng buộc của đề. Chỉ thư viện chuẩn, mỗi file <= 30 MB.
Định dạng: {"notes": "cách bắt từng lỗi", "generator_code": "..."}
""".strip()


def _problem_payload(package: ProblemPackage, options: GenerationOptions) -> str:
    return (
        f"# {package.title}\n\n{package.statement_markdown}\n\n"
        f"Giới hạn: time limit {options.time_limit_ms} ms, memory {options.memory_limit_mb} MB."
    )


# --------------------------------------------------------------------------- report

class StageResult(BaseModel):
    name: str
    status: str  # ok | warn | fail
    detail: str = ""


class StrategyStats(BaseModel):
    generated: int = 0
    invalid: int = 0
    duplicate: int = 0
    kept: int = 0
    invalid_examples: list[str] = Field(default_factory=list)


class MutantResult(BaseModel):
    name: str
    bug: str = ""
    status: str = "survived"  # killed | survived | compile_error
    killed_by: int = 0  # số test (trong kho) bắt được mutant
    killed_in_final: bool = False
    code: str = ""  # lưu lại để người ra đề tự xem mutant sống sót là bug thật hay tương đương


class VerificationReport(BaseModel):
    verdict: str = "failed"  # passed | warning | failed
    stages: list[StageResult] = Field(default_factory=list)
    samples_total: int = 0
    samples_passed: int = 0
    validator_scores: list[int] = Field(default_factory=list)
    validator_eval_cases: int = 0
    strategies: dict[str, StrategyStats] = Field(default_factory=dict)
    brute_compared: int = 0
    brute_timeouts: int = 0
    mismatches: int = 0
    repairs: list[str] = Field(default_factory=list)
    std_max_seconds: float = 0.0
    std_slow_tests: int = 0
    final_tests: int = 0
    mutants: list[MutantResult] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    log: list[str] = Field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.stages.append(StageResult(name=name, status=status, detail=detail))


@dataclass
class _Test:
    input: str
    strategy: str
    expected: str | None = None  # chỉ có với ví dụ trong đề
    std: RunResult | None = None
    brute: RunResult | None = None
    kills: set[int] = field(default_factory=set)  # chỉ số các mutant mà test này bắt được


@dataclass
class _Context:
    package: ProblemPackage
    options: GenerationOptions
    problem_code: str
    llm: LLM
    llm_args: tuple[str, str, str]
    work: Path
    report: VerificationReport
    progress: Callable[[str], None]
    tests: list[_Test] = field(default_factory=list)

    def ask(self, system: str, user: str, **kwargs: Any) -> dict[str, Any]:
        data, usage = self.llm(system, user, *self.llm_args, **kwargs)
        self.report.prompt_tokens += usage.get("prompt_tokens") or 0
        self.report.completion_tokens += usage.get("completion_tokens") or 0
        return data

    def log(self, message: str) -> None:
        self.report.log.append(message)
        self.progress(message)


# --------------------------------------------------------------------------- stages

def _ask_artifacts(ctx: _Context) -> tuple[list[dict], list[str], str, str]:
    """Bốn lời gọi LLM độc lập, chạy song song: eval cases, validators, brute, generator.
    brute không được xem lời giải chuẩn để tránh lỗi chung (SAGA, NeurIPS 2025)."""
    problem = _problem_payload(ctx.package, ctx.options)
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_cases = pool.submit(ctx.ask, EVAL_CASES_SYSTEM, problem, temperature=0.4)
        f_vals = pool.submit(ctx.ask, VALIDATOR_SYSTEM, problem, temperature=0.3)
        f_brute = pool.submit(ctx.ask, BRUTE_SYSTEM, problem, temperature=0.1)
        f_gen = pool.submit(ctx.ask, GENERATOR_SYSTEM, problem, temperature=0.3)
        cases = f_cases.result().get("cases") or []
        validators = [v for v in (f_vals.result().get("validators") or []) if isinstance(v, str) and v.strip()]
        brute = str(f_brute.result().get("brute_code") or "")
        generator = str(f_gen.result().get("generator_code") or "")
    cases = [c for c in cases if isinstance(c, dict) and isinstance(c.get("input"), str)]
    if not validators or not brute.strip() or not generator.strip():
        raise GenerationError("LLM không trả đủ validator / brute / generator.")
    return cases, validators, brute, generator


def _run_validator(ctx: _Context, command: list[str], text: str) -> tuple[bool, str]:
    result = run_program(command, text, timeout=20, cwd=ctx.work)
    return result.status == "ok", (result.stderr or result.status).strip()[:200]


def _select_validator(ctx: _Context, cases: list[dict], validators: list[str],
                      samples: list[tuple[str, str]]) -> tuple[list[str], str]:
    labelled = [(normalize_input(c["input"]), bool(c.get("valid"))) for c in cases]
    labelled += [(sample_input, True) for sample_input, _ in samples]
    ctx.report.validator_eval_cases = len(labelled)
    best: tuple[int, int] | None = None
    commands = []
    for index, code in enumerate(validators):
        command = python_command(code, ctx.work, f"validator{index}")
        commands.append(command)
        score = 0
        samples_ok = True
        for text, label in labelled:
            ok, _ = _run_validator(ctx, command, text)
            score += ok == label
        for sample_input, _ in samples:
            samples_ok &= _run_validator(ctx, command, sample_input)[0]
        ctx.report.validator_scores.append(score)
        # Ưu tiên validator chấp nhận mọi ví dụ trong đề, sau đó theo điểm (Alg. 1).
        key = (int(samples_ok), score)
        if best is None or key > best:
            best, chosen = key, index
    accuracy = best[1] / max(1, len(labelled))  # type: ignore[index]
    status = "ok" if accuracy >= 0.9 and best[0] else "warn"  # type: ignore[index]
    ctx.report.add(
        "Validator", status,
        f"Chọn ứng viên #{chosen + 1}: phân loại đúng {best[1]}/{len(labelled)} input mẫu "  # type: ignore[index]
        f"(điểm các ứng viên: {ctx.report.validator_scores})"
        + ("" if best[0] else "; CẢNH BÁO: validator từ chối ví dụ trong đề"),  # type: ignore[index]
    )
    return commands[chosen], validators[chosen]


def _generate_inputs(ctx: _Context, generator: str, validator: list[str],
                     plan: dict[str, int] | None = None, script: str = "gen_tests") -> dict[str, list[str]]:
    command = python_command(generator, ctx.work, script)
    seen: set[str] = {hashlib.sha1(t.input.encode()).hexdigest() for t in ctx.tests}
    kept: dict[str, list[str]] = {}
    plan = plan or {name: spec[0] for name, spec in STRATEGIES.items()}
    for offset, (strategy, count) in enumerate(plan.items()):
        stats = ctx.report.strategies.setdefault(strategy, StrategyStats())
        out_dir = ctx.work / f"gen_{strategy}"
        out_dir.mkdir(exist_ok=True)
        result = run_program(
            command, "", timeout=120, cwd=ctx.work,
            args=["--strategy", strategy, "--seed", str(ctx.options.seed + offset),
                  "--count", str(count), "--output-dir", str(out_dir)],
        )
        if result.status != "ok":
            ctx.log(f"Generator lỗi ở chiến lược {strategy}: {result.status} {result.stderr[-300:]}")
        files = sorted(p for p in out_dir.glob("*.in") if p.is_file())[:count]
        kept[strategy] = []
        for path in files:
            stats.generated += 1
            if path.stat().st_size > MAX_TEST_BYTES:
                stats.invalid += 1
                continue
            text = normalize_input(path.read_text(encoding="utf-8", errors="replace"))
            ok, reason = _run_validator(ctx, validator, text)
            if not ok:
                stats.invalid += 1
                if len(stats.invalid_examples) < 3:
                    stats.invalid_examples.append(reason)
                continue
            digest = hashlib.sha1(text.encode()).hexdigest()
            if digest in seen:
                stats.duplicate += 1
                continue
            seen.add(digest)
            kept[strategy].append(text)
        stats.kept = len(kept[strategy])
    return kept


def _bad_strategies(ctx: _Context) -> list[str]:
    bad = []
    for name, stats in ctx.report.strategies.items():
        if stats.generated == 0 or stats.kept == 0 or stats.invalid > stats.generated / 2:
            bad.append(name)
    return bad


def _run_all(ctx: _Context, std: list[str], brute: list[str], tests: list[_Test] | None = None) -> None:
    std_timeout = max(5.0, 3 * ctx.options.time_limit_ms / 1000)

    def run_one(test: _Test) -> None:
        test.std = run_program(std, test.input, std_timeout, ctx.work)
        # brute chạy trên ví dụ trong đề, small, random và targeted; bỏ qua extreme/tle (quá lớn).
        if STRATEGIES.get(test.strategy, (0, True, 0))[1]:
            test.brute = run_program(brute, test.input, BRUTE_TIMEOUT, ctx.work)
        else:
            test.brute = None

    with ThreadPoolExecutor(max_workers=PARALLEL_RUNS) as pool:
        list(pool.map(run_one, ctx.tests if tests is None else tests))


def _usable(test: _Test) -> bool:
    """Test dùng được: std chạy ổn và (nếu brute chạy xong) khớp brute."""
    return bool(
        test.std and test.std.status == "ok"
        and not (test.brute and test.brute.status == "ok" and not outputs_match(test.brute.stdout, test.std.stdout))
        and not (test.expected is not None and not outputs_match(test.expected, test.std.stdout))
    )


def _run_mutants(ctx: _Context, mutants: list[tuple[int, list[str]]], tests: list[_Test]) -> None:
    """Ghi vào test.kills các mutant bị test bắt (WA/RE/TLE)."""
    limit = ctx.options.time_limit_ms / 1000

    def run_pair(pair: tuple[int, list[str], _Test]) -> None:
        index, command, test = pair
        assert test.std is not None
        timeout = max(2 * limit, 3 * test.std.seconds + 0.5)  # bù nhiễu máy: chỉ tính TLE khi chậm rõ rệt
        result = run_program(command, test.input, timeout, ctx.work)
        if result.status != "ok" or not outputs_match(test.std.stdout, result.stdout):
            test.kills.add(index)

    pairs = [(index, command, test) for index, command in mutants for test in tests if _usable(test)]
    with ThreadPoolExecutor(max_workers=PARALLEL_RUNS) as pool:
        list(pool.map(run_pair, pairs))


def _mutation_stage(ctx: _Context, std_code: str, std_cmd: list[str], brute_cmd: list[str],
                    validator_cmd: list[str]) -> str | None:
    """Sinh lời giải sai điển hình, đo bộ test có bắt được không; sinh test nhắm mục tiêu cho mutant
    sống sót. Trả về generator nhắm mục tiêu (nếu có) để lưu lại."""
    report = ctx.report
    problem = _problem_payload(ctx.package, ctx.options)
    data = ctx.ask(MUTANT_SYSTEM, problem + "\n\nLời giải đúng (std):\n" + std_code, temperature=0.5)
    raw = [m for m in (data.get("mutants") or []) if isinstance(m, dict) and str(m.get("code") or "").strip()]
    compiled: list[tuple[int, list[str]]] = []
    for index, item in enumerate(raw[: MUTANT_COUNT + 2]):
        result = MutantResult(name=str(item.get("name") or f"mutant {index + 1}")[:80],
                              bug=str(item.get("bug") or "")[:300], code=str(item["code"]))
        try:
            compiled.append((index, compile_cpp(str(item["code"]), ctx.work, f"mutant{index}")))
        except CompileError:
            result.status = "compile_error"
        report.mutants.append(result)
    if not compiled:
        report.add("Độ mạnh bộ test (mutation)", "warn", "Không có lời giải sai nào biên dịch được để đo.")
        return None

    ctx.log(f"Chạy {len(compiled)} lời giải sai điển hình trên kho test...")
    _run_mutants(ctx, compiled, ctx.tests)
    survivors = [i for i, _ in compiled if not any(i in t.kills for t in ctx.tests)]
    targeted_code = None
    if survivors:
        ctx.log(f"{len(survivors)} lời giải sai lọt qua mọi test; sinh test nhắm mục tiêu...")
        detail = [{"name": report.mutants[i].name, "bug": report.mutants[i].bug, "code": str(raw[i]["code"])}
                  for i in survivors]
        reply = ctx.ask(TARGETED_SYSTEM, problem + "\n\nCác lời giải sai còn sống:\n"
                        + json.dumps(detail, ensure_ascii=False), temperature=0.3)
        targeted_code = str(reply.get("generator_code") or "")
        if targeted_code.strip():
            kept = _generate_inputs(ctx, targeted_code, validator_cmd, {"targeted": 15}, "gen_targeted")
            new_tests = [_Test(text, "targeted") for text in kept.get("targeted", [])]
            _run_all(ctx, std_cmd, brute_cmd, new_tests)
            ctx.tests += new_tests
            broken = [t for t in new_tests if not _usable(t)]
            if broken:
                report.add("Test nhắm mục tiêu", "fail",
                           f"{len(broken)} test mới làm std lỗi hoặc lệch brute — cần xem lại lời giải.")
            _run_mutants(ctx, compiled, [t for t in new_tests if _usable(t)])
    for index, _ in compiled:
        killers = sum(1 for t in ctx.tests if index in t.kills)
        report.mutants[index].killed_by = killers
        report.mutants[index].status = "killed" if killers else "survived"
    return targeted_code


def _failures(ctx: _Context) -> list[tuple[str, _Test]]:
    failures: list[tuple[str, _Test]] = []
    for test in ctx.tests:
        std, brute = test.std, test.brute
        assert std is not None
        if test.expected is not None:
            if std.status != "ok" or not outputs_match(test.expected, std.stdout):
                failures.append(("std sai ví dụ trong đề", test))
                continue
            if brute and brute.status == "ok" and not outputs_match(test.expected, brute.stdout):
                failures.append(("brute sai ví dụ trong đề", test))
                continue
        if std.status == "re":
            failures.append(("std lỗi runtime", test))
        elif brute and brute.status == "re":
            failures.append(("brute lỗi runtime", test))
        elif brute and brute.status == "ok" and std.status == "ok" and not outputs_match(brute.stdout, std.stdout):
            failures.append(("std và brute khác kết quả", test))
    return failures


def _arbitrate(ctx: _Context, kind: str, test: _Test, total: int, std_code: str,
               brute_code: str) -> tuple[str, str, str, str]:
    """Trả về (bên sai, std mới, brute mới, phân tích)."""
    def show(result: RunResult | None) -> str:
        if result is None:
            return "(không chạy)"
        if result.status != "ok":
            return f"[{result.status}] {result.stderr[-500:]}"
        return result.stdout[:2000]

    payload = {
        "problem": _problem_payload(ctx.package, ctx.options),
        "issue": f"{kind} (tổng {total} test lỗi; đây là input nhỏ nhất)",
        "input": test.input[:3000],
        "expected_output": test.expected,
        "std_output": show(test.std),
        "brute_output": show(test.brute),
        "std_code": std_code,
        "brute_code": brute_code,
    }
    data = ctx.ask(ARBITER_SYSTEM, json.dumps(payload, ensure_ascii=False), temperature=0.1)
    return (str(data.get("wrong") or "").strip(), str(data.get("solution_code") or ""),
            str(data.get("brute_code") or ""), str(data.get("analysis") or "")[:300])


def _output_key(test: _Test) -> str:
    return " ".join((test.std.stdout if test.std else "").split())[:500]


def _pick_diverse(pool: list[_Test], quota: int, taken_outputs: set[str]) -> list[_Test]:
    """Lấy tối đa quota test, ưu tiên test có output chưa xuất hiện (tránh 5 test cùng đáp án)."""
    fresh, repeat = [], []
    for test in pool:
        key = _output_key(test)
        if key not in taken_outputs and key not in {_output_key(t) for t in fresh}:
            fresh.append(test)
        else:
            repeat.append(test)
    picked = (fresh + repeat)[:quota]
    taken_outputs.update(_output_key(t) for t in picked)
    return picked


def _select_final(ctx: _Context, test_count: int) -> list[_Test]:
    ok = [t for t in ctx.tests if _usable(t)]
    chosen = [t for t in ok if t.strategy == "sample"][:test_count]
    taken = {_output_key(t) for t in chosen}

    # 1) Phủ mutant: mỗi lời giải sai bị bắt bởi ít nhất một test (tham lam theo số mutant mới bắt được).
    uncovered = set().union(*(t.kills for t in ok)) - set().union(*(t.kills for t in chosen), set())
    while uncovered and len(chosen) < test_count:
        best = max((t for t in ok if t not in chosen),
                   key=lambda t: (len(t.kills & uncovered), -len(t.input)), default=None)
        if best is None or not best.kills & uncovered:
            break
        chosen.append(best)
        taken.add(_output_key(best))
        uncovered -= best.kills

    # 2) Phần còn lại chia theo tỉ trọng chiến lược, đa dạng output.
    remaining = test_count - len(chosen)
    weights = {name: spec[2] for name, spec in STRATEGIES.items()}
    if any(t.strategy == "targeted" for t in ok):
        weights["targeted"] = 0.2
    total = sum(weights.values())
    pools: dict[str, list[_Test]] = {}
    for name in weights:
        pool = sorted((t for t in ok if t.strategy == name and t not in chosen), key=lambda t: len(t.input))
        if name in ("extreme", "tle", "targeted"):
            pool = pool[::-1]  # lớn nhất trước
        else:
            pool = pool[::2] + pool[1::2]  # trải đều theo kích thước
        pools[name] = pool
    for name, weight in weights.items():
        picked = _pick_diverse(pools[name], round(remaining * weight / total), taken)
        chosen += picked
        pools[name] = [t for t in pools[name] if t not in picked]
    leftovers = sorted((t for p in pools.values() for t in p), key=lambda t: -len(t.input))
    chosen += _pick_diverse(leftovers, max(0, test_count - len(chosen)), taken)
    return chosen[:test_count]


def _zip_tests(tests: list[_Test], code: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index, test in enumerate(tests, start=1):
            folder = f"{code}/test{index:02d}"
            archive.writestr(f"{folder}/{code}.inp", test.input)
            archive.writestr(f"{folder}/{code}.out", test.std.stdout if test.std else "")
    return buffer.getvalue()


# --------------------------------------------------------------------------- pipeline

def run_autocode(
    package: ProblemPackage,
    problem_code: str,
    options: GenerationOptions,
    api_key: str,
    base_url: str,
    model: str,
    progress: Callable[[str], None] = lambda message: None,
    llm: LLM = call_json,
) -> tuple[ProblemPackage, VerificationReport, bytes | None]:
    """Chạy toàn bộ pipeline. Trả về (package đã cập nhật, báo cáo, zip bộ test hoặc None)."""
    problem_code = validate_problem_code(problem_code)
    report = VerificationReport()
    with tempfile.TemporaryDirectory(prefix="bnoj_autocode_") as temp:
        ctx = _Context(package, options, problem_code, llm, (api_key, base_url, model),
                       Path(temp), report, progress)
        try:
            return _pipeline(ctx)
        except (GenerationError, CompileError) as exc:
            report.add("Dừng", "fail", str(exc)[:1500])
            report.verdict = "failed"
            return package, report, None


def _pipeline(ctx: _Context) -> tuple[ProblemPackage, VerificationReport, bytes | None]:
    report, package = ctx.report, ctx.package
    std_code = package.solution_code

    samples = extract_samples(package.statement_markdown)
    report.samples_total = len(samples)
    if not samples:
        report.add("Ví dụ trong đề", "warn", "Không tách được ví dụ (cần #### **Input** / #### **Output** + code block).")
    ctx.tests = [_Test(inp, "sample", expected=out) for inp, out in samples]

    ctx.log("Đang sinh validator, brute, generator (4 lời gọi song song)...")
    cases, validators, brute_code, generator = _ask_artifacts(ctx)

    ctx.log("Đang chọn validator tốt nhất...")
    validator_cmd, validator_code = _select_validator(ctx, cases, validators, samples)

    ctx.log("Đang sinh và lọc test theo 4 chiến lược...")
    kept = _generate_inputs(ctx, generator, validator_cmd)
    bad = _bad_strategies(ctx)
    if bad:
        ctx.log(f"Generator yếu ở {bad}; yêu cầu viết lại một lần...")
        feedback = {name: report.strategies[name].model_dump() for name in bad}
        retry = ctx.ask(
            GENERATOR_SYSTEM,
            _problem_payload(package, ctx.options)
            + "\n\nBản generator trước bị validator loại nhiều/không sinh được file ở các chiến lược sau "
            + json.dumps(feedback, ensure_ascii=False) + "\nCode trước:\n" + generator,
            temperature=0.2,
        )
        if str(retry.get("generator_code") or "").strip():
            generator = str(retry["generator_code"])
            for name in bad:
                report.strategies.pop(name, None)
            kept.update({k: v for k, v in _generate_inputs(ctx, generator, validator_cmd).items() if k in bad})
            for name, stats in report.strategies.items():
                if name not in bad:
                    continue
                stats.kept = len(kept.get(name, []))
    summary = ", ".join(f"{k}: {v.kept}/{v.generated}" for k, v in report.strategies.items())
    report.add("Generator", "warn" if _bad_strategies(ctx) else "ok",
               f"Test hợp lệ & không trùng / đã sinh — {summary}")
    for strategy, inputs in kept.items():
        ctx.tests += [_Test(text, strategy) for text in inputs]

    for round_no in range(MAX_REPAIR_ROUNDS + 1):
        ctx.log(f"Biên dịch và đối chiếu std vs brute (vòng {round_no + 1})...")
        try:
            std_cmd = compile_cpp(std_code, ctx.work, f"std{round_no}")
        except CompileError as exc:
            if round_no == MAX_REPAIR_ROUNDS:
                raise
            failing = _Test("", "compile", std=RunResult("re", "", str(exc), 0.0))
            _, new_std, _, _ = _arbitrate(ctx, "std không biên dịch được", failing, 1, std_code, brute_code)
            report.repairs.append(f"Vòng {round_no + 1}: sửa lỗi biên dịch std")
            std_code = new_std or std_code
            continue
        brute_cmd = python_command(brute_code, ctx.work, f"brute{round_no}")
        _run_all(ctx, std_cmd, brute_cmd)
        failures = _failures(ctx)
        if not failures or round_no == MAX_REPAIR_ROUNDS:
            break
        kind, test = min(failures, key=lambda item: (item[1].expected is None, len(item[1].input)))
        ctx.log(f"Phát hiện {len(failures)} test lỗi ({kind}); nhờ LLM phân xử...")
        wrong, new_std, new_brute, analysis = _arbitrate(
            ctx, kind, test, len(failures), std_code, brute_code
        )
        report.repairs.append(f"Vòng {round_no + 1}: {kind} → sửa {wrong or '?'}. {analysis.strip()}")
        if wrong in ("std", "both") and new_std.strip():
            std_code = new_std
        if wrong in ("brute", "both") and new_brute.strip():
            brute_code = new_brute

    sample_tests = [t for t in ctx.tests if t.expected is not None]
    report.samples_passed = sum(
        1 for t in sample_tests if t.std and t.std.status == "ok" and outputs_match(t.expected or "", t.std.stdout)
    )
    if samples:
        report.add("Ví dụ trong đề", "ok" if report.samples_passed == len(samples) else "fail",
                   f"std đúng {report.samples_passed}/{len(samples)} ví dụ")

    compared = [t for t in ctx.tests if t.brute and t.brute.status == "ok" and t.std and t.std.status == "ok"]
    report.brute_compared = len(compared)
    report.brute_timeouts = sum(1 for t in ctx.tests if t.brute and t.brute.status == "tle")
    report.mismatches = len(failures)
    if failures:
        kinds = sorted({kind for kind, _ in failures})
        report.add("Kiểm chứng kép std vs brute", "fail",
                   f"Còn {len(failures)} test lỗi sau {len(report.repairs)} lần sửa: {', '.join(kinds)}")
    else:
        status = "ok" if report.brute_compared >= 10 else "warn"
        report.add("Kiểm chứng kép std vs brute", status,
                   f"Khớp {report.brute_compared} test (brute quá giờ ở {report.brute_timeouts} test lớn)"
                   + ("" if status == "ok" else "; quá ít test được đối chiếu"))

    # Thời gian đo lúc chạy song song (cùng brute) bị nhiễu: đo lại tuần tự trên các test lớn nhất.
    limit = ctx.options.time_limit_ms / 1000
    heaviest = sorted((t for t in ctx.tests if t.std and t.std.status == "ok"),
                      key=lambda t: (t.std.seconds, len(t.input)), reverse=True)[:5]  # type: ignore[union-attr]
    for test in heaviest:
        rerun = run_program(std_cmd, test.input, max(5.0, 3 * limit), ctx.work)
        if rerun.status == "ok":
            test.std.seconds = rerun.seconds  # type: ignore[union-attr]
    times = [t.std.seconds for t in ctx.tests if t.std and t.std.status == "ok"]
    report.std_max_seconds = round(max(times, default=0.0), 3)
    report.std_slow_tests = sum(1 for s in times if s > limit)
    std_tle = sum(1 for t in ctx.tests if t.std and t.std.status == "tle")
    report.add(
        "Thời gian chạy std", "ok" if not report.std_slow_tests and not std_tle else "warn",
        f"Lâu nhất {report.std_max_seconds:.2f}s / TL {limit:.2f}s (đo trên máy này"
        + (f"; {report.std_slow_tests} test vượt TL" if report.std_slow_tests else "")
        + (f"; {std_tle} test quá {max(5.0, 3 * limit):.0f}s" if std_tle else "") + ")",
    )

    targeted_code = None
    if not failures:
        try:
            targeted_code = _mutation_stage(ctx, std_code, std_cmd, brute_cmd, validator_cmd)
        except GenerationError as exc:  # bước bổ sung: lỗi API không làm hỏng kết quả đã kiểm chứng
            report.add("Độ mạnh bộ test (mutation)", "warn", f"Bỏ qua do lỗi API: {exc}")

    final = _select_final(ctx, ctx.options.test_count)
    report.final_tests = len(final)
    report.add("Đóng gói bộ test", "ok" if len(final) == ctx.options.test_count else "warn",
               f"{len(final)}/{ctx.options.test_count} test; output tính bằng std đã kiểm chứng; "
               f"{len({_output_key(t) for t in final})} output khác nhau")

    measured = [m for m in report.mutants if m.status != "compile_error"]
    if measured:
        final_kills = set().union(*(t.kills for t in final))
        for index, mutant in enumerate(report.mutants):
            mutant.killed_in_final = index in final_kills
        caught = sum(m.killed_in_final for m in measured)
        survivors = [m.name for m in measured if m.status == "survived"]
        report.add(
            "Độ mạnh bộ test (mutation)", "ok" if caught == len(measured) else "warn",
            f"Bộ test cuối bắt {caught}/{len(measured)} lời giải sai điển hình"
            + (f"; lọt qua mọi test: {', '.join(survivors)} (có thể bộ test còn yếu, hoặc lời giải 'sai' đó thực ra đúng)"
               if survivors else ""),
        )
    if targeted_code:
        generator = generator.strip() + "\n\n# ===== Generator nhắm mục tiêu (mutation) =====\n" + targeted_code

    statuses = {stage.status for stage in report.stages}
    report.verdict = "failed" if "fail" in statuses else "warning" if "warn" in statuses else "passed"
    updated = package.model_copy(update={
        "solution_code": std_code.strip(),
        "brute_code": brute_code.strip(),
        "validator_code": validator_code.strip(),
        "test_generator_code": generator.strip(),
    })
    tests_zip = _zip_tests(final, ctx.problem_code) if final else None
    return updated, report, tests_zip
