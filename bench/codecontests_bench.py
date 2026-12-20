"""Đo pipeline trên một bài CodeContests (DeepMind) có sẵn test chính thức và bài nộp thật đúng/sai.

Không cần sinh code mẫu: bài nộp đúng của người là đáp án tham chiếu, bài nộp sai của người (đã bị
Codeforces chấm sai trên bộ test đầy đủ) dùng để đo độ mạnh của bộ test do pipeline sinh ra.

    python bench/codecontests_bench.py fetch --index 22                # tải 1 bài (tập test) vào bench/data
    python bench/codecontests_bench.py evaluate --index 22 --only-official   # kiểm tra công cụ, không tốn token
    python bench/codecontests_bench.py run --index 22 --budget-usd 0.08 --skip-mutation

Chỉ số:
- std_official: lời giải chuẩn do pipeline viết qua bao nhiêu test chính thức.
- wrong_killed: bao nhiêu bài nộp sai bị bộ test (của pipeline / chính thức) bắt được.
- correct_rejected: bao nhiêu bài nộp đúng bị bộ test của pipeline đánh trượt (output kỳ vọng sai, TL quá chặt).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values  # noqa: E402

from bnoj_app import autocode  # noqa: E402
from bnoj_app.deepseek import GenerationError, call_json, generate_package_with_usage  # noqa: E402
from bnoj_app.models import GenerationOptions  # noqa: E402
from bnoj_app.runner import CompileError, compile_cpp, outputs_match, run_program  # noqa: E402
from bnoj_app.themis import tests_from_zip  # noqa: E402

DATA_DIR = ROOT / "bench" / "data"
ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=deepmind/code_contests&config=default"
            "&split={split}&offset={index}&length=1")
CPP = 2  # mã ngôn ngữ C++ trong CodeContests
# Giá deepseek-flash mỗi 1 triệu token (bảng giá DeepSeek, 12/2026). Peak: 01-04h, 06-10h UTC thứ 2-6.
PRICE = {"offpeak": (0.15, 0.60), "peak": (0.30, 1.20)}


def is_peak(now: time.struct_time | None = None) -> bool:
    now = now or time.gmtime()
    return now.tm_wday < 5 and (1 <= now.tm_hour < 4 or 6 <= now.tm_hour < 10)


class Budget:
    """Chặn gọi API khi chi phí ước tính (tính mọi token input là cache miss, giá theo giờ) chạm trần."""

    def __init__(self, cap_usd: float):
        self.cap, self.spent, self.calls = cap_usd, 0.0, []

    def add(self, label: str, usage: dict) -> None:
        inp, out = PRICE["peak" if is_peak() else "offpeak"]
        cost = ((usage.get("prompt_tokens") or 0) * inp + (usage.get("completion_tokens") or 0) * out) / 1e6
        self.spent += cost
        self.calls.append({"label": label, **usage, "usd": round(cost, 5)})

    def guard(self, label: str) -> None:
        if self.spent >= self.cap:
            raise GenerationError(f"Dừng gọi API ({label}): đã tiêu ~${self.spent:.4f}, chạm trần ${self.cap}.")

    def wrap(self, llm):
        def guarded(system, user, *args, **kwargs):
            self.guard("autocode")
            data, usage = llm(system, user, *args, **kwargs)
            self.add("autocode", usage)
            return data, usage
        return guarded


def row_path(index: int, split: str) -> Path:
    return DATA_DIR / f"{split}_{index}.json"


def fetch(index: int, split: str = "test") -> dict:
    path = row_path(index, split)
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        raw = urllib.request.urlopen(ROWS_URL.format(split=split, index=index), timeout=180).read()
        path.write_bytes(raw)
    return json.loads(path.read_text("utf-8"))["rows"][0]["row"]


def official_tests(row: dict) -> list[tuple[str, str]]:
    tests = []
    for group in ("public_tests", "private_tests", "generated_tests"):
        tests += list(zip(row[group]["input"], row[group]["output"]))
    return tests


def time_limit_seconds(row: dict) -> float:
    limit = row.get("time_limit") or {}
    return (limit.get("seconds") or 0) + (limit.get("nanos") or 0) / 1e9 or 2.0


def problem_code(row: dict) -> str:
    return "CC" + row["name"].split(".")[0].replace("_", "")


def _compile_all(sources: list[str], workdir: Path, prefix: str) -> list[list[str] | None]:
    def build(item):
        index, source = item
        folder = workdir / f"{prefix}{index}"
        folder.mkdir(exist_ok=True)
        try:
            return compile_cpp(source, folder, "sol", timeout=120)
        except CompileError:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(build, enumerate(sources)))


def _first_failure(command: list[str], tests: list[tuple[str, str]], tl: float, workdir: Path) -> str | None:
    """Chạy lần lượt các test; trả về lý do của test đầu tiên bị sai (WA/TLE/RE), None nếu qua hết."""
    for index, (inp, expected) in enumerate(tests, start=1):
        result = run_program(command, inp, timeout=tl, cwd=workdir)
        if result.status == "tle":
            return f"TLE@{index}"
        if result.status != "ok":
            return f"RE@{index}"
        if not outputs_match(expected, result.stdout):
            return f"WA@{index}"
    return None


def evaluate(row: dict, our_tests: list[tuple[str, str]] | None, std_code: str | None, tl_factor: float,
             correct_sample: int, wrong_limit: int, seed: int) -> dict:
    official = official_tests(row)
    tl = time_limit_seconds(row) * tl_factor
    rng = random.Random(seed)
    correct = [s for s, lang in zip(row["solutions"]["solution"], row["solutions"]["language"]) if lang == CPP]
    wrong = [s for s, lang in zip(row["incorrect_solutions"]["solution"], row["incorrect_solutions"]["language"])
             if lang == CPP]
    correct = rng.sample(correct, min(correct_sample, len(correct)))
    wrong = rng.sample(wrong, min(wrong_limit, len(wrong)))
    result: dict = {"time_limit_s": tl, "official_tests": len(official),
                    "official_max_input_chars": max(len(i) for i, _ in official)}
    if our_tests is not None:
        result["our_tests"] = len(our_tests)
        result["our_max_input_chars"] = max(len(i) for i, _ in our_tests)

    with tempfile.TemporaryDirectory(prefix="bnoj_bench_") as temp:
        workdir = Path(temp)
        start = time.time()
        correct_cmds = _compile_all(correct, workdir, "ok")
        wrong_cmds = _compile_all(wrong, workdir, "bad")
        result["compile_seconds"] = round(time.time() - start, 1)
        correct_cmds = [c for c in correct_cmds if c]
        wrong_cmds = [c for c in wrong_cmds if c]
        result["correct_compiled"], result["wrong_compiled"] = len(correct_cmds), len(wrong_cmds)

        test_sets = {"official": official}
        if our_tests is not None:
            test_sets["ours"] = our_tests

        def judge(command):
            return {name: _first_failure(command, tests, tl, workdir) for name, tests in test_sets.items()}

        with ThreadPoolExecutor(max_workers=4) as pool:
            correct_res = list(pool.map(judge, correct_cmds))
            wrong_res = list(pool.map(judge, wrong_cmds))

        for name in test_sets:
            result[f"correct_rejected_{name}"] = [r[name] for r in correct_res if r[name]]
            killed = [r[name] for r in wrong_res if r[name]]
            result[f"wrong_killed_{name}"] = len(killed)
            result[f"wrong_kill_kinds_{name}"] = _kinds(killed)
        if our_tests is not None:
            result["wrong_killed_only_by_ours"] = sum(1 for r in wrong_res if r["ours"] and not r["official"])
            result["wrong_killed_only_by_official"] = sum(1 for r in wrong_res if r["official"] and not r["ours"])
            result["wrong_survived_both"] = sum(1 for r in wrong_res if not r["ours"] and not r["official"])
        if std_code:
            std_cmd = compile_cpp(std_code, workdir, "std")
            passed = 0
            for inp, expected in official:
                out = run_program(std_cmd, inp, timeout=tl, cwd=workdir)
                passed += out.status == "ok" and outputs_match(expected, out.stdout)
            result["std_official_passed"] = passed
    return result


def _kinds(failures: list[str]) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for failure in failures:
        kind = failure.split("@")[0]
        kinds[kind] = kinds.get(kind, 0) + 1
    return kinds


def run_pipeline(row: dict, budget: Budget, skip_mutation: bool, test_count: int, seed: int):
    env = dotenv_values(ROOT / ".env")
    key = env.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
    base_url = env.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    model = env.get("DEEPSEEK_MODEL") or "deepseek-flash"
    code = problem_code(row)
    options = GenerationOptions(
        difficulty="Khó", test_count=test_count, seed=seed,
        time_limit_ms=int(time_limit_seconds(row) * 1000),
        memory_limit_mb=int((row.get("memory_limit_bytes") or 256_000_000) // 1_000_000),
        extra_requirements="Đây là đề hoàn chỉnh lấy từ Codeforces: viết lại trung thành, giữ nguyên ràng buộc "
                           "và các ví dụ (input/output) đúng từng ký tự.",
    )
    budget.guard("generate")
    started = time.time()
    package, usage = generate_package_with_usage(row["description"], code, options, key, base_url, model)
    budget.add("generate", usage)
    print(f"[gen] xong sau {time.time() - started:.0f}s, ~${budget.spent:.4f}", flush=True)

    if skip_mutation:
        def no_mutation(ctx, *args, **kwargs):
            ctx.report.add("Độ mạnh bộ test (mutation)", "warn", "Bỏ qua trong lần đo (đo bằng bài nộp sai thật).")
            return None
        autocode._mutation_stage = no_mutation
    started = time.time()
    updated, report, tests_zip = autocode.run_autocode(
        package, code, options, key, base_url, model,
        progress=lambda message: print("[autocode]", message, flush=True), llm=budget.wrap(call_json),
    )
    print(f"[autocode] xong sau {time.time() - started:.0f}s, verdict={report.verdict}, ~${budget.spent:.4f}",
          flush=True)
    return updated, report, tests_zip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fetch", "evaluate", "run"])
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--budget-usd", type=float, default=0.08)
    parser.add_argument("--skip-mutation", action="store_true")
    parser.add_argument("--only-official", action="store_true")
    parser.add_argument("--test-count", type=int, default=40)
    parser.add_argument("--tl-factor", type=float, default=2.0)
    parser.add_argument("--correct-sample", type=int, default=15)
    parser.add_argument("--wrong-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    row = fetch(args.index, args.split)
    print(f"{row['name']} (rating {row['cf_rating']}), TL {time_limit_seconds(row)}s", flush=True)
    if args.command == "fetch":
        return
    out_dir = Path(args.out or DATA_DIR / f"result_{args.split}_{args.index}")
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"problem": row["name"], "rating": row["cf_rating"]}
    our_tests = std_code = None
    if args.command == "run":
        budget = Budget(args.budget_usd)
        try:
            package, report, tests_zip = run_pipeline(row, budget, args.skip_mutation, args.test_count, args.seed)
        finally:
            (out_dir / "cost.json").write_text(json.dumps({"usd": budget.spent, "calls": budget.calls}, indent=1))
        (out_dir / "package.json").write_text(package.model_dump_json(indent=1), encoding="utf-8")
        (out_dir / "report.json").write_text(report.model_dump_json(indent=1), encoding="utf-8")
        result.update({"verdict": report.verdict, "usd_estimated": round(budget.spent, 4),
                       "stages": [(s.name, s.status) for s in report.stages]})
        if tests_zip:
            (out_dir / "tests.zip").write_bytes(tests_zip)
            our_tests = [(i.decode(), o.decode()) for i, o in tests_from_zip(tests_zip)]
        std_code = package.solution_code
    elif not args.only_official and (out_dir / "tests.zip").exists():
        our_tests = [(i.decode(), o.decode()) for i, o in tests_from_zip((out_dir / "tests.zip").read_bytes())]
        std_code = json.loads((out_dir / "package.json").read_text("utf-8"))["solution_code"]
    started = time.time()
    result.update(evaluate(row, our_tests, std_code, args.tl_factor, args.correct_sample, args.wrong_limit,
                           args.seed))
    result["evaluate_seconds"] = round(time.time() - started, 1)
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
