import io
import zipfile

import pytest

from bnoj_app import autocode
from bnoj_app.artifacts import retarget_tests_zip
from bnoj_app.models import GenerationOptions, ProblemPackage
from bnoj_app.runner import extract_samples, find_cpp_compiler, outputs_match


STATEMENT = """Cho hai số nguyên ~a~ và ~b~. Hãy tính tổng của chúng. Đây là mô tả đủ dài để qua validation.
## **Input**
Một dòng gồm hai số nguyên ~a, b~ (~1 <= a, b <= 100~).
## **Output**
In ra ~a + b~.
## **Example**
### **Testcase 1**
#### **Input**
```text
1 2
```
#### **Output**
```text
3
```
### **Testcase 2**
#### **Input**
```
40 2
```
#### **Output**
```
42
```
"""

GOOD_STD = "#include <iostream>\nint main(){long long a,b;std::cin>>a>>b;std::cout<<a+b<<\"\\n\";}"
BUGGY_STD = "#include <iostream>\nint main(){long long a,b;std::cin>>a>>b;std::cout<<(a==b?a+b+1:a+b)<<\"\\n\";}"

GOOD_VALIDATOR = r'''
import sys
lines = sys.stdin.read().strip().split("\n")
if len(lines) != 1: sys.exit("so dong")
parts = lines[0].split()
if len(parts) != 2 or not all(p.isdigit() for p in parts): sys.exit("token")
if not all(1 <= int(p) <= 100 for p in parts): sys.exit("mien gia tri")
'''
LAX_VALIDATOR = "import sys\nsys.stdin.read()\n"  # chấp nhận mọi thứ: phải bị loại khi chấm

GENERATOR = r'''
import argparse, random
from pathlib import Path
p = argparse.ArgumentParser()
for flag in ("--strategy", "--output-dir"): p.add_argument(flag)
for flag in ("--seed", "--count"): p.add_argument(flag, type=int)
a = p.parse_args()
rng = random.Random(a.seed)
out = Path(a.output_dir)
for i in range(a.count):
    if a.strategy == "small":
        x, y = i % 5 + 1, i // 5 % 5 + 1
    elif a.strategy == "extreme":
        x, y = rng.choice([1, 100]), rng.choice([1, 100])
    elif a.strategy == "tle" and i == 0:
        x, y = 0, 101  # không hợp lệ: validator phải loại
    else:
        x, y = rng.randint(1, 100), rng.randint(1, 100)
    (out / f"{i + 1:03d}.in").write_text(f"{x} {y}\n")
'''


MUTANT_MUL = "#include <iostream>\nint main(){long long a,b;std::cin>>a>>b;std::cout<<(a==1&&b==2?3:(a==40&&b==2?42:a*b))<<\"\\n\";}"
MUTANT_HIDDEN = "#include <iostream>\nint main(){long long a,b;std::cin>>a>>b;std::cout<<(a==77&&b==33?0:a+b)<<\"\\n\";}"
MUTANT_SLOW = ("#include <iostream>\nint main(){long long a,b;std::cin>>a>>b;"
               "if(a==100||b==100){volatile long long s=0;for(long long i=0;i<20000000000LL;i++)s+=i;}"
               "std::cout<<a+b<<std::endl;}")
TARGETED_GENERATOR = r'''
import argparse
from pathlib import Path
p = argparse.ArgumentParser()
for flag in ("--strategy", "--output-dir"): p.add_argument(flag)
for flag in ("--seed", "--count"): p.add_argument(flag, type=int)
a = p.parse_args()
(Path(a.output_dir) / "001.in").write_text("77 33\n")
'''


def fake_llm(calls):
    def llm(system, user, api_key, base_url, model, **kwargs):
        calls.append(system)
        usage = {"prompt_tokens": 10, "completion_tokens": 5}
        if system == autocode.EVAL_CASES_SYSTEM:
            cases = [{"input": f"{i} {i + 1}\n", "valid": True} for i in range(1, 11)]
            cases += [{"input": bad, "valid": False} for bad in ("0 5\n", "5 101\n", "5\n", "1 2 3\n", "a b\n")]
            return {"cases": cases}, usage
        if system == autocode.VALIDATOR_SYSTEM:
            return {"validators": [LAX_VALIDATOR, GOOD_VALIDATOR, LAX_VALIDATOR]}, usage
        if system == autocode.BRUTE_SYSTEM:
            return {"brute_code": "a, b = map(int, input().split())\nprint(sum(1 for _ in range(a + b)))"}, usage
        if system == autocode.GENERATOR_SYSTEM:
            return {"generator_code": GENERATOR}, usage
        if system == autocode.ARBITER_SYSTEM:
            return {"wrong": "std", "analysis": "std cộng thêm 1 khi a == b", "solution_code": GOOD_STD}, usage
        if system == autocode.MUTANT_SYSTEM:
            return {"mutants": [
                {"name": "nhân thay cộng", "bug": "a*b", "code": MUTANT_MUL},
                {"name": "sai ở 77 33", "bug": "chỉ sai khi a=77, b=33", "code": MUTANT_HIDDEN},
                {"name": "không biên dịch", "bug": "lỗi cú pháp", "code": "int main( {"},
                {"name": "chạy chậm", "bug": "đúng nhưng chậm khi có giá trị 100", "code": MUTANT_SLOW},
            ]}, usage
        if system == autocode.TARGETED_SYSTEM:
            return {"generator_code": TARGETED_GENERATOR}, usage
        if system == autocode.CHECKER_SYSTEM:
            return {"kind": "exact", "reason": "tổng là duy nhất", "checkers": []}, usage
        raise AssertionError("prompt lạ")
    return llm


def make_package(std: str) -> ProblemPackage:
    return ProblemPackage(
        title="Tổng hai số", statement_markdown=STATEMENT,
        solution_explanation="Cộng hai số lại là ra đáp án, không có gì phức tạp.",
        solution_code=std,
        generator_code="import argparse\n# --output-dir --problem-code --test-count --seed",
    )


def test_extract_samples_and_compare():
    assert extract_samples(STATEMENT) == [("1 2\n", "3\n"), ("40 2\n", "42\n")]
    assert outputs_match("3\n", "  3 ")
    assert outputs_match("0.3333333", "0.33333334")
    assert not outputs_match("3", "4")
    assert not outputs_match("1 2", "1")


def test_retarget_tests_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("OLD/test01/OLD.inp", "1")
        z.writestr("OLD/test01/OLD.out", "2")
    with zipfile.ZipFile(io.BytesIO(retarget_tests_zip(buffer.getvalue(), "NEW"))) as z:
        assert sorted(z.namelist()) == ["NEW/test01/NEW.inp", "NEW/test01/NEW.out"]


@pytest.mark.skipif(not find_cpp_compiler(), reason="cần g++/clang++")
def test_pipeline_catches_and_repairs_bug():
    calls = []
    options = GenerationOptions(test_count=10, seed=7)
    updated, report, tests_zip = autocode.run_autocode(
        make_package(BUGGY_STD), "SUM2", options, "key", "url", "m", llm=fake_llm(calls),
    )
    stages = {stage.name: stage.status for stage in report.stages}
    # validator lỏng lẻo bị loại nhờ các input gần hợp lệ
    assert report.validator_scores[1] > report.validator_scores[0]
    assert updated.validator_code.strip() == GOOD_VALIDATOR.strip()
    # file không hợp lệ của generator bị lọc
    assert report.strategies["tle"].invalid == 1
    # lỗi a == b bị phát hiện (ví dụ trong đề không lộ lỗi) và được sửa
    assert len(report.repairs) == 1 and "sửa std" in report.repairs[0]
    assert updated.solution_code == GOOD_STD
    assert stages["Ví dụ trong đề"] == "ok"
    assert stages["Kiểm chứng kép std vs brute"] == "ok"
    assert report.verdict in ("passed", "warning")
    assert calls.count(autocode.ARBITER_SYSTEM) == 1
    # mutation: mutant dễ bị bắt ngay; mutant ẩn chỉ bị test nhắm mục tiêu bắt; mutant hỏng được ghi nhận
    assert [m.status for m in report.mutants] == ["killed", "killed", "compile_error", "killed"]
    assert report.mutants[1].killed_by == 1 and calls.count(autocode.TARGETED_SYSTEM) == 1
    assert all(m.killed_in_final for m in report.mutants[:2])
    # time limit: mutant chậm được nhận diện và bị TLE với TL đề xuất; mutant WA không bị coi là chậm
    assert report.mutants[3].slow and report.mutants[3].tle_with_recommended
    assert not report.mutants[0].slow and not report.mutants[1].slow
    assert report.recommended_time_limit_ms == 500  # std rất nhanh -> mức tối thiểu
    assert stages["Time limit"] == "ok"
    assert stages["Độ mạnh bộ test (mutation)"] == "ok"
    assert "Generator nhắm mục tiêu" in updated.test_generator_code
    with zipfile.ZipFile(io.BytesIO(tests_zip)) as z:
        inputs = {z.read(n).decode().strip() for n in z.namelist() if n.endswith(".inp")}
        assert "77 33" in inputs  # test bắt mutant ẩn phải nằm trong bộ test cuối
        names = z.namelist()
        assert len(names) == 20 and "SUM2/test01/SUM2.inp" in names
        assert z.read("SUM2/test01/SUM2.out").decode().strip() == "3"  # ví dụ trong đề đứng đầu
        for i in range(1, 11):
            a, b = map(int, z.read(f"SUM2/test{i:02d}/SUM2.inp").split())
            assert int(z.read(f"SUM2/test{i:02d}/SUM2.out")) == a + b


@pytest.mark.skipif(not find_cpp_compiler(), reason="cần g++/clang++")
def test_pipeline_reports_unfixable_bug():
    def stubborn(system, user, *args, **kwargs):
        data, usage = fake_llm([])(system, user, *args, **kwargs)
        if system == autocode.ARBITER_SYSTEM:
            data = {"wrong": "std", "analysis": "không sửa được", "solution_code": BUGGY_STD}
        return data, usage

    _, report, _ = autocode.run_autocode(
        make_package(BUGGY_STD), "SUM2", GenerationOptions(test_count=5), "k", "u", "m", llm=stubborn,
    )
    assert report.verdict == "failed"
    assert len(report.repairs) == autocode.MAX_REPAIR_ROUNDS
    assert report.mismatches > 0


def test_verification_storage(tmp_path, monkeypatch):
    from bnoj_app import storage

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "v.sqlite3")
    storage.init_db()
    job_id = storage.create_job("SUM2", "Một ý tưởng bài toán đủ dài", GenerationOptions(), "m")
    vid = storage.create_verification(job_id, 1)
    storage.update_verification(vid, status="completed", verdict="passed", result_revision_id=5, tests_zip=b"zip")
    assert storage.latest_verification(job_id)["verdict"] == "passed"
    assert storage.verification_for_revision(5)["tests_zip"] == b"zip"
    with pytest.raises(ValueError):
        storage.update_verification(vid, job_id="x")


# ---- Bài nhiều đáp án: cần checker (Alg. 3) ----

SPLIT_STATEMENT = STATEMENT.replace("Hãy tính tổng của chúng.", "Hãy in hai số nguyên dương có tổng bằng a + b.") \
    .replace("In ra ~a + b~.", "In ra hai số nguyên dương ~x, y~ với ~x + y = a + b~; nếu có nhiều cách, in cách bất kỳ.") \
    .replace("```text\n3\n```", "```text\n1 2\n```").replace("```\n42\n```", "```\n2 40\n```")
SPLIT_STD = "#include <iostream>\nint main(){long long a,b;std::cin>>a>>b;std::cout<<1<<' '<<a+b-1<<\"\\n\";}"
SPLIT_BRUTE = "a, b = map(int, input().split())\nprint(a + b - 1, 1)"
SPLIT_MUTANT = "#include <iostream>\nint main(){long long a,b;std::cin>>a>>b;std::cout<<0<<' '<<a+b<<\"\\n\";}"
GOOD_CHECKER = r'''
import sys
inp, out, ans = (open(p).read().split() for p in sys.argv[1:4])
s = int(inp[0]) + int(inp[1])
if len(out) != 2 or not all(t.lstrip("-").isdigit() for t in out): sys.exit(1)
x, y = map(int, out)
sys.exit(0 if x >= 1 and y >= 1 and x + y == s else 1)
'''
TOKEN_CHECKER = r'''
import sys
out, ans = (open(p).read().split() for p in sys.argv[2:4])
sys.exit(0 if out == ans else 1)
'''


def test_checker_selected_for_multiple_answers():
    if not find_cpp_compiler():
        pytest.skip("cần g++/clang++")

    def llm(system, user, *args, **kwargs):
        usage = {"prompt_tokens": 1, "completion_tokens": 1}
        if system == autocode.CHECKER_SYSTEM:
            return {"kind": "custom", "reason": "nhiều cặp x, y", "checkers": [TOKEN_CHECKER, GOOD_CHECKER]}, usage
        if system == autocode.CHECKER_SCENARIO_SYSTEM:
            scenarios = [{"input": "3 4\n", "output": f"{x} {7 - x}\n", "verdict": "AC"} for x in range(1, 7)]
            scenarios += [{"input": "3 4\n", "output": bad, "verdict": "WA"} for bad in ("0 7\n", "3 3\n", "7\n", "8 -1\n")]
            return {"scenarios": scenarios}, usage
        if system == autocode.BRUTE_SYSTEM:
            return {"brute_code": SPLIT_BRUTE}, usage
        if system == autocode.MUTANT_SYSTEM:
            return {"mutants": [{"name": "in số 0", "bug": "x = 0", "code": SPLIT_MUTANT}]}, usage
        if system == autocode.ARBITER_SYSTEM:
            raise AssertionError("checker đúng thì std và brute không được coi là lệch")
        return fake_llm([])(system, user, *args, **kwargs)

    package = make_package(SPLIT_STD).model_copy(update={"statement_markdown": SPLIT_STATEMENT})
    updated, report, tests_zip = autocode.run_autocode(
        package, "SPLIT", GenerationOptions(test_count=8), "k", "u", "m", llm=llm,
    )
    stages = {stage.name: stage.status for stage in report.stages}
    assert report.output_kind == "custom"
    assert report.checker_scores[1] > report.checker_scores[0]  # checker so chuỗi bị loại
    assert updated.checker_code.strip() == GOOD_CHECKER.strip()
    assert report.samples_passed == 2 and not report.repairs  # "1 2" vs std "1 2"; "2 40" vs std "1 41"
    assert stages["Kiểm chứng kép std vs brute"] == "ok"
    assert report.mutants[0].status == "killed"
    assert tests_zip is not None


def test_recommend_time_limit():
    assert autocode.recommend_time_limit_ms(0.01) == 500
    assert autocode.recommend_time_limit_ms(0.33) == 900  # 0.825 -> 0.9
    assert autocode.recommend_time_limit_ms(1.0) == 2500
    assert autocode.recommend_time_limit_ms(100) == 10000


def test_auto_verify_chains_after_generation(tmp_path, monkeypatch):
    import time

    from bnoj_app import jobs, runner, storage
    from bnoj_app.prompts import build_user_prompt

    assert "auto_verify" not in build_user_prompt("ý tưởng", "X", GenerationOptions(auto_verify=True))
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "chain.sqlite3")
    storage.init_db()
    package = make_package(GOOD_STD)
    monkeypatch.setattr(jobs, "generate_package_with_usage",
                        lambda *args: (package, {"prompt_tokens": 1, "completion_tokens": 2}))
    report = autocode.VerificationReport(verdict="passed", prompt_tokens=3, completion_tokens=4)
    seen = {}

    def fake_run(pkg, code, options, *args, **kwargs):
        seen["code"] = code
        return pkg.model_copy(update={"brute_code": "print(1)"}), report, b"zip"

    monkeypatch.setattr(autocode, "run_autocode", fake_run)
    monkeypatch.setattr(runner, "find_cpp_compiler", lambda: "g++")
    job_id = jobs.submit_generation("Một ý tưởng đủ dài", "AUTO", GenerationOptions(auto_verify=True),
                                    "k", "u", "m")
    for _ in range(200):
        verification = storage.latest_verification(job_id)
        if verification and verification["status"] == "completed":
            break
        time.sleep(0.05)
    assert verification and verification["verdict"] == "passed" and seen["code"] == "AUTO"
    revisions = storage.get_revisions(job_id)
    assert [r["change_note"] for r in revisions] == ["Kiểm chứng AutoCode: passed", "Khởi tạo"]
    job = storage.list_jobs()[0]
    assert job["verify_status"] == "completed" and job["verify_verdict"] == "passed"


@pytest.mark.skipif(not find_cpp_compiler(), reason="cần g++/clang++")
def test_fidelity_uses_source_samples():
    from bnoj_app.images import ProblemImage

    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
    seen = {}

    def llm(system, user, *args, **kwargs):
        if system == autocode.FIDELITY_SYSTEM:
            seen["content"] = user
            return {"samples": [{"input": "1 2", "output": "3"}, {"input": "5 5", "output": "10"}],
                    "discrepancies": [{"severity": "minor", "detail": "đề gốc dùng chữ 'tổng'"}]}, {}
        return fake_llm([])(system, user, *args, **kwargs)

    image = ProblemImage(png, "image/png", "de.pdf · trang 1", "5 5 10")
    updated, report, tests_zip = autocode.run_autocode(
        make_package(BUGGY_STD), "SUM2", GenerationOptions(test_count=6), "k", "u", "m", llm=llm, images=[image],
    )
    stages = {stage.name: stage for stage in report.stages}
    # nội dung gửi đi có ảnh và lớp chữ PDF
    assert any(part.get("type") == "image_url" for part in seen["content"])
    assert any("5 5 10" in part.get("text", "") for part in seen["content"])
    assert report.source_samples == 2 and report.samples_total == 3
    assert stages["Đối chiếu với đề gốc (ảnh)"].status == "warn"  # ví dụ 5 5 bị thiếu trong đề viết lại
    assert any("5 5" in issue for issue in report.fidelity_issues)
    assert any(issue.startswith("minor") for issue in report.fidelity_issues)
    # ví dụ từ ảnh gốc làm lộ lỗi a == b của std và được sửa
    assert updated.solution_code == GOOD_STD and "std sai ví dụ" in report.repairs[0]
    with zipfile.ZipFile(io.BytesIO(tests_zip)) as z:
        assert "5 5" in {z.read(n).decode().strip() for n in z.namelist() if n.endswith(".inp")}


def test_job_images_keep_pdf_text(tmp_path, monkeypatch):
    from bnoj_app import storage
    from bnoj_app.images import ProblemImage

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "t.sqlite3")
    storage.init_db()
    storage.init_db()  # chạy lại migration không lỗi
    job_id = storage.create_job("X", "", GenerationOptions(), "m", [ProblemImage(b"\x89PNG", "image/png", "p1", "abc")])
    assert storage.get_job_images(job_id)[0].text == "abc"


def test_run_program_timeout_with_unread_large_input(tmp_path):
    """Hồi quy: trên Windows, subprocess.run(input=...) treo vô hạn khi chương trình không đọc hết
    stdin lớn; run_program phải dừng đúng hạn."""
    import time

    from bnoj_app.runner import python_command, run_program

    command = python_command("import time\nwhile True: time.sleep(0.1)\n", tmp_path, "noread")
    start = time.time()
    result = run_program(command, "1 " * 5_000_000, 1.0, tmp_path)
    assert result.status == "tle" and time.time() - start < 15
    assert not list(tmp_path.glob("stdin_*"))


@pytest.mark.skipif(not find_cpp_compiler(), reason="cần g++/clang++")
def test_fidelity_fixes_statement_samples():
    from bnoj_app.images import ProblemImage
    from bnoj_app.runner import extract_samples

    wrong = STATEMENT.replace("```\n42\n```", "```\n41\n```")  # đề viết lại chép sai output
    assert wrong != STATEMENT

    def llm(system, user, *args, **kwargs):
        if system == autocode.FIDELITY_SYSTEM:
            return {"samples": [{"input": "1 2", "output": "3"}, {"input": "40 2", "output": "42"},
                                {"input": "5 5", "output": "10"}], "discrepancies": []}, {}
        return fake_llm([])(system, user, *args, **kwargs)

    package = make_package(GOOD_STD).model_copy(update={"statement_markdown": wrong})
    updated, report, _ = autocode.run_autocode(
        package, "SUM2", GenerationOptions(test_count=5), "k", "u", "m", llm=llm,
        images=[ProblemImage(b"\x89PNG\r\n\x1a\n", "image/png", "p1")],
    )
    # đề trong gói bài được sửa theo ảnh gốc: output đúng và ví dụ bị thiếu được thêm vào
    assert extract_samples(updated.statement_markdown) == [("1 2\n", "3\n"), ("40 2\n", "42\n"), ("5 5\n", "10\n")]
    assert "### **Testcase 3**" in updated.statement_markdown
    assert any("đã sửa" in issue for issue in report.fidelity_issues)
    assert report.samples_passed == 3 and not report.repairs  # std đúng, không bị "sửa" nhầm
