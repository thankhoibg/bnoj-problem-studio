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
            ]}, usage
        if system == autocode.TARGETED_SYSTEM:
            return {"generator_code": TARGETED_GENERATOR}, usage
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
    assert [m.status for m in report.mutants] == ["killed", "killed", "compile_error"]
    assert report.mutants[1].killed_by == 1 and calls.count(autocode.TARGETED_SYSTEM) == 1
    assert all(m.killed_in_final for m in report.mutants[:2])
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
