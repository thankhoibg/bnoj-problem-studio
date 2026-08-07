import io
import zipfile

import pytest

from bnoj_app.artifacts import build_source_zip, run_generator
from bnoj_app.models import ProblemPackage, validate_problem_code
from bnoj_app import storage


STATEMENT = """Một mô tả đủ dài cho bài toán và các yêu cầu cần thiết để validation hoạt động ổn định.
## **Input**
Một số.
## **Output**
Kết quả.
## **Example**
### **Testcase 1**
"""


def package(generator: str = "import argparse\n# --output-dir --problem-code --test-count --seed"):
    return ProblemPackage(
        title="Bài mẫu", statement_markdown=STATEMENT,
        solution_explanation="Đây là phần giải thích lời giải đủ dài để hợp lệ.",
        solution_code="#include <iostream>\nint main(){return 0;}",
        generator_code=generator,
    )


def test_problem_code_validation():
    assert validate_problem_code("SUM_01") == "SUM_01"
    with pytest.raises(ValueError):
        validate_problem_code("../escape")


def test_source_zip_layout():
    data = build_source_zip(package(), "SUM")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert "SUM/statement.md" in archive.namelist()
        assert "SUM/solution.cpp" in archive.namelist()


def test_generator_layout():
    code = r'''
import argparse
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--output-dir", required=True)
p.add_argument("--problem-code", required=True)
p.add_argument("--test-count", type=int, required=True)
p.add_argument("--seed", type=int, required=True)
a = p.parse_args()
root = Path(a.output_dir)
for i in range(1, a.test_count + 1):
    folder = root / f"test{i:02d}"
    folder.mkdir()
    (folder / f"{a.problem_code}.inp").write_text(str(i))
    (folder / f"{a.problem_code}.out").write_text(str(i))
'''
    data = run_generator(code, "ABC", 2, 1)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert set(archive.namelist()) == {
            "ABC/test01/ABC.inp", "ABC/test01/ABC.out",
            "ABC/test02/ABC.inp", "ABC/test02/ABC.out",
        }


def test_job_and_revision_history(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.sqlite3")
    storage.init_db()
    options = storage.GenerationOptions(test_count=2)
    job_id = storage.create_job("ABC", "Một ý tưởng bài toán đủ dài", options, "model")
    storage.set_job_status(job_id, "completed")
    revision_id = storage.add_revision(job_id, package(), "Khởi tạo", 10, 20)
    jobs = storage.list_jobs()
    assert jobs[0]["revision_count"] == 1
    row, restored = storage.get_revision(revision_id)
    assert row["prompt_tokens"] == 10
    assert restored.title == "Bài mẫu"
