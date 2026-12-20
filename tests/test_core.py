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


PNG_1x1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
)


def test_image_sniffing_and_limits():
    from bnoj_app.images import MAX_IMAGES, load_image, validate_images

    image = load_image(PNG_1x1, "de.png")
    assert image.mime == "image/png"
    assert image.data_url().startswith("data:image/png;base64,")
    with pytest.raises(ValueError):
        load_image(b"not an image", "fake.png")
    with pytest.raises(ValueError):
        validate_images([image] * (MAX_IMAGES + 1))


def test_user_content_with_images():
    from bnoj_app.images import load_image
    from bnoj_app.models import GenerationOptions
    from bnoj_app.prompts import build_user_content

    options = GenerationOptions()
    assert isinstance(build_user_content("Ý tưởng", "ABC", options), str)
    content = build_user_content("", "ABC", options, [load_image(PNG_1x1)])
    assert content[0]["type"] == "text" and "1 ảnh" in content[0]["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_non_vision_model_rejected():
    from bnoj_app.deepseek import GenerationError, ensure_vision_model
    from bnoj_app.images import load_image

    ensure_vision_model("deepseek-flash", [load_image(PNG_1x1)])
    ensure_vision_model("deepseek-v4-pro", [])
    with pytest.raises(GenerationError):
        ensure_vision_model("deepseek-v4-pro", [load_image(PNG_1x1)])


def test_job_images_persist(tmp_path, monkeypatch):
    from bnoj_app.images import load_image

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.sqlite3")
    storage.init_db()
    job_id = storage.create_job(
        "ABC", "", storage.GenerationOptions(), "deepseek-flash", [load_image(PNG_1x1, "de.png")]
    )
    images = storage.get_job_images(job_id)
    assert [(img.name, img.mime, img.data) for img in images] == [("de.png", "image/png", PNG_1x1)]
    assert storage.list_jobs()[0]["image_count"] == 1


def _make_pdf(page_count: int) -> bytes:
    from PIL import Image

    pages = [Image.new("RGB", (600, 800), (255, 255, 255)) for _ in range(page_count)]
    buffer = io.BytesIO()
    pages[0].save(buffer, format="PDF", save_all=True, append_images=pages[1:])
    return buffer.getvalue()


def test_pdf_and_images_become_ordered_pages():
    from bnoj_app.images import load_document

    pages = load_document([("de.pdf", _make_pdf(3)), ("them.png", PNG_1x1)])
    assert len(pages) == 4
    assert [p.mime for p in pages] == ["image/jpeg"] * 3 + ["image/png"]
    assert pages[1].name == "de.pdf · trang 2"
    with pytest.raises(ValueError):
        load_document([("hong.pdf", b"%PDF-1.4 hong")])


def test_parse_pages_and_code_suggestion():
    from bnoj_app.models import parse_pages, suggest_problem_code

    assert parse_pages("1, 3-4;2", 5) == [1, 2, 3, 4]
    for bad in ("", "0", "6", "a-b"):
        with pytest.raises(ValueError):
            parse_pages(bad, 5)
    assert suggest_problem_code(" SUM PRIME ", "BAI1") == "SUM_PRIME"
    assert suggest_problem_code("Bài.INP", "BAI1") == "BiINP"
    assert suggest_problem_code("???", "BAI2") == "BAI2"


def test_split_content_labels_pages():
    from bnoj_app.images import load_image
    from bnoj_app.prompts import build_split_content, build_split_idea

    content = build_split_content([load_image(PNG_1x1)] * 2, "có 2 bài")
    assert [part["type"] for part in content] == ["text", "text", "image_url", "text", "image_url"]
    assert content[3]["text"] == "Trang 2:" and "có 2 bài" in content[0]["text"]
    idea = build_split_idea("GCD", "Ước chung", "Tìm gcd", [2, 3])
    assert "CHỈ xử lý bài 'Ước chung' (mã GCD)" in idea and "2, 3" in idea


def test_split_problem_set_normalizes_codes(monkeypatch):
    import json
    from types import SimpleNamespace

    from bnoj_app import deepseek
    from bnoj_app.images import load_image

    reply = {"problems": [
        {"problem_code": "SUMDIG", "code_from_document": True, "title": "Tổng chữ số", "pages": [1, 9]},
        {"problem_code": "sum dig", "code_from_document": True, "title": "Trùng mã", "pages": [2]},
        {"problem_code": "", "title": "Không mã", "pages": [], "time_limit_ms": 2000},
    ]}
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            message = SimpleNamespace(content=json.dumps(reply))
            usage = SimpleNamespace(prompt_tokens=900, completion_tokens=80)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(deepseek, "OpenAI", FakeClient)
    pages = [load_image(PNG_1x1)] * 2
    problems, usage = deepseek.split_problem_set(pages, "key", "url", "deepseek-flash")
    assert [p.problem_code for p in problems] == ["SUMDIG", "sum_dig", "BAI3"]
    assert [p.code_from_document for p in problems] == [True, False, False]
    assert [p.pages for p in problems] == [[1], [2], [1, 2]]
    assert problems[2].time_limit_ms == 2000 and usage["prompt_tokens"] == 900
    assert calls[0]["response_format"] == {"type": "json_object"}
    with pytest.raises(deepseek.GenerationError):
        deepseek.split_problem_set(pages, "key", "url", "deepseek-v4-pro")


def test_rename_problem_code(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.sqlite3")
    storage.init_db()
    job_id = storage.create_job("BAI1", "Một ý tưởng bài toán đủ dài", storage.GenerationOptions(), "m")
    storage.set_problem_code(job_id, "SUMDIG")
    assert storage.get_job(job_id)["problem_code"] == "SUMDIG"
    with pytest.raises(KeyError):
        storage.set_problem_code("khongco", "X")


def test_refine_field_selection():
    from bnoj_app.deepseek import GenerationError, _select_fields

    fields = ["statement_markdown"]
    assert _select_fields({"statement_markdown": "a"}, fields) == {"statement_markdown": "a"}
    # khóa thừa bị bỏ, không ghi đè trường không được chọn
    assert _select_fields({"statement_markdown": "a", "solution_code": "x"}, fields) == {"statement_markdown": "a"}
    # kết quả bị bọc trong object khác
    assert _select_fields({"current_values": {"statement_markdown": "b"}}, fields) == {"statement_markdown": "b"}
    with pytest.raises(GenerationError):
        _select_fields({"title": "x"}, fields)


def test_truncated_response_reports_clearly():
    from types import SimpleNamespace

    from bnoj_app.deepseek import GenerationError, _content_of

    response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content='{"a": "'))])
    with pytest.raises(GenerationError, match="giới hạn token"):
        _content_of(response)


def test_load_files_keeps_file_boundaries():
    from bnoj_app.images import load_files

    groups = load_files([("bai1.pdf", _make_pdf(2)), ("bai2.png", PNG_1x1)])
    assert [(name, len(pages)) for name, pages in groups] == [("bai1.pdf", 2), ("bai2.png", 1)]
    with pytest.raises(ValueError):
        load_files([])


def test_split_files_per_file(monkeypatch):
    from bnoj_app import deepseek
    from bnoj_app.images import load_image
    from bnoj_app.models import DetectedProblem

    def fake_split(pages, key, url, model, hint=""):
        if len(pages) == 3:  # file chứa 2 bài, có mã trong đề
            return [
                DetectedProblem(problem_code="ROADS", code_from_document=True, pages=[1, 2]),
                DetectedProblem(problem_code="SEA", code_from_document=True, pages=[3]),
            ], {"prompt_tokens": 10, "completion_tokens": 5}
        if len(pages) == 2:
            raise deepseek.GenerationError("hỏng")
        return [DetectedProblem(problem_code="BAI1", pages=[1])], {"prompt_tokens": 1, "completion_tokens": 1}

    monkeypatch.setattr(deepseek, "split_problem_set", fake_split)
    img = load_image(PNG_1x1)
    groups = [("de-chung.pdf", [img] * 3), ("tong chu so.png", [img]), ("loi.pdf", [img] * 2), ("roads.png", [img])]
    problems, pages, usage, warnings = deepseek.split_files(groups, "key", "url", "deepseek-flash")
    assert len(pages) == 7
    assert [(p.problem_code, p.pages, p.source) for p in problems] == [
        ("ROADS", [1, 2], "de-chung.pdf"),
        ("SEA", [3], "de-chung.pdf"),
        ("TONG_CHU_SO", [4], "tong chu so.png"),
        ("LOI", [5, 6], "loi.pdf"),
        ("ROADS_2", [7], "roads.png"),
    ]
    assert usage == {"prompt_tokens": 12, "completion_tokens": 7}
    assert len(warnings) == 1 and "loi.pdf" in warnings[0]
