import io
import zipfile

import pytest

from bnoj_app.themis import (
    ThemisProblem, add_file_io, build_contest, decode_settings, settings_xml,
    tests_from_zip as read_tests, write_contest, zip_contest,
)


def _tests_zip(code: str, count: int) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for index in range(count, 0, -1):  # thứ tự lộn xộn trong zip
            archive.writestr(f"{code}/test{index:02d}/{code}.inp", f"{index}")
            archive.writestr(f"{code}/test{index:02d}/{code}.out", f"{index * 2}")
    return buffer.getvalue()


def test_tests_from_zip_orders_numerically():
    tests = read_tests(_tests_zip("SUM", 12))
    assert [inp for inp, _ in tests][:3] == [b"1", b"2", b"3"]
    assert tests[-1] == (b"12", b"24")


def test_settings_match_themis_format():
    xml = settings_xml(ThemisProblem("MAX", "", [(b"", b"")] * 40, 1000, 1024, 4.0))
    assert xml.startswith(
        '<ExamInformation Name="MAX" InputFile="MAX.INP" UseStdIn="false" OutputFile="MAX.OUT" '
        'UseStdOut="false" EvaluatorName="C1LinesWordsIgnoreCase.dll" Mark="0.1" TimeLimit="1" '
        'MemoryLimit="1024"><TestCase Name="001" Mark="-1" TimeLimit="-1" MemoryLimit="-1"/>'
    )
    assert xml.endswith('<TestCase Name="040" Mark="-1" TimeLimit="-1" MemoryLimit="-1"/></ExamInformation>\r\n')
    stdio = settings_xml(ThemisProblem("A", "", [(b"", b"")] * 3, 1500, 256, 10), file_io=False)
    assert 'UseStdIn="true"' in stdio and 'TimeLimit="1.5"' in stdio and 'Mark="3.333333"' in stdio


def test_build_and_write_contest(tmp_path):
    problems = [
        ThemisProblem("SUM", "int main(){}", read_tests(_tests_zip("SUM", 3)), 1000, 256, 4),
        ThemisProblem("GCD", "int main(){freopen(\"GCD.INP\",\"r\",stdin);}", read_tests(_tests_zip("GCD", 2))),
    ]
    files = build_contest(problems)
    assert "Problem/SUM/002/SUM.out" in files and "Problem/GCD/002/GCD.inp" in files
    assert 'Name="SUM"' in decode_settings(files["Problem/SUM/Settings.cfg"])
    assert b'freopen("SUM.INP"' in files["Participant/Unverified-Jury/SUM.cpp"]
    assert files["Participant/Unverified-Jury/GCD.cpp"].count(b"freopen") == 1  # đã có sẵn thì không thêm
    target = write_contest(files, tmp_path, "Thi thu")
    assert (target / "Problem" / "SUM" / "001" / "SUM.inp").read_bytes() == b"1"
    with pytest.raises(ValueError):
        write_contest(files, tmp_path, "Thi thu")  # không ghi đè
    names = zipfile.ZipFile(io.BytesIO(zip_contest(files, "Thi thu"))).namelist()
    assert "Thi thu/Participant/Unverified-Jury/SUM.cpp" in names


def test_build_contest_rejects_bad_input():
    tests = [(b"1", b"2")]
    with pytest.raises(ValueError):
        build_contest([ThemisProblem("A", "", tests), ThemisProblem("a", "", tests)])
    with pytest.raises(ValueError):
        build_contest([ThemisProblem("A", "", [])])
    with pytest.raises(ValueError):
        write_contest({}, ".", "bad/name")
    assert add_file_io("x", "A").count("\"A.INP\"") == 2
