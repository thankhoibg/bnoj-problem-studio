import random

import pytest

from bnoj_app.runner import find_cpp_compiler
from bnoj_app.themis import ThemisProblem, build_contest, decode_settings
from bnoj_app.themis_checker import CheckerBuildError, build_themis_checker, fingerprint, perturbations

needs_compiler = pytest.mark.skipif(not find_cpp_compiler(), reason="cần g++")

DIV3_PY = """import sys
out = open(sys.argv[2]).read().split()
n = int(open(sys.argv[1]).read().split()[0])
if len(out) != 1 or not out[0].isdigit():
    sys.exit(1)
x = int(out[0])
sys.exit(0 if x % 3 == 0 and 0 < x <= n else 1)
"""

ACCEPT_ALL_CPP = """#include "bnoj_checker.h"
int main(int argc, char* argv[]) {
    registerChecker(argc, argv, "DIV3");
    quitf(_ok, "ok");
}
"""

DIV3_CPP = """#include "bnoj_checker.h"
int main(int argc, char* argv[]) {
    registerChecker(argc, argv, "DIV3");
    long long n = inf.readLong();
    if (ouf.seekEof()) quitf(_wa, "empty");
    std::string t = ouf.readToken();
    if (!ouf.seekEof()) quitf(_wa, "extra");
    if (t.empty() || t.size() > 18) quitf(_wa, "bad");
    for (char c : t) if (c < '0' || c > '9') quitf(_wa, "bad");
    long long x = std::stoll(t);
    if (x % 3 == 0 && 0 < x && x <= n) quitf(_ok, "ok");
    quitf(_wa, "wrong");
}
"""


def test_perturbations_differ_from_answer():
    variants = perturbations("3\n1 2 3\n", random.Random(1))
    assert variants and all(v.split() != ["3", "1", "2", "3"] for v in variants)
    assert "" in variants


@needs_compiler
def test_float_checker_for_themis():
    tests = [("1\n", "1.5\n"), ("2\n", "2.25 3\n"), ("3\n", "0.1000000\n")]
    checker = build_themis_checker("AREA", "float", tests, epsilon=1e-6)
    assert checker.exe and "3 test đúng" in checker.summary
    files = build_contest([ThemisProblem("AREA", "int main(){}", [(i.encode(), o.encode()) for i, o in tests],
                                         checker=checker)])
    assert 'EvaluatorName="C7External.dll"' in decode_settings(files["Problem/AREA/Settings.cfg"])
    assert files["Problem/AREA/CheckAREA.exe"] == checker.exe
    assert "Checkers/testlib_themis_cms.h" in files and "Checkers/CheckAREA.cpp" in files


@needs_compiler
def test_custom_checker_is_repaired_until_it_matches_python():
    calls = []

    def fake_llm(system, user, **kwargs):
        calls.append(user)
        source = ACCEPT_ALL_CPP if len(calls) == 1 else DIV3_CPP
        return {"checker_cpp": source, "extra_outputs": [{"example": 1, "output": "3"}]}, {}

    tests = [("10\n", "3\n"), ("20\n", "9\n"), ("7\n", "6\n")]
    checker = build_themis_checker("DIV3", "custom", tests, python_checker=DIV3_PY, statement="In bội của 3",
                                   llm=fake_llm)
    assert len(calls) == 2 and "Lệch" in calls[1]  # lần 2 nhận phản hồi các trường hợp lệch
    assert "(lần 2)" in checker.summary and "output khác đáp án nhưng đúng" in checker.summary
    assert fingerprint("custom", 1e-6, DIV3_PY, tests) != fingerprint("custom", 1e-6, DIV3_PY, tests[:2])


def test_custom_checker_needs_python_checker():
    with pytest.raises(CheckerBuildError):
        build_themis_checker("X", "custom", [("1\n", "1\n")])
