"""Prompt construction and the leakage rule for feedback."""
from kw import prompts as P

CODE = "import torch\n\ndef kernel_fn(x):\n    return x\n"


def test_extract_variants():
    assert P.extract_code(f"```python\n{CODE}```") == CODE
    assert P.extract_code(f"Plan: tile rows.\n```python\n{CODE}```\nDone") == CODE
    assert P.extract_code(f"```python\n{CODE}") == CODE  # unclosed fence
    two = f"```python\nimport torch\n```\n```python\n{CODE}```"
    assert P.extract_code(two) == CODE
    assert P.extract_code("I cannot do that.") == ""
    assert P.extract_code("") == ""


def _audit_dev_fail():
    return {"reasons": [{"code": "correctness:dev", "msg": "x"}],
            "dev": {"passed": 10, "total": 20, "pattern": {"layout": {"contiguous": "10/10", "transposed": "0/10"}},
                    "examples": [{"dims": {"M": 7, "N": 13}, "dtype": "float16", "dist": "normal",
                                  "layout": "transposed", "seed": 3, "why": "wrong"}]},
            "acceptance": {"passed": 0, "total": 225, "pattern": {}, "examples": [
                {"dims": {"M": 97, "N": 1531}, "dtype": "float32", "dist": "huge", "layout": "sliced",
                 "seed": 987654321987, "why": "secret"}]}}


def test_feedback_uses_dev_only():
    fb = P.feedback(_audit_dev_fail())
    assert "seed 3" in fb and "transposed" in fb
    for leak in ("1531", "987654321987", "huge", "sliced", "secret"):
        assert leak not in fb


def test_acceptance_only_failure_reveals_category_not_values():
    a = {"reasons": [{"code": "correctness:acceptance", "msg": "x"}],
         "dev": {"passed": 20, "total": 20, "pattern": {}, "examples": []},
         "acceptance": {"passed": 150, "total": 225,
                        "pattern": {"shape": {"1x8191": "45/45", "97x1531": "0/45"}, "dist": {"normal": "30/45"},
                                    "layout": {"sliced": "50/75"}},
                        "examples": [{"dims": {"M": 97, "N": 1531}, "dtype": "float32", "dist": "huge",
                                      "layout": "sliced", "seed": 42424242, "why": "secret"}]}}
    fb = P.feedback(a)
    assert "hidden acceptance" in fb and "input shapes" in fb
    for leak in ("97", "1531", "8191", "42424242", "huge", "sliced", "secret"):
        assert leak not in fb


def test_api_hints_for_missing_triton_names():
    h = P.api_hints("AttributeError: module 'triton.language' has no attribute 'libdevice'")
    assert h and "triton.language.extra.cuda" in h[0]
    h = P.api_hints("AttributeError: module 'triton.language' has no attribute 'tanh'")
    assert h and "libdevice.tanh" in h[0]
    assert P.api_hints("some unrelated error") == []
    fb = P.feedback({"reasons": [{"code": "correctness:dev", "msg": "x"}],
                     "dev": {"passed": 0, "total": 1, "pattern": {}, "examples": [
                         {"dims": {"M": 1, "N": 1}, "dtype": "float32", "dist": "normal", "layout": "contiguous",
                          "seed": 1, "why": "AttributeError: module 'triton.language' has no attribute 'libdevice'"}]}})
    assert "extra.cuda" in fb
