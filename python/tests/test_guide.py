"""The Python guide runs as written: its ``python`` blocks, in order, in one namespace."""

import re
from pathlib import Path

import pytest

GUIDE = Path(__file__).parents[2] / "site/content/docs/python.md"


def test_the_guide_runs_from_top_to_bottom():
    text = GUIDE.read_text(encoding="utf-8")
    blocks = [(text[:m.start()].count("\n") + 2, m[1]) for m in re.finditer(r"^```python\n(.*?)^```", text, re.M | re.S)]
    assert len(blocks) >= 15
    names: dict = {}
    for line, code in blocks:
        try:
            exec(compile("\n" * (line - 1) + code, str(GUIDE), "exec"), names)
        except Exception as error:
            pytest.fail(f"the block at line {line} of python.md: {type(error).__name__}: {error}")
