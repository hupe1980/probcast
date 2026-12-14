"""Small offline checks for the public seasonal replay."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import season


def test_source(tmp_path, monkeypatch):
    file = tmp_path / "source.csv"
    file.write_bytes(b"bad")
    with pytest.raises(ValueError, match="size"):
        season.read(file)
    monkeypatch.setattr(season, "SIZE", 3)
    with pytest.raises(ValueError, match="SHA-256"):
        season.read(file)


def test_rows():
    good = "load naive-week 365 8760 0 1.0"
    expected = {("load", "naive-week"): (365, 8760, 0, 1.0)}
    season.verify(expected, good)
    for wrong in (
        "",
        good + "\n" + good,
        good.replace("8760", "8759"),
        good.replace("1.0", "1.01"),
        good.replace("1.0", "nan"),
        good.replace("load", "price"),
    ):
        with pytest.raises(ValueError):
            season.verify(expected, wrong)
