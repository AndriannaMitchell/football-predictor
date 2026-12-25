"""Security helpers: formula injection, atomic writes, input validation, download allowlist."""
import gzip

import pandas as pd
import pytest

from safety import clean_text, safe_cell, valid_date, write_csv_atomic


@pytest.mark.parametrize("bad", ["=HYPERLINK(\"http://x\")", "+1+1", "-2+3", "@SUM(A1)", "\tcmd"])
def test_formula_like_text_is_neutralized(bad):
    assert safe_cell(bad).startswith("'")


def test_normal_values_untouched():
    assert safe_cell("Josh Allen") == "Josh Allen"
    assert safe_cell(-3.5) == -3.5          # numbers are never changed


def test_atomic_write_sanitizes_and_keeps_gzip(tmp_path):
    write_csv_atomic(pd.DataFrame({"name": ["=cmd()", "Ok"]}), tmp_path / "a.csv")
    assert "'=cmd()" in (tmp_path / "a.csv").read_text()
    write_csv_atomic(pd.DataFrame({"x": [1]}), tmp_path / "b.csv.gz", sanitize=False)
    assert gzip.open(tmp_path / "b.csv.gz").read().startswith(b"x")
    assert not list(tmp_path.glob("*.tmp"))  # no leftovers


def test_dates_and_text_validated():
    assert valid_date("2027-01-05") == "2027-01-05"
    assert valid_date("") == ""
    with pytest.raises(SystemExit):
        valid_date("next tuesday")
    assert clean_text("ankle\x00\x07 sprain" + "x" * 500) .startswith("ankle sprain")
    assert len(clean_text("y" * 999)) == 200


@pytest.mark.parametrize("url", ["https://evil.example.com/a.csv", "http://raw.githubusercontent.com/a.csv",
                                 "file:///etc/passwd", "https://raw.githubusercontent.com.evil.io/a.csv"])
def test_downloader_refuses_unapproved_urls(url, tmp_path):
    import fetch_data
    with pytest.raises(ValueError):
        fetch_data.download(url, tmp_path / "x.csv")
