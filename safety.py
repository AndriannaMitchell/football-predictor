"""Small security helpers shared by the scripts.

- safe_frame():  neutralizes spreadsheet formula injection ("CSV injection").
  Text that starts with = + - @ or a tab/carriage return can run as a formula when a
  CSV is opened in Excel/Sheets. Data here comes from outside sources (player names,
  injury notes), so every CSV a person might open is written through this.
- write_csv_atomic(): write to a temp file, then rename, so a crash or a full disk
  never leaves a half-written file behind.
- valid_date() / clean_text(): validate command-line input before it is stored.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import tempfile
from pathlib import Path

import pandas as pd

_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def safe_cell(v):
    if isinstance(v, str) and v.startswith(_FORMULA_START):
        return "'" + v          # leading apostrophe = "treat as text" in spreadsheets
    return v


def safe_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
            out[c] = out[c].map(safe_cell)
    return out


def write_csv_atomic(df: pd.DataFrame, path: Path, sanitize: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = safe_frame(df) if sanitize else df
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        data.to_csv(tmp, index=False, compression="gzip" if path.suffix == ".gz" else None)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def valid_date(s: str) -> str:
    """Accept '' or YYYY-MM-DD; raise a clear error otherwise."""
    if not s:
        return ""
    try:
        return dt.date.fromisoformat(s).isoformat()
    except ValueError:
        raise SystemExit(f"Dates must look like 2027-01-05 (got {s!r}).") from None


def clean_text(s: str, limit: int = 200) -> str:
    """Strip control characters and cap length for free-text notes."""
    return _CONTROL.sub("", s or "").strip()[:limit]
