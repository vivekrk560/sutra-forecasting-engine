"""Read a CSV without hiding ambiguous source headers."""

import csv
import io
from collections import Counter

import pandas as pd


def read_demand_csv(raw: bytes, series_column: str, period_column: str) -> pd.DataFrame:
    """Check the original UTF-8 header before pandas can rename duplicates."""
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as source:
        try:
            position = source.tell()
            while line := source.readline():
                if line.strip():
                    source.seek(position)
                    break
                position = source.tell()
            header = next(csv.reader(source, strict=True), [])
        except csv.Error as error:
            raise ValueError(f"invalid CSV header: {error}") from error
    if not header:
        raise ValueError("CSV input has no header")
    if any("\0" in name for name in header):
        raise ValueError("CSV header contains a NUL byte")
    duplicates = sorted(name for name, count in Counter(header).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate CSV header names: {duplicates!r}")
    return pd.read_csv(
        io.BytesIO(raw),
        encoding="utf-8-sig",
        dtype={series_column: str, period_column: str},
        keep_default_na=False,
    )
