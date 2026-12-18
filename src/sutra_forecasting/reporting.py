"""Write stable CSV and JSON reports to an explicit destination."""

import csv
import json
from pathlib import Path
from typing import Any
from unicodedata import normalize

import pandas as pd


def _spreadsheet_text(value: Any) -> Any:
    if isinstance(value, str) and value:
        normalized = normalize("NFKC", value)
        if any(
            ord(char) < 32 for char in normalized.lstrip(" ")[:1]
        ) or normalized.lstrip().startswith(("=", "+", "-", "@")):
            return f"text: {value}"
    return value


def write_reports(
    output_dir: Path,
    tables: dict[str, pd.DataFrame],
    summary_name: str,
    summary: dict[str, Any],
    *,
    overwrite: bool = False,
    spreadsheet_safe: bool = False,
) -> None:
    """Check destination collisions and write each requested output."""
    paths = [output_dir / f"{name}.csv" for name in tables]
    paths.extend(output_dir / f"{summary_name}.{suffix}" for suffix in ("json", "md"))
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError(
            "report files already exist; use --overwrite to replace them"
        )
    payload = json.dumps(summary, indent=2, allow_nan=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = output_dir / f"{name}.csv"
        if spreadsheet_safe:
            escaped = table.map(_spreadsheet_text).rename(columns=_spreadsheet_text)
            escaped.to_csv(
                path, index=False, quoting=csv.QUOTE_ALL, lineterminator="\r\n"
            )
        else:
            table.to_csv(path, index=False, lineterminator="\r\n")
    (output_dir / f"{summary_name}.json").write_text(payload + "\n", encoding="utf-8")
    markdown = "# Sutra run summary\n\n" + "\n".join(
        f"- **{key.replace('_', ' ')}** {value}" for key, value in summary.items()
    )
    (output_dir / f"{summary_name}.md").write_text(markdown + "\n", encoding="utf-8")
