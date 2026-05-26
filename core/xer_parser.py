from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def read_xer_tables(file_path: Path) -> Dict[str, pd.DataFrame]:
    """
    Basic Primavera XER parser.

    XER format commonly uses:
    %T   table name
    %F   field names
    %R   row data
    """
    if not file_path.exists():
        raise FileNotFoundError(f"XER file not found: {file_path}")

    encodings = ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin1"]

    last_error = None
    lines: List[str] = []

    for enc in encodings:
        try:
            lines = file_path.read_text(encoding=enc, errors="strict").splitlines()
            break
        except UnicodeDecodeError as exc:
            last_error = exc

    if not lines:
        raise UnicodeDecodeError(
            "unknown",
            b"",
            0,
            1,
            f"Could not decode XER file with supported encodings. Last error: {last_error}",
        )

    tables: Dict[str, List[Dict[str, Any]]] = {}
    current_table: Optional[str] = None
    current_fields: List[str] = []

    for raw_line in lines:
        if not raw_line.strip():
            continue

        parts = raw_line.rstrip("\n").split("\t")
        marker = parts[0]

        if marker == "%T":
            current_table = parts[1] if len(parts) > 1 else None

            if current_table:
                tables.setdefault(current_table, [])

            current_fields = []

        elif marker == "%F":
            current_fields = parts[1:]

        elif marker == "%R":
            if current_table and current_fields:
                values = parts[1:]

                if len(values) < len(current_fields):
                    values += [""] * (len(current_fields) - len(values))

                row = dict(zip(current_fields, values[: len(current_fields)]))
                tables[current_table].append(row)

    dataframes: Dict[str, pd.DataFrame] = {}

    for table_name, rows in tables.items():
        dataframes[table_name] = pd.DataFrame(rows)

    return dataframes