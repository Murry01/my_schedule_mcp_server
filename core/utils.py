from typing import Any, Dict, Optional

import pandas as pd


def json_safe(value: Any) -> Any:
    """Convert pandas/numpy values to JSON-safe Python values."""
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)

    return value


def row_to_dict(row: pd.Series) -> Dict[str, Any]:
    """Convert pandas row to JSON-safe dict."""
    result: Dict[str, Any] = {}

    for key, value in row.items():
        result[str(key)] = json_safe(value)

    return result


def normalize_text(value: Any) -> str:
    """Normalize text values."""
    if value is None:
        return ""
    return str(value).strip()


def parse_xer_datetime(value: Any) -> Optional[str]:
    """
    Convert common Primavera/XER date strings to YYYY-MM-DD.
    Keeps None for missing/invalid values.
    """
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return None

    text = " ".join(text.split())

    for fmt in [
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%d/%m/%Y",
    ]:
        dt = pd.to_datetime(text, format=fmt, errors="coerce")
        if pd.notna(dt):
            return dt.strftime("%Y-%m-%d")

    dt = pd.to_datetime(text, errors="coerce")

    if pd.notna(dt):
        return dt.strftime("%Y-%m-%d")

    return None


def to_number(value: Any) -> Optional[float]:
    """Convert text/numeric Primavera values to float."""
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return None

    text = (
        text.replace("days", "")
        .replace("Days", "")
        .replace("DAY", "")
        .replace("day", "")
        .replace("d", "")
        .replace("D", "")
        .replace(",", "")
        .strip()
    )

    try:
        return float(text)
    except ValueError:
        return None


def bool_from_p6(value: Any) -> bool:
    """Convert common P6 boolean flags to Python bool."""
    text = str(value).strip().upper()
    return text in ["Y", "YES", "TRUE", "1"]