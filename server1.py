from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("custom-p6xer-mcp-server")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_XER_PATH = BASE_DIR / "data" / "EC01.xer"

# In-memory cache
XER_TABLES: Dict[str, pd.DataFrame] = {}
CURRENT_XER_PATH: Optional[Path] = None


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def json_safe(value: Any) -> Any:
    """Convert pandas/numpy values to JSON-safe Python values."""
    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")

    if hasattr(value, "item"):
        return value.item()

    return value


def row_to_dict(row: pd.Series) -> Dict[str, Any]:
    """Convert pandas row to JSON-safe dict."""
    return {str(key): json_safe(value) for key, value in row.items()}


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def parse_xer_datetime(value: Any) -> Optional[str]:
    """
    Convert common Primavera/XER date strings to YYYY-MM-DD.
    Keeps None for missing/invalid values.
    """
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()
    if not text:
        return None

    text = " ".join(text.split())

    # Try common date formats used in P6 exports/XER-like data.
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
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()
    if not text:
        return None

    # Remove common duration/unit text if present.
    text = (
        text.replace("d", "")
        .replace("D", "")
        .replace("days", "")
        .replace("Days", "")
        .replace(",", "")
        .strip()
    )

    try:
        return float(text)
    except ValueError:
        return None


# ---------------------------------------------------------------------
# XER parser
# ---------------------------------------------------------------------

def read_xer_tables(file_path: Path) -> Dict[str, pd.DataFrame]:
    """
    Basic Primavera XER parser.

    XER format commonly uses:
    %T   table name
    %F   field names
    %R   row data

    This parser extracts tables into pandas DataFrames.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"XER file not found: {file_path}")

    # Try encodings commonly seen in Korean/Windows Primavera exports.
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
                # Pad short rows.
                if len(values) < len(current_fields):
                    values += [""] * (len(current_fields) - len(values))

                row = dict(zip(current_fields, values[: len(current_fields)]))
                tables[current_table].append(row)

    dataframes: Dict[str, pd.DataFrame] = {}

    for table_name, rows in tables.items():
        dataframes[table_name] = pd.DataFrame(rows)

    return dataframes


def ensure_xer_loaded(file_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """
    Load XER file into memory if not loaded or if file_path changed.
    """
    global XER_TABLES, CURRENT_XER_PATH

    path = Path(file_path) if file_path else DEFAULT_XER_PATH
    path = path.resolve()

    if CURRENT_XER_PATH != path or not XER_TABLES:
        XER_TABLES = read_xer_tables(path)
        CURRENT_XER_PATH = path

    return XER_TABLES


def get_table(table_name: str) -> pd.DataFrame:
    if table_name not in XER_TABLES:
        return pd.DataFrame()
    return XER_TABLES[table_name].copy()


# ---------------------------------------------------------------------
# Data transformation helpers
# ---------------------------------------------------------------------

def get_projects_df() -> pd.DataFrame:
    projects = get_table("PROJECT")

    if projects.empty:
        return pd.DataFrame()

    # Common PROJECT fields: proj_id, proj_short_name, proj_name
    columns = [col for col in ["proj_id", "proj_short_name", "proj_name"] if col in projects.columns]
    return projects[columns].drop_duplicates()


def get_wbs_df() -> pd.DataFrame:
    wbs = get_table("PROJWBS")

    if wbs.empty:
        return pd.DataFrame()

    # Common PROJWBS fields:
    # wbs_id, proj_id, wbs_short_name, wbs_name, parent_wbs_id
    keep = [
        col
        for col in ["wbs_id", "proj_id", "wbs_short_name", "wbs_name", "parent_wbs_id"]
        if col in wbs.columns
    ]

    return wbs[keep].drop_duplicates()


def get_tasks_df(project_id: Optional[str] = None) -> pd.DataFrame:
    tasks = get_table("TASK")

    if tasks.empty:
        return pd.DataFrame()

    df = tasks.copy()

    if project_id and "proj_id" in df.columns:
        df = df[df["proj_id"].astype(str) == str(project_id)]

    # Add normalized helper columns if possible.
    if "task_code" in df.columns:
        df["activity_id"] = df["task_code"]

    if "task_name" in df.columns:
        df["activity_name"] = df["task_name"]

    # Map dates. XER commonly has target_start_date, target_end_date,
    # start_date, end_date, early_start_date, early_end_date, act_start_date, act_end_date.
    date_map = {
        "target_start_date": "planned_start",
        "target_end_date": "planned_finish",
        "start_date": "start_date_clean",
        "end_date": "finish_date_clean",
        "early_start_date": "early_start",
        "early_end_date": "early_finish",
        "act_start_date": "actual_start",
        "act_end_date": "actual_finish",
    }

    for source, target in date_map.items():
        if source in df.columns:
            df[target] = df[source].apply(parse_xer_datetime)

    if "total_float_hr_cnt" in df.columns:
        # Primavera often stores float in hours. Convert to days assuming 8h/day.
        df["total_float_days"] = df["total_float_hr_cnt"].apply(to_number).apply(
            lambda x: round(x / 8, 2) if x is not None else None
        )
    elif "total_float" in df.columns:
        df["total_float_days"] = df["total_float"].apply(to_number)

    # Critical flag alternatives.
    if "critical_flag" in df.columns:
        df["is_critical"] = df["critical_flag"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
    elif "driving_path_flag" in df.columns:
        df["is_critical"] = df["driving_path_flag"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
    elif "total_float_days" in df.columns:
        df["is_critical"] = df["total_float_days"].apply(lambda x: x is not None and x <= 0)
    else:
        df["is_critical"] = False

    return df


def enrich_tasks_with_wbs(tasks: pd.DataFrame) -> pd.DataFrame:
    if tasks.empty:
        return tasks

    wbs = get_wbs_df()

    if wbs.empty or "wbs_id" not in tasks.columns or "wbs_id" not in wbs.columns:
        return tasks

    wbs_cols = [col for col in ["wbs_id", "wbs_short_name", "wbs_name", "parent_wbs_id"] if col in wbs.columns]

    return tasks.merge(
        wbs[wbs_cols],
        on="wbs_id",
        how="left",
        suffixes=("", "_wbs"),
    )


def select_activity_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "proj_id",
        "wbs_id",
        "wbs_short_name",
        "wbs_name",
        "activity_id",
        "activity_name",
        "status_code",
        "planned_start",
        "planned_finish",
        "start_date_clean",
        "finish_date_clean",
        "actual_start",
        "actual_finish",
        "total_float_days",
        "is_critical",
    ]

    existing = [col for col in preferred if col in df.columns]

    if not existing:
        return df

    return df[existing]


# ---------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------

@mcp.tool()
def load_xer_file(file_path: str) -> Dict[str, Any]:
    """
    Load a Primavera P6 XER file and return available tables.
    """
    tables = ensure_xer_loaded(file_path)

    return {
        "loaded": True,
        "file_path": str(CURRENT_XER_PATH),
        "tables": sorted(list(tables.keys())),
        "table_count": len(tables),
        "row_counts": {name: int(len(df)) for name, df in tables.items()},
    }


@mcp.tool()
def get_xer_file_status() -> Dict[str, Any]:
    """
    Check loaded XER file status.
    """
    if not XER_TABLES:
        ensure_xer_loaded(str(DEFAULT_XER_PATH))

    return {
        "current_xer_path": str(CURRENT_XER_PATH) if CURRENT_XER_PATH else None,
        "loaded": bool(XER_TABLES),
        "tables": sorted(list(XER_TABLES.keys())),
        "row_counts": {name: int(len(df)) for name, df in XER_TABLES.items()},
    }


@mcp.tool()
def get_project_list(file_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Return project list from the XER file.
    """
    ensure_xer_loaded(file_path)

    projects = get_projects_df()

    if projects.empty:
        return []

    return [row_to_dict(row) for _, row in projects.iterrows()]


@mcp.tool()
def get_wbs(project_id: Optional[str] = None, file_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Return WBS records from the XER file.
    """
    ensure_xer_loaded(file_path)

    wbs = get_wbs_df()

    if wbs.empty:
        return []

    if project_id and "proj_id" in wbs.columns:
        wbs = wbs[wbs["proj_id"].astype(str) == str(project_id)]

    return [row_to_dict(row) for _, row in wbs.iterrows()]


@mcp.tool()
def get_project_activities(
    project_id: Optional[str] = None,
    file_path: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Return project activities from the XER TASK table.
    """
    ensure_xer_loaded(file_path)

    tasks = get_tasks_df(project_id)
    tasks = enrich_tasks_with_wbs(tasks)
    tasks = select_activity_output_columns(tasks)

    if limit and limit > 0:
        tasks = tasks.head(limit)

    return [row_to_dict(row) for _, row in tasks.iterrows()]


@mcp.tool()
def get_activity_by_id(
    activity_id: str,
    file_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Return one activity by Primavera activity ID / task_code.
    """
    ensure_xer_loaded(file_path)

    tasks = get_tasks_df()
    tasks = enrich_tasks_with_wbs(tasks)

    if "activity_id" not in tasks.columns:
        return {"found": False, "message": "No activity_id/task_code column found in TASK table."}

    match = tasks[tasks["activity_id"].astype(str).str.upper() == activity_id.upper()]

    if match.empty:
        return {"found": False, "message": f"No activity found with activity_id={activity_id}"}

    selected = select_activity_output_columns(match)
    activity = row_to_dict(selected.iloc[0])
    activity["found"] = True

    return activity


@mcp.tool()
def get_critical_path(
    project_id: Optional[str] = None,
    file_path: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """
    Return critical activities from XER TASK table.

    Logic:
    - critical_flag = Y, if available
    - otherwise total_float_days <= 0
    """
    ensure_xer_loaded(file_path)

    tasks = get_tasks_df(project_id)
    tasks = enrich_tasks_with_wbs(tasks)

    if tasks.empty:
        return []

    critical = tasks[tasks["is_critical"] == True].copy()

    if "start_date_clean" in critical.columns:
        critical = critical.sort_values("start_date_clean")

    critical = select_activity_output_columns(critical)

    if limit and limit > 0:
        critical = critical.head(limit)

    return [row_to_dict(row) for _, row in critical.iterrows()]


@mcp.tool()
def get_delayed_activities(
    project_id: Optional[str] = None,
    file_path: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """
    Return delayed/problematic activities.

    First version logic:
    - total_float_days < 0
    - or finish/end date later than planned finish if both are available
    """
    ensure_xer_loaded(file_path)

    tasks = get_tasks_df(project_id)
    tasks = enrich_tasks_with_wbs(tasks)

    if tasks.empty:
        return []

    delayed_conditions = []

    if "total_float_days" in tasks.columns:
        delayed_conditions.append(tasks["total_float_days"].apply(lambda x: x is not None and x < 0))

    if "finish_date_clean" in tasks.columns and "planned_finish" in tasks.columns:
        finish = pd.to_datetime(tasks["finish_date_clean"], errors="coerce")
        planned = pd.to_datetime(tasks["planned_finish"], errors="coerce")
        delayed_conditions.append(finish > planned)

    if not delayed_conditions:
        return []

    mask = delayed_conditions[0]
    for condition in delayed_conditions[1:]:
        mask = mask | condition

    delayed = tasks[mask].copy()

    if "total_float_days" in delayed.columns:
        delayed = delayed.sort_values("total_float_days")

    delayed = select_activity_output_columns(delayed)

    if limit and limit > 0:
        delayed = delayed.head(limit)

    return [row_to_dict(row) for _, row in delayed.iterrows()]


@mcp.tool()
def get_schedule_summary(
    project_id: Optional[str] = None,
    file_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Return a simple XER schedule summary.
    """
    ensure_xer_loaded(file_path)

    projects = get_projects_df()
    tasks = get_tasks_df(project_id)
    wbs = get_wbs_df()

    if project_id and not wbs.empty and "proj_id" in wbs.columns:
        wbs = wbs[wbs["proj_id"].astype(str) == str(project_id)]

    critical = tasks[tasks["is_critical"] == True] if not tasks.empty else pd.DataFrame()

    delayed = pd.DataFrame()
    if not tasks.empty and "total_float_days" in tasks.columns:
        delayed = tasks[tasks["total_float_days"].apply(lambda x: x is not None and x < 0)]

    return {
        "file_path": str(CURRENT_XER_PATH) if CURRENT_XER_PATH else None,
        "project_count": int(len(projects)),
        "activity_count": int(len(tasks)),
        "wbs_count": int(len(wbs)),
        "critical_activity_count": int(len(critical)),
        "negative_float_activity_count": int(len(delayed)),
        "available_tables": sorted(list(XER_TABLES.keys())),
    }


if __name__ == "__main__":
    mcp.run()