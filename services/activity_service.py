from typing import Any, Dict, Optional

import pandas as pd

from core.cache import get_table
from core.utils import bool_from_p6, json_safe, parse_xer_datetime, to_number


def get_tasks_df(project_id: Optional[str] = None) -> pd.DataFrame:
    tasks = get_table("TASK")

    if tasks.empty:
        return pd.DataFrame()

    df = tasks.copy()

    if project_id and "proj_id" in df.columns:
        df = df[df["proj_id"].astype(str) == str(project_id)]

    if "task_code" in df.columns:
        df["activity_id"] = df["task_code"]

    if "task_name" in df.columns:
        df["activity_name"] = df["task_name"]

    date_map = {
        "target_start_date": "planned_start",
        "target_end_date": "planned_finish",
        "start_date": "start_date_clean",
        "end_date": "finish_date_clean",
        "early_start_date": "early_start",
        "early_end_date": "early_finish",
        "act_start_date": "actual_start",
        "act_end_date": "actual_finish",
        "restart_date": "restart_date_clean",
        "reend_date": "remaining_finish",
    }

    for source, target in date_map.items():
        if source in df.columns:
            df[target] = df[source].apply(parse_xer_datetime)

    if "total_float_hr_cnt" in df.columns:
        df["total_float_days"] = df["total_float_hr_cnt"].apply(to_number).apply(
            lambda x: round(x / 8, 2) if x is not None else None
        )
    elif "total_float" in df.columns:
        df["total_float_days"] = df["total_float"].apply(to_number)
    else:
        df["total_float_days"] = None

    if "critical_flag" in df.columns:
        df["is_critical"] = df["critical_flag"].apply(bool_from_p6)
    elif "driving_path_flag" in df.columns:
        df["is_critical"] = df["driving_path_flag"].apply(bool_from_p6)
    else:
        df["is_critical"] = df["total_float_days"].apply(
            lambda x: x is not None and x <= 0
        )

    return df


def enrich_tasks_with_wbs(tasks: pd.DataFrame) -> pd.DataFrame:
    if tasks.empty:
        return tasks

    from services.wbs_service import get_wbs_df

    wbs = get_wbs_df()

    if wbs.empty or "wbs_id" not in tasks.columns or "wbs_id" not in wbs.columns:
        return tasks

    wbs_cols = [
        col for col in
        ["wbs_id", "wbs_short_name", "wbs_name", "parent_wbs_id"]
        if col in wbs.columns
    ]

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
        "remaining_finish",
        "total_float_days",
        "is_critical",
    ]

    existing = [col for col in preferred if col in df.columns]

    if not existing:
        return df

    return df[existing]


def get_activity_basic_info_by_internal_id(internal_task_id: str) -> Dict[str, Any]:
    """
    Return basic activity information using internal Primavera task_id.
    """
    tasks = get_tasks_df()

    if tasks.empty or "task_id" not in tasks.columns:
        return {
            "internal_task_id": str(internal_task_id),
            "found": False
        }

    match = tasks[tasks["task_id"].astype(str) == str(internal_task_id)]

    if match.empty:
        return {
            "internal_task_id": str(internal_task_id),
            "found": False
        }

    row = match.iloc[0]

    return {
        "found": True,
        "internal_task_id": str(json_safe(row.get("task_id"))),
        "activity_id": json_safe(row.get("activity_id")) if "activity_id" in match.columns else json_safe(row.get("task_code")),
        "activity_name": json_safe(row.get("activity_name")) if "activity_name" in match.columns else json_safe(row.get("task_name")),
        "proj_id": json_safe(row.get("proj_id")),
        "wbs_id": json_safe(row.get("wbs_id")),
        "status_code": json_safe(row.get("status_code")),
        "start_date": json_safe(row.get("start_date_clean")),
        "finish_date": json_safe(row.get("finish_date_clean")),
        "total_float_days": json_safe(row.get("total_float_days")),
        "is_critical": json_safe(row.get("is_critical")),
    }