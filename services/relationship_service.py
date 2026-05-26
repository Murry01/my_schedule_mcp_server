from typing import Any, Dict, List, Optional, Set

import pandas as pd

from core.cache import get_table
from core.utils import json_safe, to_number
from services.activity_service import get_activity_basic_info_by_internal_id, get_tasks_df


def get_taskpred_df() -> pd.DataFrame:
    """
    Return TASKPRED relationship table from XER.
    TASKPRED stores activity relationships.
    """
    rel = get_table("TASKPRED")

    if rel.empty:
        return pd.DataFrame()

    return rel.copy()


def get_task_lookup_df() -> pd.DataFrame:
    """
    Build lookup table between internal task_id and visible task_code/activity_id.
    """
    tasks = get_tasks_df()

    if tasks.empty:
        return pd.DataFrame()

    required_cols = [
        col for col in [
            "task_id",
            "task_code",
            "task_name",
            "proj_id",
            "wbs_id",
            "status_code",
            "total_float_days",
            "is_critical",
        ]
        if col in tasks.columns
    ]

    lookup = tasks[required_cols].copy()

    if "task_code" in lookup.columns:
        lookup["activity_id"] = lookup["task_code"]

    if "task_name" in lookup.columns:
        lookup["activity_name"] = lookup["task_name"]

    return lookup


def relationship_type_label(pred_type: Any) -> str:
    """
    Convert Primavera relationship code to readable label.
    Handles common P6/XER relationship codes.
    """
    text = str(pred_type).strip().upper()

    mapping = {
        "PR_FS": "Finish-to-Start",
        "FS": "Finish-to-Start",
        "PR_SS": "Start-to-Start",
        "SS": "Start-to-Start",
        "PR_FF": "Finish-to-Finish",
        "FF": "Finish-to-Finish",
        "PR_SF": "Start-to-Finish",
        "SF": "Start-to-Finish",
    }

    return mapping.get(text, text)


def lag_hours_to_days(value: Any, hours_per_day: float = 8.0) -> Optional[float]:
    """Convert P6 lag hours to days."""
    lag_hours = to_number(value)

    if lag_hours is None:
        return None

    return round(lag_hours / hours_per_day, 2)


def get_internal_task_id_by_activity_id(activity_id: str) -> Optional[str]:
    """
    Convert visible Activity ID/task_code to internal task_id.
    """
    tasks = get_tasks_df()

    if tasks.empty or "task_code" not in tasks.columns or "task_id" not in tasks.columns:
        return None

    match = tasks[
        tasks["task_code"].astype(str).str.upper() == activity_id.upper()
    ]

    if match.empty:
        return None

    return str(match.iloc[0]["task_id"])


def enrich_relationships(rel: pd.DataFrame) -> pd.DataFrame:
    """
    Add predecessor/successor visible Activity IDs and names to TASKPRED rows.
    """
    if rel.empty:
        return rel

    lookup = get_task_lookup_df()

    if lookup.empty or "task_id" not in lookup.columns:
        return rel

    result = rel.copy()

    succ_lookup = lookup.copy()
    succ_lookup = succ_lookup.rename(columns={
        "task_id": "succ_task_id",
        "activity_id": "successor_activity_id",
        "activity_name": "successor_activity_name",
        "status_code": "successor_status",
        "total_float_days": "successor_total_float_days",
        "is_critical": "successor_is_critical",
        "wbs_id": "successor_wbs_id",
    })

    pred_lookup = lookup.copy()
    pred_lookup = pred_lookup.rename(columns={
        "task_id": "pred_task_id_lookup",
        "activity_id": "predecessor_activity_id",
        "activity_name": "predecessor_activity_name",
        "status_code": "predecessor_status",
        "total_float_days": "predecessor_total_float_days",
        "is_critical": "predecessor_is_critical",
        "wbs_id": "predecessor_wbs_id",
    })

    if "task_id" in result.columns:
        result = result.merge(
            succ_lookup,
            left_on="task_id",
            right_on="succ_task_id",
            how="left",
        )

    if "pred_task_id" in result.columns:
        result = result.merge(
            pred_lookup,
            left_on="pred_task_id",
            right_on="pred_task_id_lookup",
            how="left",
        )

    if "pred_type" in result.columns:
        result["relationship_type"] = result["pred_type"].apply(relationship_type_label)

    if "lag_hr_cnt" in result.columns:
        result["lag_days"] = result["lag_hr_cnt"].apply(lag_hours_to_days)

    return result


def select_relationship_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Select readable relationship columns."""
    preferred = [
        "proj_id",
        "predecessor_activity_id",
        "predecessor_activity_name",
        "predecessor_status",
        "predecessor_total_float_days",
        "predecessor_is_critical",
        "relationship_type",
        "lag_days",
        "successor_activity_id",
        "successor_activity_name",
        "successor_status",
        "successor_total_float_days",
        "successor_is_critical",
        "pred_type",
        "lag_hr_cnt",
        "task_id",
        "pred_task_id",
    ]

    existing = [col for col in preferred if col in df.columns]

    if not existing:
        return df

    return df[existing]


def build_relationship_edges() -> pd.DataFrame:
    """
    Build normalized relationship edges from TASKPRED.

    Each edge is:
    predecessor -> successor
    """
    rel = get_taskpred_df()

    if rel.empty:
        return pd.DataFrame()

    enriched = enrich_relationships(rel)

    if "pred_task_id" not in enriched.columns or "task_id" not in enriched.columns:
        return pd.DataFrame()

    edges = enriched.copy()

    edges["predecessor_internal_id"] = edges["pred_task_id"].astype(str)
    edges["successor_internal_id"] = edges["task_id"].astype(str)

    if "relationship_type" not in edges.columns and "pred_type" in edges.columns:
        edges["relationship_type"] = edges["pred_type"].apply(relationship_type_label)

    if "lag_days" not in edges.columns and "lag_hr_cnt" in edges.columns:
        edges["lag_days"] = edges["lag_hr_cnt"].apply(lag_hours_to_days)

    return edges


def trace_chain_recursive(
    start_internal_id: str,
    direction: str,
    max_depth: int,
) -> List[Dict[str, Any]]:
    """
    Trace predecessor or successor chain recursively.

    direction:
    - "predecessor": trace upstream
    - "successor": trace downstream
    """
    edges = build_relationship_edges()

    if edges.empty:
        return []

    results: List[Dict[str, Any]] = []
    visited: Set[str] = set()

    def recurse(current_id: str, depth: int, path: List[str]) -> None:
        if depth > max_depth:
            return

        if direction == "predecessor":
            related_edges = edges[edges["successor_internal_id"] == current_id].copy()
            next_col = "predecessor_internal_id"
        else:
            related_edges = edges[edges["predecessor_internal_id"] == current_id].copy()
            next_col = "successor_internal_id"

        for _, edge in related_edges.iterrows():
            next_id = str(edge[next_col])
            edge_key = f"{current_id}->{next_id}->{direction}"

            if edge_key in visited:
                continue

            visited.add(edge_key)

            current_info = get_activity_basic_info_by_internal_id(current_id)
            next_info = get_activity_basic_info_by_internal_id(next_id)

            record = {
                "depth": int(depth),
                "direction": direction,
                "current_internal_id": str(current_id),
                "current_activity_id": json_safe(current_info.get("activity_id")),
                "current_activity_name": json_safe(current_info.get("activity_name")),
                "related_internal_id": str(next_id),
                "related_activity_id": json_safe(next_info.get("activity_id")),
                "related_activity_name": json_safe(next_info.get("activity_name")),
                "relationship_type": json_safe(edge.get("relationship_type")),
                "lag_days": json_safe(edge.get("lag_days")),
                "related_status": json_safe(next_info.get("status_code")),
                "related_total_float_days": json_safe(next_info.get("total_float_days")),
                "related_is_critical": json_safe(next_info.get("is_critical")),
                "path_internal_ids": " -> ".join(path + [next_id]),
            }

            results.append(record)
            recurse(next_id, depth + 1, path + [next_id])

    recurse(start_internal_id, 1, [start_internal_id])

    return results