from typing import Any, Dict, List, Optional, Set

import pandas as pd

from core.utils import json_safe, row_to_dict
from services.activity_service import (
    enrich_tasks_with_wbs,
    get_tasks_df,
    select_activity_output_columns,
)
from services.relationship_service import (
    get_internal_task_id_by_activity_id,
    build_relationship_edges,
    trace_chain_recursive,
)


def search_activities_by_keyword(
    keyword: str,
    project_id: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Search activities by keyword in activity ID, activity name, WBS code, or WBS name.
    Supports English and Korean text.
    """
    tasks = get_tasks_df(project_id)
    tasks = enrich_tasks_with_wbs(tasks)

    if tasks.empty:
        return []

    keyword_lower = str(keyword).strip().lower()

    if not keyword_lower:
        return []

    searchable_columns = [
        col for col in [
            "activity_id",
            "activity_name",
            "task_code",
            "task_name",
            "wbs_short_name",
            "wbs_name",
            "status_code",
        ]
        if col in tasks.columns
    ]

    if not searchable_columns:
        return []

    mask = pd.Series(False, index=tasks.index)

    for col in searchable_columns:
        mask = mask | tasks[col].astype(str).str.lower().str.contains(
            keyword_lower,
            na=False,
            regex=False,
        )

    result = tasks[mask].copy()
    result = select_activity_output_columns(result)

    if limit and limit > 0:
        result = result.head(limit)

    return [row_to_dict(row) for _, row in result.iterrows()]


def analyze_downstream_delay_impact(
    activity_id: str,
    project_id: Optional[str] = None,
    max_depth: int = 5,
) -> Dict[str, Any]:
    """
    Analyze downstream activities that may be impacted if a selected activity is delayed.

    Logic:
    - Find selected activity.
    - Trace successor chain.
    - Flag downstream activities with critical status or negative float.
    """
    tasks = get_tasks_df(project_id)
    tasks = enrich_tasks_with_wbs(tasks)

    if tasks.empty:
        return {
            "found": False,
            "message": "No TASK table found or no activities loaded."
        }

    internal_task_id = get_internal_task_id_by_activity_id(activity_id)

    if internal_task_id is None:
        return {
            "found": False,
            "message": f"No activity found with activity_id={activity_id}"
        }

    selected = tasks[tasks["task_id"].astype(str) == str(internal_task_id)].copy()

    selected_activity = {}
    if not selected.empty:
        selected_activity = row_to_dict(select_activity_output_columns(selected).iloc[0])

    successor_chain = trace_chain_recursive(
        start_internal_id=internal_task_id,
        direction="successor",
        max_depth=max_depth,
    )

    impacted_activity_ids: Set[str] = set()

    for item in successor_chain:
        related_id = item.get("related_activity_id")
        if related_id:
            impacted_activity_ids.add(str(related_id))

    if not impacted_activity_ids:
        return {
            "found": True,
            "activity_id": activity_id,
            "selected_activity": selected_activity,
            "downstream_activity_count": 0,
            "critical_downstream_count": 0,
            "negative_float_downstream_count": 0,
            "impact_risk_level": "Low",
            "message": "No downstream successor activities found.",
            "successor_chain": successor_chain,
            "impacted_activities": [],
        }

    downstream = tasks[
        tasks["activity_id"].astype(str).isin(impacted_activity_ids)
    ].copy()

    critical_count = 0
    negative_float_count = 0

    if "is_critical" in downstream.columns:
        critical_count = int((downstream["is_critical"] == True).sum())

    if "total_float_days" in downstream.columns:
        negative_float_count = int(
            downstream["total_float_days"].apply(lambda x: x is not None and x < 0).sum()
        )

    downstream_count = int(len(downstream))

    if critical_count > 0 or negative_float_count > 0:
        risk_level = "High"
    elif downstream_count >= 10:
        risk_level = "Medium"
    elif downstream_count > 0:
        risk_level = "Low"
    else:
        risk_level = "None"

    downstream_output = select_activity_output_columns(downstream)

    return {
        "found": True,
        "activity_id": activity_id,
        "selected_activity": selected_activity,
        "max_depth": int(max_depth),
        "downstream_activity_count": downstream_count,
        "critical_downstream_count": critical_count,
        "negative_float_downstream_count": negative_float_count,
        "impact_risk_level": risk_level,
        "successor_chain_count": int(len(successor_chain)),
        "successor_chain": successor_chain,
        "impacted_activities": [
            row_to_dict(row) for _, row in downstream_output.iterrows()
        ],
    }


def build_schedule_health_dashboard(
    project_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build high-level schedule health dashboard summary.
    """
    tasks = get_tasks_df(project_id)
    tasks = enrich_tasks_with_wbs(tasks)

    if tasks.empty:
        return {
            "found": False,
            "message": "No activities found."
        }

    total_activities = int(len(tasks))

    status_counts: Dict[str, int] = {}
    if "status_code" in tasks.columns:
        status_counts = {
            str(key): int(value)
            for key, value in tasks["status_code"].fillna("Unknown").value_counts().items()
        }

    critical_count = 0
    if "is_critical" in tasks.columns:
        critical_count = int((tasks["is_critical"] == True).sum())

    negative_float_count = 0
    if "total_float_days" in tasks.columns:
        negative_float_count = int(
            tasks["total_float_days"].apply(lambda x: x is not None and x < 0).sum()
        )

    zero_or_negative_float_count = 0
    if "total_float_days" in tasks.columns:
        zero_or_negative_float_count = int(
            tasks["total_float_days"].apply(lambda x: x is not None and x <= 0).sum()
        )

    activities_with_relationships = 0
    relationship_count = 0

    edges = build_relationship_edges()

    if not edges.empty:
        relationship_count = int(len(edges))

        related_task_ids = set(edges["predecessor_internal_id"].astype(str).tolist())
        related_task_ids.update(edges["successor_internal_id"].astype(str).tolist())

        if "task_id" in tasks.columns:
            activities_with_relationships = int(
                tasks["task_id"].astype(str).isin(related_task_ids).sum()
            )

    open_end_count = int(total_activities - activities_with_relationships)

    earliest_start = None
    latest_finish = None

    if "start_date_clean" in tasks.columns:
        start_dates = pd.to_datetime(tasks["start_date_clean"], errors="coerce")
        if start_dates.notna().any():
            earliest_start = start_dates.min().strftime("%Y-%m-%d")

    if "finish_date_clean" in tasks.columns:
        finish_dates = pd.to_datetime(tasks["finish_date_clean"], errors="coerce")
        if finish_dates.notna().any():
            latest_finish = finish_dates.max().strftime("%Y-%m-%d")

    critical_ratio = round((critical_count / total_activities) * 100, 2) if total_activities else 0
    negative_float_ratio = round((negative_float_count / total_activities) * 100, 2) if total_activities else 0
    linked_ratio = round((activities_with_relationships / total_activities) * 100, 2) if total_activities else 0

    if negative_float_ratio >= 20 or critical_ratio >= 40:
        health_level = "Poor"
    elif negative_float_ratio >= 10 or critical_ratio >= 25:
        health_level = "Moderate"
    else:
        health_level = "Good"

    key_findings = []

    if negative_float_count > 0:
        key_findings.append(
            f"{negative_float_count} activities have negative float, indicating schedule pressure."
        )

    if critical_count > 0:
        key_findings.append(
            f"{critical_count} activities are marked critical or have zero/negative float."
        )

    if open_end_count > 0:
        key_findings.append(
            f"{open_end_count} activities may have weak or missing relationship connectivity."
        )

    if not key_findings:
        key_findings.append("No major schedule health issues detected using the current rules.")

    return {
        "found": True,
        "project_id": project_id,
        "health_level": health_level,
        "total_activities": total_activities,
        "status_counts": status_counts,
        "critical_activity_count": critical_count,
        "critical_activity_ratio_percent": critical_ratio,
        "negative_float_activity_count": negative_float_count,
        "negative_float_ratio_percent": negative_float_ratio,
        "zero_or_negative_float_activity_count": zero_or_negative_float_count,
        "relationship_count": relationship_count,
        "activities_with_relationships": activities_with_relationships,
        "relationship_coverage_percent": linked_ratio,
        "possible_open_end_activity_count": open_end_count,
        "earliest_start": earliest_start,
        "latest_finish": latest_finish,
        "key_findings": key_findings,
    }