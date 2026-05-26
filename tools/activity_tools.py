from typing import Any, Dict, List, Optional

import pandas as pd
from mcp.server.fastmcp import FastMCP

from core.cache import ensure_xer_loaded
from core.utils import row_to_dict
from services.activity_service import (
    enrich_tasks_with_wbs,
    get_tasks_df,
    select_activity_output_columns,
)


def register_activity_tools(mcp: FastMCP) -> None:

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
            return {
                "found": False,
                "message": "No activity_id/task_code column found in TASK table.",
            }

        match = tasks[
            tasks["activity_id"].astype(str).str.upper() == activity_id.upper()
        ]

        if match.empty:
            return {
                "found": False,
                "message": f"No activity found with activity_id={activity_id}",
            }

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

        Logic:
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
            delayed_conditions.append(
                tasks["total_float_days"].apply(lambda x: x is not None and x < 0)
            )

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