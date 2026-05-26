from typing import Any, Dict, List, Optional

import pandas as pd
from mcp.server.fastmcp import FastMCP

from core.cache import ensure_xer_loaded
from core.utils import json_safe, row_to_dict

from services.activity_service import (
    enrich_tasks_with_wbs,
    get_tasks_df,
    select_activity_output_columns,
)

from services.wbs_service import (
    build_wbs_hierarchy_df,
    get_descendant_wbs_ids,
    get_wbs_df,
    select_wbs_output_columns,
)

def register_wbs_tools(mcp: FastMCP) -> None:

    @mcp.tool()
    def get_wbs(
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return raw WBS records from the XER file.
        """
        ensure_xer_loaded(file_path)

        wbs = get_wbs_df()

        if wbs.empty:
            return []

        if project_id and "proj_id" in wbs.columns:
            wbs = wbs[wbs["proj_id"].astype(str) == str(project_id)]

        return [row_to_dict(row) for _, row in wbs.iterrows()]

    @mcp.tool()
    def get_wbs_hierarchy(
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
        max_level: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return WBS hierarchy/tree with level, parent, path, child count,
        direct activity count, and total descendant activity count.
        """
        ensure_xer_loaded(file_path)

        hierarchy = build_wbs_hierarchy_df(project_id)

        if hierarchy.empty:
            return []

        if max_level is not None and max_level > 0:
            hierarchy = hierarchy[hierarchy["level"] <= max_level]

        hierarchy = select_wbs_output_columns(hierarchy)

        return [row_to_dict(row) for _, row in hierarchy.iterrows()]

    @mcp.tool()
    def get_wbs_level(
        level: int,
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return WBS items at a specific hierarchy level.
        """
        ensure_xer_loaded(file_path)

        hierarchy = build_wbs_hierarchy_df(project_id)

        if hierarchy.empty:
            return []

        result = hierarchy[hierarchy["level"] == level].copy()
        result = select_wbs_output_columns(result)

        return [row_to_dict(row) for _, row in result.iterrows()]

    @mcp.tool()
    def get_activities_by_wbs(
        wbs_id: str,
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
        include_descendants: bool = True,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Return activities under a WBS.

        If include_descendants=True, includes activities under child WBS items.
        """
        ensure_xer_loaded(file_path)

        tasks = get_tasks_df(project_id)

        if tasks.empty or "wbs_id" not in tasks.columns:
            return []

        if include_descendants:
            wbs_ids = get_descendant_wbs_ids(wbs_id, project_id)
        else:
            wbs_ids = [wbs_id]

        result = tasks[tasks["wbs_id"].astype(str).isin([str(x) for x in wbs_ids])].copy()
        result = enrich_tasks_with_wbs(result)
        result = select_activity_output_columns(result)

        if limit and limit > 0:
            result = result.head(limit)

        return [row_to_dict(row) for _, row in result.iterrows()]

    @mcp.tool()
    def get_wbs_activity_summary(
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return WBS-level activity summary including total, critical,
        and negative-float activity counts.
        """
        ensure_xer_loaded(file_path)

        hierarchy = build_wbs_hierarchy_df(project_id)
        tasks = get_tasks_df(project_id)

        if hierarchy.empty:
            return []

        summary_rows: List[Dict[str, Any]] = []

        for _, wbs_row in hierarchy.iterrows():
            wbs_id = str(wbs_row["wbs_id"])
            descendant_ids = get_descendant_wbs_ids(wbs_id, project_id)

            if tasks.empty or "wbs_id" not in tasks.columns:
                subset = pd.DataFrame()
            else:
                subset = tasks[tasks["wbs_id"].astype(str).isin([str(x) for x in descendant_ids])].copy()

            critical_count = 0
            negative_float_count = 0
            total_activities = int(len(subset))

            if not subset.empty and "is_critical" in subset.columns:
                critical_count = int((subset["is_critical"] == True).sum())

            if not subset.empty and "total_float_days" in subset.columns:
                negative_float_count = int(
                    subset["total_float_days"].apply(lambda x: x is not None and x < 0).sum()
                )

            summary_rows.append({
                "proj_id": json_safe(wbs_row.get("proj_id")),
                "wbs_id": json_safe(wbs_row.get("wbs_id")),
                "wbs_code": json_safe(wbs_row.get("wbs_code")),
                "wbs_name": json_safe(wbs_row.get("wbs_name")),
                "level": int(wbs_row.get("level")),
                "path_name": json_safe(wbs_row.get("path_name")),
                "direct_activity_count": int(wbs_row.get("direct_activity_count", 0)),
                "total_activity_count": total_activities,
                "critical_activity_count": critical_count,
                "negative_float_activity_count": negative_float_count,
            })

        return summary_rows