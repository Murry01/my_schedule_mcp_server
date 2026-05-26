from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from core.cache import ensure_xer_loaded
from services.analysis_service import (
    analyze_downstream_delay_impact,
    build_schedule_health_dashboard,
    search_activities_by_keyword,
)


def register_analysis_tools(mcp: FastMCP) -> None:

    @mcp.tool()
    def search_activities(
        keyword: str,
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """
        Search activities by keyword in activity ID, activity name, WBS, or status.
        Supports English and Korean text.
        """
        ensure_xer_loaded(file_path)

        return search_activities_by_keyword(
            keyword=keyword,
            project_id=project_id,
            limit=limit,
        )

    @mcp.tool()
    def analyze_downstream_impact(
        activity_id: str,
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
        max_depth: int = 5,
    ) -> Dict[str, Any]:
        """
        Analyze downstream delay impact for a selected activity.
        """
        ensure_xer_loaded(file_path)

        return analyze_downstream_delay_impact(
            activity_id=activity_id,
            project_id=project_id,
            max_depth=max_depth,
        )

    @mcp.tool()
    def get_schedule_health_dashboard(
        project_id: Optional[str] = None,
        file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Return schedule health dashboard summary.
        """
        ensure_xer_loaded(file_path)

        return build_schedule_health_dashboard(
            project_id=project_id,
        )