from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from core.cache import ensure_xer_loaded, get_current_xer_path, get_loaded_tables
from core.utils import row_to_dict
from services.project_service import get_projects_df
from services.activity_service import get_tasks_df
from services.wbs_service import get_wbs_df


def register_project_tools(mcp: FastMCP) -> None:

    @mcp.tool()
    def load_xer_file(file_path: str) -> Dict[str, Any]:
        """
        Load a Primavera P6 XER file and return available tables.
        """
        tables = ensure_xer_loaded(file_path)

        return {
            "loaded": True,
            "file_path": str(get_current_xer_path()),
            "tables": sorted(list(tables.keys())),
            "table_count": int(len(tables)),
            "row_counts": {name: int(len(df)) for name, df in tables.items()},
        }

    @mcp.tool()
    def get_xer_file_status() -> Dict[str, Any]:
        """
        Check loaded XER file status.
        """
        tables = get_loaded_tables()

        if not tables:
            ensure_xer_loaded()
            tables = get_loaded_tables()

        return {
            "current_xer_path": str(get_current_xer_path()) if get_current_xer_path() else None,
            "loaded": bool(tables),
            "tables": sorted(list(tables.keys())),
            "row_counts": {name: int(len(df)) for name, df in tables.items()},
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

        critical = tasks[tasks["is_critical"] == True] if not tasks.empty else tasks

        delayed = tasks.iloc[0:0]
        if not tasks.empty and "total_float_days" in tasks.columns:
            delayed = tasks[
                tasks["total_float_days"].apply(lambda x: x is not None and x < 0)
            ]

        return {
            "file_path": str(get_current_xer_path()) if get_current_xer_path() else None,
            "project_count": int(len(projects)),
            "activity_count": int(len(tasks)),
            "wbs_count": int(len(wbs)),
            "critical_activity_count": int(len(critical)),
            "negative_float_activity_count": int(len(delayed)),
            "available_tables": sorted(list(get_loaded_tables().keys())),
        }