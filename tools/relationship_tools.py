from typing import Any, Dict, List, Optional

import pandas as pd
from mcp.server.fastmcp import FastMCP

from core.cache import ensure_xer_loaded
from core.utils import row_to_dict
from services.activity_service import get_activity_basic_info_by_internal_id
from services.relationship_service import (
    enrich_relationships,
    get_internal_task_id_by_activity_id,
    get_taskpred_df,
    select_relationship_output_columns,
    trace_chain_recursive,
)

def register_relationship_tools(mcp: FastMCP) -> None:

    @mcp.tool()
    def get_activity_relationships(
        activity_id: str,
        file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Return direct predecessors and successors for one activity using TASKPRED.
        """
        ensure_xer_loaded(file_path)

        internal_task_id = get_internal_task_id_by_activity_id(activity_id)

        if internal_task_id is None:
            return {
                "found": False,
                "message": f"No activity found with activity_id={activity_id}",
            }

        rel = get_taskpred_df()

        if rel.empty:
            return {
                "found": True,
                "activity_id": activity_id,
                "message": "No TASKPRED relationship table found.",
                "predecessors": [],
                "successors": [],
            }

        enriched = enrich_relationships(rel)

        if "task_id" not in enriched.columns or "pred_task_id" not in enriched.columns:
            return {
                "found": True,
                "activity_id": activity_id,
                "message": "TASKPRED table does not contain expected task_id/pred_task_id columns.",
                "available_columns": list(enriched.columns),
                "predecessors": [],
                "successors": [],
            }

        predecessors = enriched[
            enriched["task_id"].astype(str) == internal_task_id
        ].copy()

        successors = enriched[
            enriched["pred_task_id"].astype(str) == internal_task_id
        ].copy()

        predecessors = select_relationship_output_columns(predecessors)
        successors = select_relationship_output_columns(successors)

        return {
            "found": True,
            "activity_id": activity_id,
            "internal_task_id": internal_task_id,
            "predecessor_count": int(len(predecessors)),
            "successor_count": int(len(successors)),
            "predecessors": [
                row_to_dict(row) for _, row in predecessors.iterrows()
            ],
            "successors": [
                row_to_dict(row) for _, row in successors.iterrows()
            ],
        }

    @mcp.tool()
    def get_predecessors(
        activity_id: str,
        file_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return only direct predecessor relationships for one activity.
        """
        ensure_xer_loaded(file_path)

        internal_task_id = get_internal_task_id_by_activity_id(activity_id)

        if internal_task_id is None:
            return []

        rel = get_taskpred_df()

        if rel.empty:
            return []

        enriched = enrich_relationships(rel)

        if "task_id" not in enriched.columns:
            return []

        predecessors = enriched[
            enriched["task_id"].astype(str) == internal_task_id
        ].copy()

        predecessors = select_relationship_output_columns(predecessors)

        return [row_to_dict(row) for _, row in predecessors.iterrows()]

    @mcp.tool()
    def get_successors(
        activity_id: str,
        file_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return only direct successor relationships for one activity.
        """
        ensure_xer_loaded(file_path)

        internal_task_id = get_internal_task_id_by_activity_id(activity_id)

        if internal_task_id is None:
            return []

        rel = get_taskpred_df()

        if rel.empty:
            return []

        enriched = enrich_relationships(rel)

        if "pred_task_id" not in enriched.columns:
            return []

        successors = enriched[
            enriched["pred_task_id"].astype(str) == internal_task_id
        ].copy()

        successors = select_relationship_output_columns(successors)

        return [row_to_dict(row) for _, row in successors.iterrows()]

    @mcp.tool()
    def get_relationship_summary(
        file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Return summary statistics for TASKPRED relationships.
        """
        ensure_xer_loaded(file_path)

        rel = get_taskpred_df()

        if rel.empty:
            return {
                "relationship_count": 0,
                "message": "No TASKPRED relationship table found.",
            }

        enriched = enrich_relationships(rel)

        relationship_type_counts = {}

        if "relationship_type" in enriched.columns:
            relationship_type_counts = {
                str(key): int(value)
                for key, value in enriched["relationship_type"].value_counts().items()
            }

        lag_count = 0
        positive_lag_count = 0
        negative_lag_count = 0

        if "lag_days" in enriched.columns:
            lag_values = pd.to_numeric(enriched["lag_days"], errors="coerce")
            lag_count = int(lag_values.notna().sum())
            positive_lag_count = int((lag_values > 0).sum())
            negative_lag_count = int((lag_values < 0).sum())

        return {
            "relationship_count": int(len(rel)),
            "relationship_type_counts": relationship_type_counts,
            "lag_count": lag_count,
            "positive_lag_count": positive_lag_count,
            "negative_lag_count": negative_lag_count,
            "available_columns": list(rel.columns),
        }

    @mcp.tool()
    def trace_predecessor_chain(
        activity_id: str,
        file_path: Optional[str] = None,
        max_depth: int = 5,
    ) -> Dict[str, Any]:
        """
        Trace upstream predecessor chain for an activity.
        """
        ensure_xer_loaded(file_path)

        internal_task_id = get_internal_task_id_by_activity_id(activity_id)

        if internal_task_id is None:
            return {
                "found": False,
                "message": f"No activity found with activity_id={activity_id}",
            }

        chain = trace_chain_recursive(
            start_internal_id=internal_task_id,
            direction="predecessor",
            max_depth=max_depth,
        )

        return {
            "found": True,
            "activity_id": activity_id,
            "internal_task_id": internal_task_id,
            "direction": "predecessor",
            "max_depth": int(max_depth),
            "chain_count": int(len(chain)),
            "chain": chain,
        }

    @mcp.tool()
    def trace_successor_chain(
        activity_id: str,
        file_path: Optional[str] = None,
        max_depth: int = 5,
    ) -> Dict[str, Any]:
        """
        Trace downstream successor chain for an activity.
        """
        ensure_xer_loaded(file_path)

        internal_task_id = get_internal_task_id_by_activity_id(activity_id)

        if internal_task_id is None:
            return {
                "found": False,
                "message": f"No activity found with activity_id={activity_id}",
            }

        chain = trace_chain_recursive(
            start_internal_id=internal_task_id,
            direction="successor",
            max_depth=max_depth,
        )

        return {
            "found": True,
            "activity_id": activity_id,
            "internal_task_id": internal_task_id,
            "direction": "successor",
            "max_depth": int(max_depth),
            "chain_count": int(len(chain)),
            "chain": chain,
        }

    @mcp.tool()
    def trace_activity_network(
        activity_id: str,
        file_path: Optional[str] = None,
        max_depth: int = 3,
    ) -> Dict[str, Any]:
        """
        Trace both predecessor and successor chains for one activity.
        """
        ensure_xer_loaded(file_path)

        internal_task_id = get_internal_task_id_by_activity_id(activity_id)

        if internal_task_id is None:
            return {
                "found": False,
                "message": f"No activity found with activity_id={activity_id}",
            }

        predecessors = trace_chain_recursive(
            start_internal_id=internal_task_id,
            direction="predecessor",
            max_depth=max_depth,
        )

        successors = trace_chain_recursive(
            start_internal_id=internal_task_id,
            direction="successor",
            max_depth=max_depth,
        )

        activity_info = get_activity_basic_info_by_internal_id(internal_task_id)

        return {
            "found": True,
            "activity": activity_info,
            "max_depth": int(max_depth),
            "predecessor_chain_count": int(len(predecessors)),
            "successor_chain_count": int(len(successors)),
            "predecessor_chain": predecessors,
            "successor_chain": successors,
        }