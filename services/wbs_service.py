from typing import Any, Dict, List, Optional, Set

import pandas as pd

from core.cache import get_table
from core.utils import row_to_dict, to_number


def get_wbs_df() -> pd.DataFrame:
    wbs = get_table("PROJWBS")

    if wbs.empty:
        return pd.DataFrame()

    keep = [
        col for col in
        ["wbs_id", "proj_id", "wbs_short_name", "wbs_name", "parent_wbs_id", "seq_num"]
        if col in wbs.columns
    ]

    result = wbs[keep].drop_duplicates().copy()

    if "seq_num" in result.columns:
        result["seq_num_number"] = result["seq_num"].apply(to_number)

    return result


def build_wbs_hierarchy_df(project_id: Optional[str] = None) -> pd.DataFrame:
    """
    Build a WBS hierarchy table with level, path, parent/child counts,
    and activity counts.
    """
    from services.activity_service import get_tasks_df

    wbs = get_wbs_df()

    if wbs.empty:
        return pd.DataFrame()

    if project_id and "proj_id" in wbs.columns:
        wbs = wbs[wbs["proj_id"].astype(str) == str(project_id)].copy()

    if wbs.empty:
        return pd.DataFrame()

    wbs["wbs_id_str"] = wbs["wbs_id"].astype(str)

    if "parent_wbs_id" in wbs.columns:
        wbs["parent_wbs_id_str"] = wbs["parent_wbs_id"].astype(str)
        wbs.loc[
            wbs["parent_wbs_id"].isna() |
            (wbs["parent_wbs_id"].astype(str).str.strip() == ""),
            "parent_wbs_id_str"
        ] = ""
    else:
        wbs["parent_wbs_id_str"] = ""

    if "wbs_short_name" not in wbs.columns:
        wbs["wbs_short_name"] = ""

    if "wbs_name" not in wbs.columns:
        wbs["wbs_name"] = ""

    wbs_by_id: Dict[str, Dict[str, Any]] = {
        str(row["wbs_id"]): row_to_dict(row)
        for _, row in wbs.iterrows()
    }

    children_map: Dict[str, List[str]] = {}

    for _, row in wbs.iterrows():
        child_id = str(row["wbs_id"])
        parent_id = str(row.get("parent_wbs_id_str", "") or "")

        if parent_id and parent_id.lower() != "nan":
            children_map.setdefault(parent_id, []).append(child_id)

    all_ids = set(wbs["wbs_id_str"].tolist())
    child_ids: Set[str] = set()

    for children in children_map.values():
        child_ids.update(children)

    root_ids = list(all_ids - child_ids)

    if not root_ids:
        root_ids = wbs[
            (wbs["parent_wbs_id_str"] == "") |
            (wbs["parent_wbs_id_str"].str.lower() == "nan")
        ]["wbs_id_str"].tolist()

    def sort_ids(ids: List[str]) -> List[str]:
        def sort_key(wbs_id: str) -> Any:
            row = wbs_by_id.get(wbs_id, {})
            seq = row.get("seq_num_number")
            short_name = row.get("wbs_short_name", "")
            name = row.get("wbs_name", "")

            if seq is not None:
                return (0, seq)

            return (1, str(short_name), str(name), str(wbs_id))

        return sorted(ids, key=sort_key)

    tasks = get_tasks_df(project_id)
    activity_count_by_wbs: Dict[str, int] = {}

    if not tasks.empty and "wbs_id" in tasks.columns:
        activity_count_by_wbs = {
            str(key): int(value)
            for key, value in tasks["wbs_id"].astype(str).value_counts().items()
        }

    result_rows: List[Dict[str, Any]] = []

    def visit(wbs_id: str, level: int, path_codes: List[str], path_names: List[str]) -> None:
        row = wbs_by_id.get(wbs_id)

        if not row:
            return

        code = str(row.get("wbs_short_name") or "")
        name = str(row.get("wbs_name") or "")
        parent_id = str(row.get("parent_wbs_id") or "")

        current_path_codes = path_codes + [code if code else wbs_id]
        current_path_names = path_names + [name if name else code if code else wbs_id]

        children = sort_ids(children_map.get(wbs_id, []))

        result_rows.append({
            "proj_id": row.get("proj_id"),
            "wbs_id": wbs_id,
            "wbs_code": code,
            "wbs_name": name,
            "parent_wbs_id": parent_id if parent_id.lower() != "nan" else None,
            "level": int(level),
            "path_code": " > ".join(current_path_codes),
            "path_name": " > ".join(current_path_names),
            "child_wbs_count": int(len(children)),
            "direct_activity_count": int(activity_count_by_wbs.get(wbs_id, 0)),
        })

        for child_id in children:
            visit(child_id, level + 1, current_path_codes, current_path_names)

    for root_id in sort_ids(root_ids):
        visit(root_id, 1, [], [])

    hierarchy = pd.DataFrame(result_rows)

    if hierarchy.empty:
        return hierarchy

    direct_counts = {
        str(row["wbs_id"]): int(row["direct_activity_count"])
        for _, row in hierarchy.iterrows()
    }

    def descendant_activity_count(wbs_id: str) -> int:
        total = direct_counts.get(wbs_id, 0)

        for child_id in children_map.get(wbs_id, []):
            total += descendant_activity_count(child_id)

        return total

    hierarchy["total_activity_count"] = hierarchy["wbs_id"].apply(
        lambda x: int(descendant_activity_count(str(x)))
    )

    return hierarchy


def select_wbs_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "proj_id",
        "wbs_id",
        "wbs_code",
        "wbs_name",
        "parent_wbs_id",
        "level",
        "path_code",
        "path_name",
        "child_wbs_count",
        "direct_activity_count",
        "total_activity_count",
    ]

    existing = [col for col in preferred if col in df.columns]

    if not existing:
        return df

    return df[existing]


def get_descendant_wbs_ids(wbs_id: str, project_id: Optional[str] = None) -> List[str]:
    """
    Return selected WBS ID plus all descendant WBS IDs.
    """
    wbs = get_wbs_df()

    if wbs.empty:
        return [wbs_id]

    if project_id and "proj_id" in wbs.columns:
        wbs = wbs[wbs["proj_id"].astype(str) == str(project_id)].copy()

    if "parent_wbs_id" not in wbs.columns:
        return [wbs_id]

    wbs["wbs_id_str"] = wbs["wbs_id"].astype(str)
    wbs["parent_wbs_id_str"] = wbs["parent_wbs_id"].astype(str)

    children_map: Dict[str, List[str]] = {}

    for _, row in wbs.iterrows():
        parent_id = str(row["parent_wbs_id_str"])
        child_id = str(row["wbs_id_str"])

        if parent_id and parent_id.lower() != "nan":
            children_map.setdefault(parent_id, []).append(child_id)

    result: List[str] = []

    def collect(current_id: str) -> None:
        result.append(current_id)

        for child_id in children_map.get(current_id, []):
            collect(child_id)

    collect(str(wbs_id))

    return result