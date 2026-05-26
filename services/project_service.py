import pandas as pd

from core.cache import get_table


def get_projects_df() -> pd.DataFrame:
    projects = get_table("PROJECT")

    if projects.empty:
        return pd.DataFrame()

    columns = [
        col for col in
        ["proj_id", "proj_short_name", "proj_name"]
        if col in projects.columns
    ]

    return projects[columns].drop_duplicates()