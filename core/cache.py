from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from core.config import DEFAULT_XER_PATH
from core.xer_parser import read_xer_tables


XER_TABLES: Dict[str, pd.DataFrame] = {}
CURRENT_XER_PATH: Optional[Path] = None


def ensure_xer_loaded(file_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """
    Load XER file into memory if not loaded or if file_path changed.
    """
    global XER_TABLES, CURRENT_XER_PATH

    path = Path(file_path) if file_path else DEFAULT_XER_PATH
    path = path.resolve()

    if CURRENT_XER_PATH != path or not XER_TABLES:
        XER_TABLES = read_xer_tables(path)
        CURRENT_XER_PATH = path

    return XER_TABLES


def get_table(table_name: str) -> pd.DataFrame:
    """Return a copy of a loaded XER table."""
    if table_name not in XER_TABLES:
        return pd.DataFrame()

    return XER_TABLES[table_name].copy()


def get_current_xer_path() -> Optional[Path]:
    return CURRENT_XER_PATH


def get_loaded_tables() -> Dict[str, pd.DataFrame]:
    return XER_TABLES