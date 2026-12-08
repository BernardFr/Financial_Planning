#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Tests for ScaffoldClass: the settings are validated, run() returns the results, and save_to_excel() writes them.
Copy this file with scaffold_class.py when you make a new program.
"""
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/

from configuration_manager_class import ConfigurationManager  # noqa: E402
from scaffold_class import RESULT_COLUMNS, RESULTS_SHEET, ScaffoldClass  # noqa: E402

ITEM_CNT = 3
RESULTS_FILE = TESTS_DIR / "test_scaffold_class_results.xlsx"


class StubConfigManager:
    """Stand-in for ConfigurationManager: the [ScaffoldClass] settings, without the .toml file"""
    resolve_path = staticmethod(ConfigurationManager.resolve_path)

    def __init__(self, **overrides: Any) -> None:
        self.class_config = {"output_directory": str(TESTS_DIR), "item_cnt": ITEM_CNT, **overrides}

    def get_class_config(self, class_name: str) -> dict[str, Any]:
        return dict(self.class_config)


def test_run_returns_one_row_per_item() -> None:
    result_df = ScaffoldClass(StubConfigManager()).run()  # type: ignore[arg-type]
    assert list(result_df.columns) == RESULT_COLUMNS
    assert len(result_df) == ITEM_CNT


def test_results_are_saved_to_excel() -> None:
    scaffold_class = ScaffoldClass(StubConfigManager())  # type: ignore[arg-type]
    result_df = scaffold_class.run()
    scaffold_class.save_to_excel(result_df, RESULTS_FILE)
    pd.testing.assert_frame_equal(pd.read_excel(RESULTS_FILE, sheet_name=RESULTS_SHEET, engine="openpyxl"), result_df, check_dtype=False)


@pytest.mark.parametrize("item_cnt", [0, -1, 2.5])
def test_invalid_item_cnt_exits(item_cnt: Any) -> None:
    with pytest.raises(SystemExit):
        ScaffoldClass(StubConfigManager(item_cnt=item_cnt))  # type: ignore[arg-type]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
