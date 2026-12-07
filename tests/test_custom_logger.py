#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Tests that the .toml file of each program has a valid [meta] log_level for custom_logger.
The tests of custom_logger itself are in Fin_shared.
"""
import logging
import sys
import tomllib
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
PROGRAMS = ["run_montecarlo_simulation", "holdings_cross_corr"]


@pytest.mark.parametrize("prog_name", PROGRAMS)
def test_program_toml_has_valid_log_level(prog_name: str) -> None:
    meta = tomllib.loads((SRC_DIR / f"{prog_name}.toml").read_text())["meta"]

    assert isinstance(logging.getLevelName(str(meta["log_level"]).upper()), int)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
