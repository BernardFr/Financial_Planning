#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Find the most recent WFA holdings file and convert it to a positions spreadsheet: Data/Positions_<YYYY_MM_DD>.xlsx.

The code is in fin_shared.wfa_to_positions. The settings are in WFA_to_positions.toml.
"""

import sys
from pathlib import Path

from fin_shared.utilities import start_run_log
from fin_shared.wfa_to_positions import WFAConfig, WFAtoPositions

PROG_NAME = Path(__file__).stem
CONFIG_PATH = Path(__file__).resolve().with_suffix(".toml")


def main() -> None:
    start_run_log(PROG_NAME)  # one log file for each run, in src/Logs/
    WFAtoPositions(WFAConfig.from_toml(CONFIG_PATH)).run()
    return None


if __name__ == "__main__":
    main()
    print("---\nDone!")
