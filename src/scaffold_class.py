#!/Users/bfraenkel/Documents/Code/Financial_Plan/.venv/bin/python3
"""
Scaffold: the starting point for a new program of this project.

To make a new program:
1. Copy scaffold_class.py, scaffold_class.toml and tests/test_scaffold_class.py.
2. Rename them with the name of the new program.
3. Rename ScaffoldClass, its table in the .toml file, and replace its run() method.

The program:
1. Writes its log to src/Logs/<program>_<YYYY_MM_DD_HHMMSS>.log. The first line gives the git version and the start time.
2. Reads its settings from src/<program>.toml: [meta] log_level, [default], [ConfigurationManager] and one table
   for each class.
3. Saves its results to a formatted Excel file in output_directory, with the same timestamp as the log file.
4. Prints the elapsed time at the end.
"""

import datetime as dt
import sys
import time
from pathlib import Path

import pandas as pd

from configuration_manager_class import ConfigurationManager
from custom_logger import LOG_FILE_TIMESTAMP_FORMAT, custom_logger as logger, session_log_path, setup_logger
from excel_utilities import format_worksheet
from utilities import error_exit, git_version, print_elapsed_time

RESULTS_SHEET = "Results"
RESULT_COLUMNS = ["Item", "Value"]


class ScaffoldClass:
    """
    Replace with what the class does, in one or two sentences
    """

    def __init__(self, config_manager: ConfigurationManager) -> None:
        """Read and validate the settings of the [ScaffoldClass] table"""
        self.config_manager = config_manager
        self.config = self.config_manager.get_class_config(self.__class__.__name__)
        self.output_directory = self.config_manager.resolve_path(self.config['output_directory'])
        self.item_cnt = self.config['item_cnt']
        if not isinstance(self.item_cnt, int) or self.item_cnt < 1:
            error_exit(f"item_cnt: {self.item_cnt!r} is not a positive integer")
        return None

    def run(self) -> pd.DataFrame:
        """Replace with the work of the program - return its results"""
        result_df = pd.DataFrame({RESULT_COLUMNS[0]: range(1, self.item_cnt + 1),
                                  RESULT_COLUMNS[1]: [float(i) for i in range(1, self.item_cnt + 1)]})
        logger.info(f"Results:\n{result_df.to_string(index=False)}")
        return result_df

    def save_to_excel(self, result_df: pd.DataFrame, excel_path: Path) -> None:
        """Write the results to a formatted worksheet"""
        excel_path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            result_df.to_excel(writer, sheet_name=RESULTS_SHEET, index=False)
            format_worksheet(writer.sheets[RESULTS_SHEET])
        logger.info(f"Results saved: {excel_path}")
        return None


def main(cmd_line: list[str]) -> None:
    start_time = dt.datetime.now()
    prog_name = Path(cmd_line[0]).stem
    # One log file for each run, in Logs/ - log level from [meta] log_level in <prog>.toml
    setup_logger(prog_name, session_log_path(prog_name, start_time))
    logger.info(f"Git version: {git_version()} - Start time: {start_time:%Y-%m-%d %H:%M:%S}")
    config_manager = ConfigurationManager(cmd_line)

    scaffold_class = ScaffoldClass(config_manager)
    result_df = scaffold_class.run()
    excel_name = f"{prog_name}_{start_time.strftime(LOG_FILE_TIMESTAMP_FORMAT)}.xlsx"
    scaffold_class.save_to_excel(result_df, scaffold_class.output_directory / excel_name)
    return None


if __name__ == "__main__":
    perf_start_time = time.perf_counter()
    main(sys.argv)
    print_elapsed_time(perf_start_time)
