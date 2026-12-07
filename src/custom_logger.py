"""Project logger: one named logger writing to the console and to ``<prog_name>.log``.

Every module logs through ``custom_logger``::

    from custom_logger import custom_logger as logger

The main program configures it once, passing its own root name::

    setup_logger(Path(__file__).stem)   # e.g. "holdings_cross_corr"

The log goes to ``<prog_name>.log`` in src/, or to ``log_path`` - for example a file for each run made with
:func:`session_log_path`. Worker processes pass the ``log_path`` of the main program, so they add to the same file.

Its starting level is ``log_level`` from the [meta] table of
``<prog_name>.toml``; when a different config is loaded (``--config``) or
``--verbose`` is passed, the loader calls :func:`set_log_level` to apply that
config's level instead.
"""

import datetime as dt
import logging
import tomllib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
LOGS_DIR_NAME = "Logs"
LOG_FILE_TIMESTAMP_FORMAT = "%Y_%m_%d_%H%M%S"
LOGGER_NAME = "custom_logger"
FILE_LOG_FORMAT = "%(asctime)s - %(levelname)s - %(funcName)s - %(message)s"
CONSOLE_LOG_FORMAT = "%(levelname)s - %(funcName)s - %(message)s"

custom_logger = logging.getLogger(LOGGER_NAME)


def _default_log_level(toml_path: Path) -> str:
    """``log_level`` from the config's [meta] table."""
    meta = tomllib.loads(toml_path.read_text())["meta"]
    return str(meta["log_level"]).upper()


def set_log_level(level: str) -> None:
    """Set the logger and all its handlers to ``level``."""
    custom_logger.setLevel(level)
    for handler in custom_logger.handlers:
        handler.setLevel(level)


def log_blank_line() -> None:
    """Write an empty line - without level or function name - to the console and to the log file."""
    for handler in custom_logger.handlers:
        if isinstance(handler, logging.StreamHandler):  # FileHandler is a StreamHandler too
            handler.acquire()
            try:
                handler.stream.write("\n")
                handler.flush()
            finally:
                handler.release()


def session_log_path(prog_name: str, start_time: dt.datetime) -> Path:
    """Log file of one run: Logs/<prog_name>_<YYYY_MM_DD_HHMMSS>.log"""
    return PROJECT_DIR / LOGS_DIR_NAME / f"{prog_name}_{start_time.strftime(LOG_FILE_TIMESTAMP_FORMAT)}.log"


def log_file_path() -> Path | None:
    """Path of the log file of custom_logger - None before setup_logger()"""
    for handler in custom_logger.handlers:
        if isinstance(handler, logging.FileHandler):
            return Path(handler.baseFilename)
    return None


def setup_logger(prog_name: str, log_path: Path | None = None) -> logging.Logger:
    """
    Attach the file and console handlers for ``prog_name`` (idempotent).
    The file handler appends to ``log_path`` - default: <prog_name>.log in src/.
    """
    toml_default = f"{prog_name}.toml"
    if log_path is None:
        log_path = PROJECT_DIR / f"{prog_name}.log"

    if not custom_logger.handlers:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(logging.Formatter(FILE_LOG_FORMAT))
        custom_logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(CONSOLE_LOG_FORMAT))
        custom_logger.addHandler(console_handler)

        # Keep messages out of the root logger so they are not printed twice.
        custom_logger.propagate = False
        set_log_level(_default_log_level(PROJECT_DIR / toml_default))

    return custom_logger
