#!/Users/bfraenkel/Documents/Code/Financial_Plan/.venv/bin/python3
"""
Tests for custom_logger: the log level comes from [meta] log_level in <prog_name>.toml,
the log of each run goes to its own file in Logs/, and log_blank_line writes an empty line.
Also tests utilities.start_run_log: the first line of the log of a run has the git version and the start time.
"""
import datetime as dt
import logging
import tomllib
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/

import custom_logger  # noqa: E402
import utilities  # noqa: E402

PROGRAMS = ["run_montecarlo_simulation", "holdings_cross_corr"]
FAKE_GIT_VERSION = "abc1234 (main)"


@pytest.fixture
def clean_logger(tmp_path: Path, monkeypatch):
    """Point custom_logger at tmp_path and give each test a logger without handlers."""
    logger = custom_logger.custom_logger
    saved = (logger.handlers[:], logger.level, logger.propagate)
    logger.handlers.clear()
    monkeypatch.setattr(custom_logger, "PROJECT_DIR", tmp_path)
    yield logger
    for handler in logger.handlers:
        handler.close()
    logger.handlers[:], logger.level, logger.propagate = saved


@pytest.mark.parametrize("level", ["DEBUG", "WARNING"])
def test_setup_logger_uses_toml_level(clean_logger, tmp_path: Path, level: str) -> None:
    (tmp_path / "prog.toml").write_text(f'[meta]\nlog_level = "{level.lower()}"\n')

    custom_logger.setup_logger("prog")

    assert clean_logger.level == getattr(logging, level)
    assert all(h.level == getattr(logging, level) for h in clean_logger.handlers)
    assert (tmp_path / "prog.log").exists()


def test_log_path_creates_folder_and_appends(clean_logger, tmp_path: Path) -> None:
    (tmp_path / "prog.toml").write_text('[meta]\nlog_level = "info"\n')
    log_path = custom_logger.session_log_path("prog", dt.datetime(2026, 12, 5, 17, 4, 9))

    custom_logger.setup_logger("prog", log_path)
    clean_logger.info("first run line")
    for handler in clean_logger.handlers:
        handler.flush()

    assert log_path == tmp_path / "Logs" / "prog_2026_12_05_170409.log"
    assert custom_logger.log_file_path() == log_path
    assert "first run line" in log_path.read_text()
    assert not (tmp_path / "prog.log").exists()


def test_log_file_path_is_none_before_setup(clean_logger) -> None:
    assert custom_logger.log_file_path() is None


def test_log_blank_line_writes_empty_line(clean_logger, tmp_path: Path) -> None:
    (tmp_path / "prog.toml").write_text('[meta]\nlog_level = "info"\n')
    custom_logger.setup_logger("prog")

    clean_logger.info("first")
    custom_logger.log_blank_line()
    clean_logger.info("second")

    line_lst = (tmp_path / "prog.log").read_text().splitlines()
    assert len(line_lst) == 3
    assert line_lst[1] == ""


@pytest.mark.parametrize("prog_name", PROGRAMS)
def test_program_toml_has_valid_log_level(prog_name: str) -> None:
    meta = tomllib.loads((SRC_DIR / f"{prog_name}.toml").read_text())["meta"]

    assert isinstance(logging.getLevelName(str(meta["log_level"]).upper()), int)


def test_start_run_log_writes_git_version_first(clean_logger, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "prog.toml").write_text('[meta]\nlog_level = "info"\n')
    monkeypatch.setattr(utilities, "git_version", lambda: FAKE_GIT_VERSION)

    start_time = utilities.start_run_log("prog")
    for handler in clean_logger.handlers:
        handler.flush()

    log_path = custom_logger.session_log_path("prog", start_time)
    assert custom_logger.log_file_path() == log_path
    first_line = log_path.read_text().splitlines()[0]
    assert first_line.endswith(f"Git version: {FAKE_GIT_VERSION} - Start time: "
                               f"{start_time:{utilities.START_TIME_FORMAT}}")
