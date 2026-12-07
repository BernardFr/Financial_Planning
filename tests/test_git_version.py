#!/Users/bfraenkel/Documents/Code/Financial_Plan/.venv/bin/python3
"""
Tests for utilities.git_version: the short commit hash and the branch of the code, and a fallback when git fails
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/

import utilities  # noqa: E402

GIT_VERSION_PATTERN = r"[0-9a-f]{7,} \(\S+\)( \+ uncommitted changes)?"


def test_git_version_has_commit_and_branch() -> None:
    assert re.fullmatch(GIT_VERSION_PATTERN, utilities.git_version())


@pytest.mark.parametrize(("status_output", "expected_version"), [("", "abc1234 (main)"),
                                                                 (" M src/x.py", "abc1234 (main) + uncommitted changes")])
def test_git_version_reports_uncommitted_changes(monkeypatch: pytest.MonkeyPatch, status_output: str,
                                                 expected_version: str) -> None:
    output_dict = {"--short": "abc1234", "--abbrev-ref": "main", "--porcelain": status_output}
    monkeypatch.setattr(utilities, "_run_git", lambda arg_lst: output_dict[arg_lst[1]])
    assert utilities.git_version() == expected_version


def test_git_version_is_unknown_when_git_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_git(arg_lst: list[str]) -> str:
        raise subprocess.CalledProcessError(128, ["git", *arg_lst])

    monkeypatch.setattr(utilities, "_run_git", failing_git)
    assert utilities.git_version() == utilities.GIT_VERSION_UNKNOWN


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
