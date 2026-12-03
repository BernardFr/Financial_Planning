"""
Shared pytest fixtures.

Before each test, make the test module's code folder the active one (see `code_dir_isolation`).
A test module that tests `src/Using_Cross_Cor/` sets `CODE_DIR`; all other test modules test `src/`.
Worker processes copy `sys.path` from the parent, so they import from the same folder.
"""
import pytest

from code_dir_isolation import SRC_DIR, use_code_dir


@pytest.fixture(autouse=True)
def active_code_dir(request: pytest.FixtureRequest) -> None:
    use_code_dir(getattr(request.module, "CODE_DIR", SRC_DIR))
