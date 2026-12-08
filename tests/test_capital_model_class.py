#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Tests for CapitalModelLoader: model selection (--capm), and the check that stops the run when a model's mapped file
is missing or older than the newest Positions file
"""
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/

import capital_model_class  # noqa: E402
from capital_model_class import CapitalModelLoader  # noqa: E402
from configuration_manager_class import ConfigurationManager  # noqa: E402

POSITIONS_DATE = "2026_11_04"
ASSET_CLASS_MODEL = {"portfolio_type": "asset_class", "portfolio_file_prefix": "AC/portfolio_by_Asset_class",
                     "capital_markets_file_prefix": "AC/stats", "mapped_file_prefix": "AC/portfolio_by_Asset_class",
                     "refresh_tool": "map_etf_asset_class.py --capm ac"}
TICKER_MODEL = {"portfolio_type": "ticker", "portfolio_file_prefix": "Positions",
                "capital_markets_file_prefix": "TK/ticker_stats", "mapped_file_prefix": "TK/ticker_stats",
                "refresh_tool": "holdings_cross_corr.py"}


class FakeConfigManager:
    """Minimal stand-in for ConfigurationManager: two models, files in tmp_path"""
    def __init__(self, directory: Path, capm: str | None = None, models: dict[str, Any] | None = None) -> None:
        self.class_config: dict[str, Any] = {
            "input_directory": str(directory), "positions_file_prefix": "Positions", "date_format": "%Y_%m_%d",
            "models": models or {"AssetClass": ASSET_CLASS_MODEL, "Ticker": TICKER_MODEL},
        }
        if capm is not None:
            self.class_config["capm"] = capm

    def get_class_config(self, class_name: str) -> dict[str, Any]:
        return self.class_config

    @staticmethod
    def resolve_path(path: str) -> Path:
        return Path(path)


def write_file(directory: Path, prefix: str, date_str: str) -> None:
    file_path = directory / f"{prefix}_{date_str}.xlsx"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"x": [1]}).to_excel(file_path, index=False, engine="openpyxl")


def make_loader(directory: Path, ac_date: str | None, tk_date: str | None, capm: str | None = None) -> CapitalModelLoader:
    write_file(directory, "Positions", POSITIONS_DATE)
    if ac_date is not None:
        write_file(directory, ASSET_CLASS_MODEL["mapped_file_prefix"], ac_date)
    if tk_date is not None:
        write_file(directory, TICKER_MODEL["mapped_file_prefix"], tk_date)
    return CapitalModelLoader(FakeConfigManager(directory, capm))  # type: ignore[arg-type]


@pytest.fixture
def error_lst(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Messages logged with logger.error"""
    recorded: list[str] = []
    monkeypatch.setattr(capital_model_class.logger, "error", lambda message, *_args, **_kwargs: recorded.append(message))
    return recorded


# ── Model selection ─────────────────────────────────────────────────────────────

def test_default_selects_all_models_in_configuration_order(tmp_path: Path) -> None:
    loader = make_loader(tmp_path, POSITIONS_DATE, POSITIONS_DATE)
    assert [model.name for model in loader.select_models()] == ["AssetClass", "Ticker"]


def test_capm_selects_one_model_case_ignored(tmp_path: Path) -> None:
    loader = make_loader(tmp_path, POSITIONS_DATE, POSITIONS_DATE, capm="tICKER")
    assert [model.name for model in loader.select_models()] == ["Ticker"]


def test_unknown_capm_exits(tmp_path: Path) -> None:
    loader = make_loader(tmp_path, POSITIONS_DATE, POSITIONS_DATE, capm="bogus")
    with pytest.raises(SystemExit):
        loader.select_models()


def test_unknown_portfolio_type_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        CapitalModelLoader(FakeConfigManager(tmp_path, models={"Bad": {**TICKER_MODEL, "portfolio_type": "sector"}}))  # type: ignore[arg-type]


def test_real_configuration_has_the_three_models() -> None:
    loader = CapitalModelLoader(ConfigurationManager(["run_montecarlo_simulation.py"]))
    assert [model.name for model in loader.select_models()] == ["Morningstar", "JPM", "Cross_Corr"]


# ── Inputs are current ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("mapped_date", [POSITIONS_DATE, "2026_11_09"])
def test_check_passes_when_mapped_files_are_not_older(tmp_path: Path, mapped_date: str, error_lst: list[str]) -> None:
    loader = make_loader(tmp_path, mapped_date, mapped_date)
    loader.check_inputs_current(loader.select_models())
    assert error_lst == []


def test_check_stops_when_a_mapped_file_is_older(tmp_path: Path, error_lst: list[str]) -> None:
    loader = make_loader(tmp_path, "2026_06_10", POSITIONS_DATE)
    with pytest.raises(SystemExit):
        loader.check_inputs_current(loader.select_models())
    assert any("AssetClass" in message and "2026-06-10" in message and ASSET_CLASS_MODEL["refresh_tool"] in message
               for message in error_lst)
    assert not any(message.startswith("Ticker") for message in error_lst)


def test_check_stops_when_a_mapped_file_is_missing(tmp_path: Path, error_lst: list[str]) -> None:
    loader = make_loader(tmp_path, POSITIONS_DATE, None)
    with pytest.raises(SystemExit):
        loader.check_inputs_current(loader.select_models())
    assert any(message.startswith("Ticker") and TICKER_MODEL["refresh_tool"] in message for message in error_lst)


def test_check_reports_every_stale_model(tmp_path: Path, error_lst: list[str]) -> None:
    loader = make_loader(tmp_path, "2026_06_10", "2026_01_26")
    with pytest.raises(SystemExit):
        loader.check_inputs_current(loader.select_models())
    assert [message.split(":")[0] for message in error_lst[:2]] == ["AssetClass", "Ticker"]


def test_check_covers_only_the_selected_model(tmp_path: Path, error_lst: list[str]) -> None:
    loader = make_loader(tmp_path, "2026_06_10", POSITIONS_DATE, capm="ticker")
    loader.check_inputs_current(loader.select_models())  # the stale AssetClass model is not run
    assert error_lst == []


def test_check_stops_without_positions_file(tmp_path: Path) -> None:
    loader = CapitalModelLoader(FakeConfigManager(tmp_path))  # type: ignore[arg-type]
    with pytest.raises(SystemExit):
        loader.check_inputs_current(loader.select_models())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
