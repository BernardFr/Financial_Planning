#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Tests for the portfolio readers: market value by asset class (Morningstar, JPM) or by ticker (Cross_Corr)
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/

from capital_model_class import ASSET_CLASS_PORTFOLIO, TICKER_PORTFOLIO  # noqa: E402
from portfolio_reader_class import (  # noqa: E402
    AssetClassPortfolioReader, TickerPortfolioReader, make_portfolio_reader,
)

TICKER_COLUMN = "Ticker"
VALUE_COLUMN = "Market Value"
READER_CONFIG = {"portfolio_ticker_column": TICKER_COLUMN, "portfolio_value_column": VALUE_COLUMN}


def write_positions(path: Path, tickers: list, values: list[float]) -> Path:
    pd.DataFrame({TICKER_COLUMN: tickers, "Shares": [1] * len(tickers), VALUE_COLUMN: values}).to_excel(path, index=False, engine="openpyxl")
    return path


def test_reads_market_value_by_ticker_and_drops_total(tmp_path: Path) -> None:
    positions = write_positions(tmp_path / "Positions_2026_11_04.xlsx",
                                [" vti", "BRK.B", None, "Total"], [100.0, 50.0, 7.0, 157.0])

    holdings_ser = TickerPortfolioReader(TICKER_COLUMN, VALUE_COLUMN).read(positions)

    assert list(holdings_ser.index) == ["VTI", "BRK.B"]
    assert list(holdings_ser) == [100.0, 50.0]


def test_duplicate_tickers_exit(tmp_path: Path) -> None:
    positions = write_positions(tmp_path / "Positions_2026_11_04.xlsx", ["VTI", "vti"], [1.0, 2.0])

    with pytest.raises(SystemExit):
        TickerPortfolioReader(TICKER_COLUMN, VALUE_COLUMN).read(positions)


def test_reads_market_value_by_asset_class(tmp_path: Path) -> None:
    portfolio = tmp_path / "portfolio_by_Asset_class_2026_11_04.xlsx"
    pd.DataFrame({"Asset_class": ["U.S. Lg Cap Val", "Non-U.S. Bonds"], VALUE_COLUMN: [300.0, 200.0]}).to_excel(
        portfolio, index=False, engine="openpyxl")

    holdings_ser = AssetClassPortfolioReader().read(portfolio)

    assert holdings_ser.to_dict() == {"U.S. Lg Cap Val": 300.0, "Non-U.S. Bonds": 200.0}


@pytest.mark.parametrize("portfolio_type, reader_class", [
    (ASSET_CLASS_PORTFOLIO, AssetClassPortfolioReader), (TICKER_PORTFOLIO, TickerPortfolioReader)])
def test_factory_returns_the_reader_of_the_portfolio_type(portfolio_type: str, reader_class: type) -> None:
    assert isinstance(make_portfolio_reader(portfolio_type, READER_CONFIG), reader_class)


def test_factory_unknown_type_exits() -> None:
    with pytest.raises(SystemExit):
        make_portfolio_reader("by_sector", READER_CONFIG)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
