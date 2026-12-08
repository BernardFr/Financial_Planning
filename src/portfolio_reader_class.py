#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Portfolio readers: read the market value of each holding from a portfolio file.

Each capital markets model has a portfolio type (see capital_model_class.py), and each type has a reader:
- AssetClassPortfolioReader: portfolio_by_Asset_class_<date>.xlsx - first column asset class, second column market value
- TickerPortfolioReader: Positions_<date>.xlsx - market value by ticker; the Total row is dropped
Every reader returns a Series of market values indexed by holding (asset class or ticker), in file order.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, cast

import pandas as pd

from capital_model_class import ASSET_CLASS_PORTFOLIO, TICKER_PORTFOLIO
from fin_shared.utilities import clean_excel_text, error_exit

TOTAL_ROW_LABEL = "TOTAL"  # summary row of the positions file - not a holding


class PortfolioReader(ABC):
    """Reads a portfolio file into a Series of market values indexed by holding"""

    @abstractmethod
    def read(self, portfolio_file: Path) -> pd.Series:
        """Market value by holding, in file order"""


class AssetClassPortfolioReader(PortfolioReader):
    """Portfolio grouped by asset class - made by map_etf_asset_class.py"""

    def read(self, portfolio_file: Path) -> pd.Series:
        portfolio_df = clean_excel_text(pd.read_excel(portfolio_file, index_col=0, engine="openpyxl"))
        assert isinstance(portfolio_df, pd.DataFrame), "portfolio data must be a pandas DataFrame"
        return cast(pd.Series, portfolio_df.squeeze(axis=1))


class TickerPortfolioReader(PortfolioReader):
    """Portfolio by ticker - the Positions file"""

    def __init__(self, ticker_column: str, value_column: str) -> None:
        self.ticker_column = ticker_column
        self.value_column = value_column

    def read(self, portfolio_file: Path) -> pd.Series:
        """Market value by ticker (upper case); stops if a ticker is in the file more than one time"""
        positions_df = pd.read_excel(portfolio_file, engine="openpyxl")
        ticker_ser = positions_df[self.ticker_column].astype(str).str.strip().str.upper()
        holdings_ser = pd.Series(positions_df[self.value_column].to_numpy(dtype=float),
                                 index=pd.Index(ticker_ser, name=self.ticker_column), name=self.value_column)
        holdings_ser = cast(pd.Series, holdings_ser[positions_df[self.ticker_column].notna().to_numpy()
                                                    & (holdings_ser.index != TOTAL_ROW_LABEL)])
        if holdings_ser.index.has_duplicates:
            duplicate_lst = sorted(set(holdings_ser.index[holdings_ser.index.duplicated()]))
            error_exit(f"Duplicate tickers in {portfolio_file}: {duplicate_lst}")
        return holdings_ser


def make_portfolio_reader(portfolio_type: str, config: dict[str, Any]) -> PortfolioReader:
    """The reader for a portfolio type; config holds the column names of the Positions file"""
    if portfolio_type == ASSET_CLASS_PORTFOLIO:
        return AssetClassPortfolioReader()
    if portfolio_type == TICKER_PORTFOLIO:
        return TickerPortfolioReader(config['portfolio_ticker_column'], config['portfolio_value_column'])
    error_exit(f"Unknown portfolio type: {portfolio_type!r}")
