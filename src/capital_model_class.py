#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Capital markets models: which models to run, and a check that their inputs are current.

A capital markets model is a set of statistics (expected return, standard deviation, correlation) and the portfolio
that matches it. The models are configured in the [CapitalModelLoader.models.<Name>] tables of the program's .toml file:
- Morningstar and JPM: the portfolio is grouped by asset class (map_etf_asset_class.py makes it from the Positions file)
- Cross_Corr: the portfolio is the Positions file itself, by ticker (holdings_cross_corr.py makes the ticker statistics)

The "mapped file" of a model is the input made from a Positions file. It must not be older than the newest
Positions file: an older mapped file does not show the current holdings.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from configuration_manager_class import ConfigurationManager
from fin_shared.custom_logger import custom_logger as logger
from fin_shared.find_most_recent import DEFAULT_DATE_FORMAT, find_most_recent
from fin_shared.utilities import error_exit

ASSET_CLASS_PORTFOLIO = "asset_class"  # portfolio file: market value by asset class
TICKER_PORTFOLIO = "ticker"  # portfolio file: Positions file, market value by ticker
PORTFOLIO_TYPES = (ASSET_CLASS_PORTFOLIO, TICKER_PORTFOLIO)
CAPM_CONFIG_KEY = "capm"  # set by the --capm command-line option


@dataclass(frozen=True)
class CapitalModel:
    """One capital markets model and its input files (file prefixes are relative to the data folder)"""
    name: str
    portfolio_type: str
    portfolio_file_prefix: str
    capital_markets_file_prefix: str
    mapped_file_prefix: str
    refresh_tool: str  # program that makes the mapped file from the newest Positions file


class CapitalModelLoader:
    """Reads the capital markets models from the configuration, and checks that their inputs are current"""

    def __init__(self, config_manager: ConfigurationManager) -> None:
        self.config = config_manager.get_class_config(self.__class__.__name__)
        self.input_directory = config_manager.resolve_path(self.config['input_directory'])
        self.positions_file_prefix = self.config['positions_file_prefix']
        self.date_format = self.config['date_format']
        self.capital_model_lst = [self._make_capital_model(name, model_config)
                                  for name, model_config in self.config['models'].items()]

    @staticmethod
    def _make_capital_model(name: str, model_config: dict[str, Any]) -> CapitalModel:
        capital_model = CapitalModel(name=name, **model_config)
        if capital_model.portfolio_type not in PORTFOLIO_TYPES:
            error_exit(f"Capital model {name}: portfolio_type must be one of {PORTFOLIO_TYPES}, not {capital_model.portfolio_type!r}")
        return capital_model

    def select_models(self) -> list[CapitalModel]:
        """All the models, in configuration order - or only the model named by --capm (case is ignored)"""
        capm = self.config.get(CAPM_CONFIG_KEY)
        if capm is None:
            return self.capital_model_lst
        selected_lst = [model for model in self.capital_model_lst if model.name.lower() == capm.lower()]
        if not selected_lst:
            error_exit(f"Unknown capital model {capm!r} - use one of: {[model.name for model in self.capital_model_lst]}")
        return selected_lst

    def _most_recent_date(self, file_prefix: str) -> datetime | None:
        """Date of the newest <file_prefix>_<date> file in the data folder - None if there is no such file"""
        if not (self.input_directory / file_prefix).parent.is_dir():  # find_most_recent fails on a missing folder
            return None
        found_file, date_str = find_most_recent(str(self.input_directory), file_prefix, self.date_format)
        return datetime.strptime(date_str, DEFAULT_DATE_FORMAT) if found_file is not None else None

    def check_inputs_current(self, capital_model_lst: list[CapitalModel]) -> None:
        """Log an error and stop if a model's mapped file is missing, or older than the newest Positions file"""
        positions_date = self._most_recent_date(self.positions_file_prefix)
        if positions_date is None:
            error_exit(f"No {self.positions_file_prefix}_<date> file in {self.input_directory}")
        error_lst = []
        for capital_model in capital_model_lst:
            mapped_date = self._most_recent_date(capital_model.mapped_file_prefix)
            if mapped_date is None:
                error_lst.append(f"{capital_model.name}: no {capital_model.mapped_file_prefix}_<date> file - "
                                 f"run {capital_model.refresh_tool}")
            elif mapped_date < positions_date:
                error_lst.append(f"{capital_model.name}: {capital_model.mapped_file_prefix} ({mapped_date:%Y-%m-%d}) is older "
                                 f"than {self.positions_file_prefix} ({positions_date:%Y-%m-%d}) - run {capital_model.refresh_tool}")
        for error_message in error_lst:
            logger.error(error_message)
        if error_lst:
            error_exit(f"{len(error_lst)} capital model(s) have inputs older than the holdings - see the errors above")
        logger.info(f"Inputs are current for: {[model.name for model in capital_model_lst]} "
                    f"({self.positions_file_prefix} {positions_date:%Y-%m-%d})")
