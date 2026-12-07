#!/Users/bfraenkel/Documents/Code/Financial_Plan/.venv/bin/python3

"""
This class is used to run the Montecarlo simulation
MontecarloSimulationDataLoader is a helper class to load the initial data for the Montecarlo simulation: portfolio, cashflow, Morningstar stats, etc.
so that each MC simulation can be initialized quickly with the same data.

The capital markets model (capital_model_class.py) sets the portfolio file and the statistics file:
- Morningstar, JPM: portfolio by asset class (portfolio_by_Asset_class_YYYY_MM_DD.xlsx), statistics by asset class
- Cross_Corr: portfolio by ticker (Positions_YYYY_MM_DD.xlsx), statistics by ticker (from holdings_cross_corr.py)

"""

from dataclasses import dataclass
from enum import StrEnum
from typing import cast
import numpy as np
import pandas as pd
from custom_logger import custom_logger as logger
from configuration_manager_class import ConfigurationManager
from find_most_recent import find_most_recent
# from cashflow_class import Cashflow 
from capital_markets_class import CapitalMarkets
from capital_model_class import CapitalModel, CapitalModelLoader
from portfolio_reader_class import make_portfolio_reader
from arrayrandgen_class import ArrayRandGen
from utilities import error_exit, dollar_str, clean_excel_text
import collections
import sys
DEBUG_FLAG = False
ROR_STATS = [ (3.00, 9.00),(2.60, 7.70), (1.50, 0.90),  (-0.05, 0.0)]  # Stocks, Bonds, TBills, Cash
ASSET_CLASSES = {'Stocks': 800000,
                'Bonds': 400000,
                'TBills': 200000,
                'Cash': 100000}
INITIAL_HOLDINGS = pd.DataFrame({'Market Value': ASSET_CLASSES})
# CASHFLOW_SERIES = pd.Series(index=range(67, 102), data=[50000] * 35, name="Cashflows")
ROUNDING_ERROR = 1e-3


class AdjustmentMode(StrEnum):
    """What the multiplier of a simulation scales"""
    ASSETS = "assets"  # the starting portfolio value
    CASHFLOW = "cashflow"  # the withdrawals of the first cashflow_adjust_years years
    LATE_CASHFLOW = "late_cashflow"  # the withdrawals after the first cashflow_adjust_years years


CASHFLOW_MODES = (AdjustmentMode.CASHFLOW, AdjustmentMode.LATE_CASHFLOW)


@dataclass(frozen=True)
class Adjustment:
    """
    What the multiplier scales: the starting portfolio, the withdrawals of the first nb_years years (CASHFLOW),
    or the withdrawals after the first nb_years years (LATE_CASHFLOW)
    """
    mode: AdjustmentMode
    nb_years: int = 0  # used by CASHFLOW_MODES only

    def __str__(self) -> str:
        match self.mode:
            case AdjustmentMode.CASHFLOW:
                return f"Cashflow {self.nb_years} yrs"
            case AdjustmentMode.LATE_CASHFLOW:
                return f"Late cashflow after {self.nb_years} yrs"
        return "Assets"

    def year_slice(self) -> slice:
        """Positions of the cashflow years that the multiplier scales"""
        if self.mode == AdjustmentMode.LATE_CASHFLOW:
            return slice(self.nb_years, None)
        return slice(0, self.nb_years)

    def value_label(self) -> str:
        """What adjusted_value measures"""
        match self.mode:
            case AdjustmentMode.CASHFLOW:
                return f"Withdrawals of the first {self.nb_years} years"
            case AdjustmentMode.LATE_CASHFLOW:
                return f"Withdrawals after year {self.nb_years}"
        return "Adjusted starting portfolio value"


def adjust_withdrawals(cashflow_df: pd.DataFrame, multiplier: float, adjustment: Adjustment) -> pd.DataFrame:
    """
    Return a copy of cashflow_df where the withdrawals of the years of adjustment.year_slice() are multiplied by
    multiplier. Withdrawals are positive values. Income (negative values) does not change.
    """
    year_slice = adjustment.year_slice()
    adjusted_df = cashflow_df.astype(float)
    adjusted_years_ser = adjusted_df.iloc[year_slice, 0]
    adjusted_df.iloc[year_slice, 0] = adjusted_years_ser.where(adjusted_years_ser <= 0.0, adjusted_years_ser * multiplier)
    return adjusted_df


class MontecarloSimulationDataLoader:
    """
    Load the initial data for the Montecarlo simulation
    """
    def __init__(self, config_manager: ConfigurationManager, capital_model: CapitalModel) -> None:
        self.cashflow_df: pd.DataFrame
        self.initial_holdings_ser: pd.Series
        self.config_manager = config_manager
        self.capital_model = capital_model
        #FYI: we have to use the class name "MontecarloSimulation" rather than __class__.__name__ 
        # self.config = self.config_manager.get_class_config("MontecarloSimulationDataLoader")
        self.config = self.config_manager.get_class_config(self.__class__.__name__)
        self.cross_correlated_rvs_flag = self.config['cross_correlated_rvs_flag']
        self.run_cnt = self.config['run_cnt']
        self.nb_cpu = self.config['nb_cpu']
        self.seed = self.config['seed']
        self.input_directory = config_manager.resolve_path(self.config['input_directory'])
        self.capital_markets_stats = CapitalMarkets(config_manager, capital_model.capital_markets_file_prefix)
        self.portfolio_reader = make_portfolio_reader(capital_model.portfolio_type, self.config)
        # Create a sequence of pseudo-random seeds for the random number generators for each CPU
        self.master_seed_sequence = np.random.SeedSequence(self.seed)
        self._data_loaded = False
        logger.info(f"MontecarloSimulationDataLoader initialized - data loaded")

        return None
    
    def run(self) -> None:
        """Load the data once - the loader is shared by all MontecarloSimulation objects (one per CPU)"""
        if not self._data_loaded:
            self.load_data()
            self._data_loaded = True
        return None

    
    def _load_cashflow_data(self) -> None:
        """Load the cashflow data from the cashflow file and return a Series of cashflows by year"""
        lifeplan_prefix = self.config['lifeplan_file_prefix']
        lifeplan_date_format = self.config['lifeplan_date_format']
        life_plan_file, _ = find_most_recent(str(self.input_directory), lifeplan_prefix, lifeplan_date_format)
        if life_plan_file is None:
            error_exit(f"No {lifeplan_prefix}_<date>.xlsx file found in {self.input_directory}")
        cashflow_data = clean_excel_text(pd.read_excel(life_plan_file, index_col=None, header=None))
        assert isinstance(cashflow_data, pd.DataFrame), "cashflow data must be a pandas DataFrame"
        self.cashflow_df = cast(pd.DataFrame, cashflow_data.T.set_index(0, drop=True))
        self.cashflow_df.columns = ['Cashflow']
        self.cashflow_df.index.name = 'Year'
        self.year_lst = sorted(list(map(int, self.cashflow_df.index))) 
        self.start_year = self.year_lst[0]
        self.end_year = self.year_lst[-1]
        self.nb_years = len(self.year_lst)
        return None
    
    def _load_portfolio_data(self) -> None: 
        """Load the market value of each holding from the most recent portfolio file of the capital model"""
        portfolio_prefix = self.capital_model.portfolio_file_prefix
        portfolio_date_format = self.config['portfolio_date_format']
        portfolio_file, _ = find_most_recent(str(self.input_directory), portfolio_prefix, portfolio_date_format)
        if portfolio_file is None:
            error_exit(f"No {portfolio_prefix}_<date>.xlsx file found in {self.input_directory}")
        logger.info(f"Loading portfolio data from file: {portfolio_file}")
        self.initial_holdings_ser = self.portfolio_reader.read(portfolio_file)
        return None
    
    
    def _initialize_rng_sequence(self) -> list[list[np.random.Generator]]:
        """Initialize the RNG sequence 
        Returns a list of lists of random number generator objects for
        There are nb_cpu lists, each with nb_assets random number generator objects
        """
        seed_cpu_seqs = self.master_seed_sequence.spawn(self.nb_cpu)  # one per CPU   
        nb_assets = len(self.stats_df.index)
        
        rng_sequence = []
        for cpu_seq in seed_cpu_seqs:
            child_seqs = cpu_seq.spawn(nb_assets)  # one per asset
            rngs = [np.random.default_rng(s) for s in child_seqs]
            rng_sequence.append(rngs) # rng_sequence is a nb_cpu list of lists of nb_assets RNGs
        return rng_sequence


    def _initialize_ror_data(self) -> None:
        """Initialize the ror data for the Montecarlo simulation"""
        self.rng_sequence = self._initialize_rng_sequence()  # list of lists of RNGs for computing RoR series
        if self.cross_correlated_rvs_flag: # Each MontecarloSimulation generates its own cross-correlated RoR table - see MontecarloSimulation.run
            logger.info(f"Using cross-correlated RoR series")

        else:         # Use Morningstar stats as is  
            logger.info(f"Using Morningstar stats as is")
            # Make list of asset classes stats and correlations
            self.stats_lst = [(name, mean, stdv) for name, mean, stdv in zip(self.stats_df.index, self.stats_df['Expected Return'], self.stats_df['Standard Deviation'])]
            logger.debug(f"Asset Classes List:\n{self.stats_lst}")
            # Create and set the list of generators
            ror_gen_list_list = []
            for rng_list in self.rng_sequence:  # i.e foreach CPU
                # generate a list of ArrayRandGen objects for each asset class
                gen_list = []
                for (name, mean, stdv), rng in zip(self.stats_lst, rng_list):
                    array_rand_gen = ArrayRandGen(self.config_manager, name, mean, stdv, rng, self.nb_years)
                    logger.debug(f"array_rand_gen (name): {array_rand_gen.name}")
                    gen_list.append(array_rand_gen)
                ror_gen_list_list.append(gen_list)  # ror_gen_list_list is a nb_cpu list of lists of nb_assets RNGs
            self.ror_gen_list_list = ror_gen_list_list
        return None

    def load_data(self) -> None:
        """
        Load the necessary data for the Montecarlo simulation:
        - Load the cashflow data: self.cashflow_df 
        - Load the portfolio data: initial_holdings_ser
        - Load Morningstar stats: self.stats_df and self.corr_df
        - correlated RoR series or ror generators based on cross_correlated_rvs_flag
        """
        # Load the cashflow and set the cashflow series
        self._load_cashflow_data()
        assert isinstance(self.cashflow_df, pd.DataFrame), "cashflow_df must be a pandas DataFrame"
        cashflow_log_df = self.cashflow_df.apply(lambda col: col.map(dollar_str))
        logger.info(f"Cashflow Total Series:\n{cashflow_log_df}")
        self._load_portfolio_data()
        assert isinstance(self.initial_holdings_ser, pd.Series), "initial_holdings_ser must be a pandas Series"
        logger.info(f"Initial Holdings ({self.capital_model.name}):\n{self.initial_holdings_ser.map(dollar_str)}")
        # Align holding stats and correlations to the holdings, in portfolio order - also used by capital_markets_stats to generate correlated RoR
        self.capital_markets_stats.load_capital_markets_stats()
        self.stats_df, self.corr_df = self.capital_markets_stats.match_stats_vs_assets(self.initial_holdings_ser)
        logger.info(f'\nHolding Statistics ({self.capital_model.name})\n{self.stats_df}')
        logger.info(f'\nHolding Correlations ({self.capital_model.name})\n{self.corr_df}')

        # Generate the RoR series for each asset class for each CPU
        # this must be done after the initial asset class series is set
        self._initialize_ror_data()

        # Compute the weighted expected return across all asset classes
        summary_df = pd.DataFrame(index=self.stats_df.index, columns=['Market Value', 'Weight', 'Expected Return', 'Weighted Expected Return'])
        # Set initial_holdings_ser index to be the same as stats_df index so that we can use it in summary_df
        self.initial_holdings_ser.index = self.stats_df.index
        summary_df['Market Value'] = self.initial_holdings_ser
        total_market_value = summary_df['Market Value'].sum()
        summary_df['Weight'] = summary_df['Market Value'].map(lambda x: x / total_market_value) 
        assert abs(float(cast(pd.Series, summary_df['Weight']).sum()) - 1.0) < ROUNDING_ERROR, f"Weights do not sum to 1.0: {summary_df['Weight'].sum()}"  
        summary_df['Expected Return'] = self.stats_df['Expected Return']  # both DF have same index
        summary_df['Weighted Expected Return'] = self.stats_df['Expected Return'].mul(summary_df['Weight'], axis=0) 
        logger.info(f"summary_df after setting Market Value:\n{summary_df}")
        self.overall_weighted_expected_return = float(cast(pd.Series, summary_df['Weighted Expected Return']).sum())
        logger.info(f"Initial Total Market Value: ${total_market_value:,.0f} - Weighted Expected Return: {self.overall_weighted_expected_return:,.2f}%")
        logger.info(f"---- Done loading Initial Data for Montecarlo Simulation ----\n")
        return None


class MontecarloSimulation:
    """
    Run Montecarlo simulation
    :param init_asset: (N,) SERIES of assets allocated by asset class
    :param ror_stats: Namedstuple keyed by asset class name with 2-tuple values
    :param cashflow_ser: Series of yearly withdrawals [or income] for each consecutive age
    :param cnt: Nb of iterations to run the simulation
    :return: [N, cnt] DF with ending amount by asset class for each simulation run

    Each process must initialize randon number generator's seed
    https://bbabenko.github.io/multiprocessing-and-seeded-RNGs/
    """


    def __init__(self, config_manager: ConfigurationManager, mc_data_loader: MontecarloSimulationDataLoader, cpu_idx: int) -> None:
        """
        set_adjustment() selects what the multiplier scales: the starting portfolio (default) or the withdrawals of
        the first N years
        Loads initial holdings - from which we compute the target asset allocation and the starting funds
        Loads the yearly cashflows by age
        Loads a DF of rates of return for each asset class for each year
        Runs the simulation for the number of iterations specified in the configuration
        """
        self.config_manager = config_manager
        self.config = self.config_manager.get_class_config(self.__class__.__name__)
        self.target_end_funds = self.config['target_end_funds']
        self.target_success_rate = self.config['target_success_rate']
        self.re_alloc_error = self.config['re_alloc_error']
        self.Funds_step = self.config['Funds_step']
        self.Discreet_step = self.config['Discreet_step']
        self.Success_threshold = self.config['Success_threshold']
        self.mgt_fee = self.config['mgt_fee']
        self.rebalance_flag = self.config['rebalance_flag']
        self.cpu_idx = cpu_idx
        self.adjustment = Adjustment(AdjustmentMode.ASSETS)

        
        # Load the data from the data loader
        mc_data_loader.run()
        self.run_cnt = mc_data_loader.run_cnt
        self.nb_cpu = mc_data_loader.nb_cpu
        self.cross_correlated_rvs_flag = mc_data_loader.cross_correlated_rvs_flag
        self.seed = mc_data_loader.seed

        self.initial_cashflow_df = mc_data_loader.cashflow_df
        self.cashflow_df = self.initial_cashflow_df
        self.initial_holdings_ser = mc_data_loader.initial_holdings_ser
        self.holdings_ser = self.initial_holdings_ser.copy(deep=True)  # Used when we iterate over starting funds values
        self.initial_pfolio_value = self.initial_holdings_ser.sum()
        self.asset_allocation__ratio_ser = self.initial_holdings_ser.div(self.initial_pfolio_value)  # allocation by holding as a percentage of the total portfolio value
        self.nb_assets = len(self.holdings_ser.index)
        self.overall_weighted_expected_return = mc_data_loader.overall_weighted_expected_return
        self.start_year = mc_data_loader.start_year
        self.end_year = mc_data_loader.end_year
        self.year_lst = mc_data_loader.year_lst
        self.nb_years = mc_data_loader.nb_years
        self.rng_sequence = mc_data_loader.rng_sequence
        if self.cross_correlated_rvs_flag:
            # Generated lazily by run() - i.e. inside the worker process - from this CPU's own seeds
            self.capital_markets_stats = mc_data_loader.capital_markets_stats
            self.correlated_ror: pd.DataFrame | None = None
        else:
            self.initial_ror_gen_list_list =  mc_data_loader.ror_gen_list_list

        # Initialize the data for the simulation
        self.multiplier = 1.0
        self.initialize_data()
        return None

    def set_adjustment(self, adjustment: Adjustment, multiplier: float) -> None:
        """Select what the multiplier scales and its value - initialize_data() applies them"""
        self.adjustment = adjustment
        self.multiplier = multiplier
        return None

    def initialize_data(self) -> None:
        """Reinitialize the data for a new simulation run
        """
        # Scale the initial asset classes or the first years of withdrawals by the multiplier
        self.busted_years = []
        self.busted_cnt = 0
        self.holdings_ser = self.initial_holdings_ser.copy(deep=True)
        self.cashflow_df = self.initial_cashflow_df
        match self.adjustment.mode:
            case AdjustmentMode.ASSETS:
                self.holdings_ser = self.holdings_ser.mul(self.multiplier, axis=0)
                logger.debug(f"multiplier = {self.multiplier:.2f} - portfolio value after reinitialization: {self.holdings_ser.sum():,.0f}")
                assert abs(self.holdings_ser.sum() - self.initial_pfolio_value * self.multiplier) < ROUNDING_ERROR, \
                    f"Holdings sum does not match initial portfolio value: {self.holdings_ser.sum():,.2f} != {self.initial_pfolio_value * self.multiplier:,.2f}"
            case AdjustmentMode.CASHFLOW | AdjustmentMode.LATE_CASHFLOW:
                self.cashflow_df = adjust_withdrawals(self.initial_cashflow_df, self.multiplier, self.adjustment)
                logger.debug(f"multiplier = {self.multiplier:.2f} - {self.adjustment.value_label()} adjusted")
        self.final_result_df = pd.DataFrame(index=self.holdings_ser.index, columns=range(self.run_cnt))

        if self.cross_correlated_rvs_flag:
            self.correlated_ror_cursor = 0
        else:
            self.ror_gen_list_list = self.initial_ror_gen_list_list.copy()

        return None

    def initialize_data_for_riskless_ror(self, riskless_ror: float) -> None:
        """Initialize the data for a new simulation run with a riskless RoR - ie. all asset classes have the same RoR with stddev = 0
        This estabilishes a baseline of how well the portfolio will perform since it is not subject to market volatility
        @param riskless_ror: the riskless RoR - ie. the RoR of the single asset
        @return: None
        """
        self.riskless_ror = riskless_ror
        # Only 1 asset with Market Value equal to the total portfolio value
        self.holdings_ser = pd.Series([self.initial_pfolio_value], index=["Single Asset"], name="Market Value")
        self.rebalance_flag = False  # needed so that we don't use initial_holdings_ser for rebalancing
        self.cross_correlated_rvs_flag = False
        self.run_cnt = 1  # since stddev = 0, we only need to run 1 iteration
        self.ror_gen_list = [ArrayRandGen(self.config_manager, "Single Asset", riskless_ror, 0.0, self.rng_sequence[0][0], self.nb_years)]
        logger.info(f"initialize_data_for_riskless_ror:length of ror_gen_list: {len(self.ror_gen_list)}")
        self.busted_years = []
        self.busted_cnt = 0
        self.final_result_df = pd.DataFrame(index=self.holdings_ser.index, columns=range(self.run_cnt))
        return None

    def set_run_cnt(self, run_cnt: int) -> None:
        """Set the number of iterations to run the simulation"""
        self.run_cnt = run_cnt
        return None


    def mk_ror_df(self) -> pd.DataFrame:
        """
        Generate a new dataframe of RoR for one iteration
        generated by the generators in self.ror_gen_list or by a slice of the correlated_ror dataframe
        :return: pd.DataFrame with row as asset classes and columns as ages - indexed to the initial holdings_ser index

        Note: ArrayRandGen returns multipliers - ie. (1 + 0.01 * ror)
        """
        if self.cross_correlated_rvs_flag:  # Use the correlated_ror dataframe directly
            assert self.correlated_ror is not None, "correlated_ror must be generated before use - see run()"
            # Make sure the correlated_ror dataframe exists has at least nb_years columns
            col_start = self.correlated_ror_cursor
            col_end = col_start + self.nb_years  
            if self.correlated_ror.shape[1] < col_end:
                error_exit(f"correlated_ror dataframe has less than nb_years columns: {self.correlated_ror.shape[1]} < {col_end}")
            # return the first nb_years columns of the correlated_ror dataframe and strip them from the self.correlated_ror dataframe
            ror_df = self.correlated_ror.iloc[:, col_start:col_end].copy(deep=True)
            # set the columns to the year_lst 
            ror_df.columns = self.year_lst
            self.correlated_ror_cursor = col_end
            return ror_df
        else:  # Use ArrayRandGen to generate the RoR series
            ror_df = pd.DataFrame(index=self.holdings_ser.index, columns=self.year_lst)
            ror_gen_list = self.ror_gen_list_list[self.cpu_idx]
            for gener in  ror_gen_list:
                # generator returns a list which contains the list of values for each age
                name = gener.name  # get the asset class name from the generator
                # generator returns a list of ror values for each age - total nb_years values
                new_ror_values = list[float](next(gener))
                logger.debug(f"name: {name}:\n{new_ror_values}")
                ror_df.loc[name] = pd.Series(new_ror_values, index=self.year_lst)  # ror_lst has nb_years for this asset class
            return ror_df  # DF with row as asset classes and columns as ages



    def run_one_iter(self) -> tuple[pd.Series, bool, int]:
        """Run one iteration of the simulation
        Calls mk_ror_df() to generate a new RoR series
        """
        portfolio_ser = pd.Series(self.holdings_ser).copy(deep=True)
        # logger.info(f"portfolio value at start of iteration: {portfolio_ser.sum():,.2f}")

        busted_flag = False
        busted_year = self.end_year + 1
        # Generate a new array of rate of returns for all ages and each asset class

    
        ror_df = self.mk_ror_df()
        if DEBUG_FLAG:
            # Compute the mean and stddev of the ror_df
            summary_df = pd.DataFrame(index=ror_df.index, columns=['Mean', 'StdDev'])
            summary_df['Mean'] = 100*(-1+ror_df.mean(axis=1))
            summary_df['StdDev'] = 100*ror_df.std(axis=1)
            logger.info(f"RoR summary_df:\n{summary_df}")

        cashflow_lst = list[float](self.cashflow_df.iloc[:, 0])  # get the cashflow values for each year as a list
        for yr, cashflow_val in zip(self.year_lst, cashflow_lst):
            ror_lst = list[float](ror_df[yr])
            # print(f"portfolio_ser: {portfolio_ser}")
            new_portfolio_ser, busted_flag = self.run_one_year(portfolio_ser, ror_lst, cashflow_val)
            if busted_flag:
                busted_year = yr
                break  # Stop iterating over yr when we bust out
            else:
                portfolio_ser = new_portfolio_ser
        return portfolio_ser, busted_flag, busted_year

    def run_one_year(self, portfolio_ser: pd.Series, ror_lst: list[float], cashflow_val: float) -> tuple[pd.Series, bool]:
        """Run one year of the simulation
        Note the order of operations is important 

        1. Compute the returns for the year
        2. Compute the management fee based on the portfolio value
        3. Subtract the management fee and the cashflow from the portfolio value - this can make the total portfolio value negative
        4. Determine if the portfolio is busted (negative total) - if so, return the busted flag (true)  
        5. If the portfolio is not busted, rebalance the portfolio based on rebalance flag, and
        return the portfolio and the busted flag (false)

        Note: cashflow_val is positive if it is a cashflow going out, and negative if it is a cashflow coming in
        mgt_fee is a positive value that will be subtracted from the portfolio value
        """
        # print(f"pfolio_ser before year: {portfolio_ser}")
        # print(f"ror_lst: {ror_lst}")
        pfolio_ser = portfolio_ser.mul(ror_lst, axis=0)  # add the returns to the portfolio
        pfolio_value = pfolio_ser.sum()  # always positive - RoR cannot be > 100%
        management_fee_value = pfolio_value * self.mgt_fee
        wdrwl_value = - cashflow_val - management_fee_value  # money going out
        adjusted_pfolio_value = pfolio_value + wdrwl_value

        if adjusted_pfolio_value <= 0.0:  # withdrawls are greater than the portfolio value
            pfolio_ser = pfolio_ser * adjusted_pfolio_value / pfolio_value
            return pfolio_ser, True  # Busted - note pfolio_ser is not updated
        else:
            # Rebalance the portfolio based on rebalance flag
            if self.rebalance_flag:
                pfolio_ser = self.initial_holdings_ser.mul(adjusted_pfolio_value / self.initial_pfolio_value, axis=0)
            else:
                pfolio_ser = pfolio_ser.mul(adjusted_pfolio_value / pfolio_value, axis=0)
            return pfolio_ser, False


    def generate_correlated_ror(self) -> None:
        """Generate this CPU's cross-correlated RoR table (run_cnt simulations x nb_years) from its own seeds"""
        self.capital_markets_stats.set_nb_smpl(self.run_cnt * self.nb_years)
        self.correlated_ror = self.capital_markets_stats.generate_correlated_ror(self.rng_sequence[self.cpu_idx])
        logger.debug(f"CPU {self.cpu_idx} - correlated RoR multipliers:\n{self.correlated_ror}")
        return None

    def run(self) -> tuple[pd.Series, dict, int]:
        if self.cross_correlated_rvs_flag and self.correlated_ror is None:
            self.generate_correlated_ror()
        self.busted_years = []
        self.busted_cnt = 0
        self.final_result_df = pd.DataFrame(index=self.holdings_ser.index, columns=range(self.run_cnt))
        for itr in range(self.run_cnt):
            final_portfolio_ser, busted_flag, busted_year = self.run_one_iter()
            self.final_result_df[itr] = final_portfolio_ser
            if busted_flag:
                self.busted_cnt += 1
                self.busted_years.append(busted_year)

        # create a series for the final portfolio values
        final_result_series = self.final_result_df.sum(axis=0)
        logger.debug(f"final_result_series:\n{final_result_series.map(dollar_str)}")
        # compute the average by asset class (rows  )
        average_by_asset_class = self.final_result_df.mean(axis=1)
        logger.debug(f"result average_by_asset_class:\n{average_by_asset_class.map(dollar_str)}")

        # Create a dict that counts the number of busted ages
        busted_years_dict = dict(collections.Counter(self.busted_years))
        return final_result_series, busted_years_dict, self.busted_cnt

def main(cmd_line: list[str]) -> None:
    config_manager = ConfigurationManager(cmd_line)
    capital_model = CapitalModelLoader(config_manager).select_models()[0]  # first model - or the one set by --capm
    mc_data_loader = MontecarloSimulationDataLoader(config_manager, capital_model)
    montecarlo_simulation = MontecarloSimulation(config_manager, mc_data_loader, 0)  # cpu_idx = 0
    # Run the simulation with a riskless RoR -> find the minimum portfolio value that will still be successful
    keep_running_flag = True 
    initial_funds = montecarlo_simulation.initial_pfolio_value
    new_pfolio_value = initial_funds
    pfolio_value_step_mult = 5e-2  # 5% 
    successfull_pfolio_value = initial_funds
    while keep_running_flag:
        montecarlo_simulation.initialize_data_for_riskless_ror(montecarlo_simulation.overall_weighted_expected_return)
        final_result_series, busted_years_dict, busted_cnt = montecarlo_simulation.run()
        logger.info(f"Riskless RoR - seeking minimum portfolio value: Final Result Series:\n{final_result_series.map(dollar_str)}")
        # logger.info(f"Busted Count: {busted_cnt} - Confidence Level: {100.0 * (montecarlo_simulation.run_cnt - busted_cnt) / montecarlo_simulation.run_cnt:.2f}%")
        if busted_cnt > 0: # there is only one iteration
            logger.info(f"Busted Ages Dict:\n{busted_years_dict}")
            keep_running_flag = False  
        else:
            successfull_pfolio_value = new_pfolio_value
            new_pfolio_value -= pfolio_value_step_mult * initial_funds  # decrease the portfolio value by the step multiplier
            montecarlo_simulation.initial_pfolio_value = new_pfolio_value
            logger.info(f"New portfolio value: ${new_pfolio_value:,.0f}\n")
    logger.info(f"Riskless RoR: Portfolio Weighted RoR: {montecarlo_simulation.overall_weighted_expected_return:,.2f}% - Original portfolio value: ${initial_funds:,.0f} - Minimal portfolio value: ${successfull_pfolio_value:,.0f}")
    
    # Reset the portfolio value to the initial value
    montecarlo_simulation.initial_pfolio_value = initial_funds
    logger.info(f"Resetting portfolio value to initial value: ${montecarlo_simulation.initial_pfolio_value:,.0f}\n")

    # Run the simulation with a riskless RoR -> find the minimum RoR value that will still be successful, with the portfolio value held constant
    keep_running_flag = True 
    initial_ror = montecarlo_simulation.overall_weighted_expected_return
    montecarlo_simulation.initial_pfolio_value = initial_funds
    new_ror = initial_ror
    ror_step = 1e-2  # 1% 
    successfull_ror = initial_ror
    while keep_running_flag:
        montecarlo_simulation.initialize_data_for_riskless_ror(new_ror)
        final_result_series, busted_years_dict, busted_cnt = montecarlo_simulation.run()
        logger.info(f"Riskless RoR - seeking minimum RoR: Final Result Series:\n{final_result_series.map(dollar_str)}")
        # logger.info(f"Busted Count: {busted_cnt} - Confidence Level: {100.0 * (montecarlo_simulation.run_cnt - busted_cnt) / montecarlo_simulation.run_cnt:.2f}%")
        if busted_cnt > 0: # there is only one iteration
            logger.info(f"Busted Ages Dict:\n{busted_years_dict}")
            keep_running_flag = False  
        else:
            successfull_ror = new_ror
            new_ror -= ror_step * initial_ror  # decrease the RoR by the step
            logger.info(f"New RoR: {new_ror:,.2f}%\n")
    logger.info(f"Riskless RoR: Initial portfolio value: ${montecarlo_simulation.initial_pfolio_value:,.0f} - Portfolio Weighted RoR: {montecarlo_simulation.overall_weighted_expected_return:,.2f}% - Successfull RoR: {successfull_ror:,.2f}%")


    return None

    # FIXME Need to properly reinitialize the data for the test below

    final_result_series, busted_years_dict, busted_cnt = montecarlo_simulation.run()
    if montecarlo_simulation.run_cnt <= 50:
        logger.info(f"Final Result Series:\n{final_result_series.map(dollar_str)}")
    else:
        logger.info(f"Final Result Series stats: {final_result_series.describe()}")
    logger.info(f"Busted Count: {busted_cnt} - Confidence Level: {100.0 * (montecarlo_simulation.run_cnt - busted_cnt) / montecarlo_simulation.run_cnt:.2f}%")
    if busted_cnt > 0:
        logger.info(f"Busted Ages Dict:\n{busted_years_dict}")
    return None

if __name__ == "__main__":
    main(sys.argv)
    sys.exit("---\nDone!")
