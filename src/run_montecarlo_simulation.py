#!/Users/bfraenkel/Documents/Code/Financial_Plan/.venv/bin/python3

"""
Runs Monte Carlo simulations to determine the likelihood that a given investment strategy will succeed, based on the
projected lifetime cashflows.
Iteratively adjusts either the starting funds, the withdrawals of the first N years, or the withdrawals after the
first N years, in order to meet the target level of confidence. adjustment_modes and cashflow_adjust_years in
[RunMontecarloSimulation] select the adjustments: 'assets' runs once, 'cashflow' and 'late_cashflow' run once for each N
in cashflow_adjust_years - see CashflowAdjuster.
Classes:  Asset_Model, Cashflow and Monte_Carlo

At the end, logs a summary table and a table of all simulation runs, and saves both to an Excel file in
results_directory - with the same timestamp as the log file.

By default, runs each capital markets model in [CapitalModelLoader.models] (Morningstar, JPM, Cross_Corr), one after
the other, with each adjustment, and logs a summary table. Each model loads its data and starts its worker processes
once: all its adjustments use them. --capm <model> runs one model only.
Before any simulation starts, the program stops if a model's mapped input is older than the newest Positions file.

Inputs - in ../Data: use find_most_recent helper function to find the most recent file
- Portfolio: by asset class (portfolio_by_Asset_class_YYYY_MM_DD.xlsx) or by ticker (Positions_YYYY_MM_DD.xlsx)
- Cashflows: WFA_life_plan_YYYY_MM_DD.xlsx
- Capital markets statistics of each model (expected return, standard deviation, correlation)
- Monte Carlo simulation parameters (e.g. number of simulations, confidence level, etc.)
"""

# FYI: CONVENTION: all percentage values are stored as float numbers: e.g. 10% is stored as 0.1 and not 10.0 - the
#  helper function pct_str displays these numbers nicely as a string i.e. 0.1 -> "10.00%"
#  Constants representing percentages are written as 10e-2 -> 10% -> 0.1

# FYI: CONVENTION: all financial amounts are stored as positive / negative values for credit/liability -> this means
#  they are always added (no subtraction)

import datetime as dt
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from custom_logger import (LOG_FILE_TIMESTAMP_FORMAT, custom_logger as logger, log_blank_line, log_file_path,
                           session_log_path, setup_logger)
from excel_utilities import format_worksheet
from openpyxl.styles import PatternFill
from configuration_manager_class import ConfigurationManager
from capital_model_class import CapitalModel, CapitalModelLoader
from montecarlo_simulation_class import (CASHFLOW_MODES, Adjustment, AdjustmentMode, MontecarloSimulation,
                                          MontecarloSimulationDataLoader, adjust_withdrawals)
from simulation_worker_class import SimulationWorker
from utilities import error_exit, git_version, print_elapsed_time
from collections import Counter

SUMMARY_COLUMNS = {'model': 'Model', 'adjustment': 'Adjustment', 'nb_iter': 'Iterations',
                   'initial_confidence_level': 'Initial Confidence %', 'multiplier': 'Multiplier',
                   'adjusted_value': 'Adjusted Value', 'final_confidence_level': 'Final Confidence %',
                   'status': 'Status'}
RUN_COLUMNS = {'model': 'Model', 'adjustment': 'Adjustment', 'iteration': 'Iteration', 'multiplier': 'Multiplier',
               'adjusted_value': 'Adjusted Value', 'confidence_level': 'Confidence %', 'busted_cnt': 'Busted',
               'run_cnt': 'Runs'}
SUMMARY_SHEET = "Summary"
RUNS_SHEET = "All Runs"
DOLLAR_FORMATTER = '${:,.0f}'.format
TARGET_REACHED_COLOR = "C6EFCE"  # light green - Excel "Good" style
TARGET_REACHED_FILL = PatternFill(fill_type="solid", start_color=TARGET_REACHED_COLOR, end_color=TARGET_REACHED_COLOR)
MULTIPLIER_FORMATTER = '{:.3f}'.format  # the multiplier steps are 0.025
# Why the iterations of one adjustment stopped
STATUS_TARGET_REACHED = "Target reached"
# Assets: the multiplier must go below zero. Cashflow: the target fails at the largest reduction of the withdrawals.
STATUS_UNREACHABLE = "Unreachable"
STATUS_MAX_ITER = "Max iterations"
MULTIPLIER_DECIMALS = 6  # round the multiplier steps - so 0.8 + 8 * 0.025 is exactly 1.0
pd.options.display.float_format = '{:,.2f}'.format  # Display 2 decimal places and commas for floats

@dataclass
class ModelResult:
    """Result of the simulation of one capital markets model with one adjustment - one row of the summary table"""
    model: str
    adjustment: str
    nb_iter: int
    initial_confidence_level: float  # portfolio and cashflow 'as is' - multiplier is 1.0
    multiplier: float  # multiplier of the last run
    adjusted_value: float  # starting portfolio value, or total withdrawals of the first N years, at that multiplier
    final_confidence_level: float  # confidence level of the last run
    status: str  # STATUS_TARGET_REACHED, STATUS_UNREACHABLE or STATUS_MAX_ITER


@dataclass
class SimulationRun:
    """One simulation run - one row of the table of all runs"""
    model: str
    adjustment: str
    iteration: int  # number of the run in its adjustment - starts at 1
    multiplier: float
    adjusted_value: float  # starting portfolio value, or total withdrawals of the first N years, at that multiplier
    confidence_level: float
    busted_cnt: int
    run_cnt: int


def make_adjustments(config: dict) -> list[Adjustment]:
    """Make the list of adjustments from adjustment_modes and cashflow_adjust_years"""
    try:
        mode_lst = [AdjustmentMode(mode) for mode in config['adjustment_modes']]
    except ValueError as exc:
        error_exit(f"adjustment_modes: {exc} - valid modes: {[mode.value for mode in AdjustmentMode]}")
    adjustment_lst = []
    for mode in mode_lst:
        if mode == AdjustmentMode.ASSETS:
            adjustment_lst.append(Adjustment(mode))
            continue
        if not config['cashflow_adjust_years']:  # CASHFLOW_MODES
            error_exit("cashflow_adjust_years: the list is empty")
        for nb_years in config['cashflow_adjust_years']:
            if not isinstance(nb_years, int) or nb_years < 1:
                error_exit(f"cashflow_adjust_years: {nb_years!r} is not a positive integer")
            adjustment_lst.append(Adjustment(mode, nb_years))
    return adjustment_lst


def make_cashflow_years_lst(adjustment_lst: list[Adjustment]) -> list[int]:
    """The values of N of the cashflow adjustments - cashflow_adjust_years, in order and without duplicates"""
    return list(dict.fromkeys(adjustment.nb_years for adjustment in adjustment_lst if adjustment.mode in CASHFLOW_MODES))


class RunMontecarloSimulation:
    """
    Run the Montecarlo simulation of one capital markets model
    Loads the data and starts the worker processes once - start_adjustment() selects the adjustment to run
    """
    def __init__(self, config_manager: ConfigurationManager, capital_model: CapitalModel) -> None:
        self.capital_model = capital_model
        self.adjustment = Adjustment(AdjustmentMode.ASSETS)
        self.data_loader = MontecarloSimulationDataLoader(config_manager, capital_model)
        self.config_manager = config_manager
        self.config = self.config_manager.get_class_config(self.__class__.__name__)
        self.cross_correlated_rvs_flag = self.config['cross_correlated_rvs_flag']
        self.run_cnt = self.config['run_cnt']
        self.nb_cpu = self.config['nb_cpu']
        self.multiplier = 1.0
        self.delta_multiplier = self.config['delta_multiplier']
        self.target_confidence_level = self.config['target_confidence_level'] 
        self.confidence_level_tolerance = self.config['confidence_level_tolerance']
        self.prev_delta_confidence_level = 0.0  # distance from the target of the previous run - 0.0: no previous run
        self.prev_multiplier = 1.0
        self.prev_confidence_level = 0.0
        self.result_multiplier = 1.0  # the run that analyze_results() keeps as the result
        self.result_confidence_level = 0.0
        self.status = STATUS_MAX_ITER  # analyze_results() changes it when the iterations stop before max_iter
        self.nb_iter = 0  # number of runs - incremented by evaluate()
        self.iteration = 0  # number of runs of the current adjustment - all modes
        self.simulation_run_lst: list[SimulationRun] = []  # every run of every adjustment
        self.worker_list: list[SimulationWorker] = []
        self.simul_run_cnt = int(round(self.run_cnt / self.nb_cpu, 0))  # number of simulations to run on each CPU
        self.run_cnt = self.simul_run_cnt * self.nb_cpu  # total number of simulations to run
        logger.info(f"Run count: {self.run_cnt} - Number of CPUs: {self.nb_cpu} - Number of simulations to run on each CPU: {self.simul_run_cnt}")
        for cpu_idx in range(self.nb_cpu):
            mc_sim = MontecarloSimulation(self.config_manager, self.data_loader, cpu_idx)
            mc_sim.set_run_cnt(self.simul_run_cnt)
            self.initial_pfolio_value = mc_sim.initial_pfolio_value
            # One long-lived process per CPU (also when nb_cpu == 1) - keeps its simulation (and RoR table) across
            # iterations, and starts every iteration from the same random-number state
            self.worker_list.append(SimulationWorker(mc_sim, self.config_manager.prog_name, log_file_path()))
        self.initial_cashflow_df = self.data_loader.cashflow_df
        self.nb_plan_years = self.data_loader.nb_years

        return

    def start_adjustment(self, adjustment: Adjustment) -> None:
        """Select the adjustment of the next runs and reset the iteration state - multiplier 1.0"""
        self.adjustment = adjustment
        self.multiplier = 1.0
        self.prev_delta_confidence_level = 0.0  # distance from the target of the previous run - 0.0: no previous run
        self.prev_multiplier = 1.0
        self.prev_confidence_level = 0.0
        self.result_multiplier = 1.0  # the run that analyze_results() keeps as the result
        self.result_confidence_level = 0.0
        self.status = STATUS_MAX_ITER
        self.nb_iter = 0
        self.iteration = 0
        return None

    def adjusted_value(self, multiplier: float) -> float:
        """Starting portfolio value, or total of the adjusted withdrawals, at this multiplier"""
        if self.adjustment.mode in CASHFLOW_MODES:
            adjusted_df = adjust_withdrawals(self.initial_cashflow_df, multiplier, self.adjustment)
            withdrawals_ser = adjusted_df.iloc[self.adjustment.year_slice(), 0]
            return float(withdrawals_ser.clip(lower=0.0).sum())
        return self.initial_pfolio_value * multiplier


    def reinitialize_data(self, new_multiplier: float) -> None:
        # Each worker applies the multiplier at the start of its next iteration
        self.multiplier = new_multiplier
        logger.debug(f"Reinitializing data for {self.nb_cpu} CPUs: multiplier: {self.multiplier:,.3f}")
        return None

    def close(self) -> None:
        """Stop the worker processes"""
        for worker in self.worker_list:
            worker.close()
        return None

    def run(self) -> None:
        """Run the Montecarlo simulation"""
        log_blank_line()
        logger.info(f"Simulation: CAPM: {self.capital_model.name} - Adjustment: {self.adjustment} - "
                    f"Multiplier: {self.multiplier:.3f} - Runs: {self.run_cnt} - CPUs: {self.nb_cpu} - "
                    f"Cross-correlated RoR: {self.cross_correlated_rvs_flag}")

        # Start all workers first so they run in parallel, then collect their results
        for worker in self.worker_list:
            worker.submit(self.adjustment, self.multiplier)
        result_list: list[tuple[pd.Series, dict, int]] = [worker.result() for worker in self.worker_list]
        # Each simulation run produces (1) a [m, N] DF of resulting assets DF and (2) a [N,] series of final ages
        final_result_series_list = [x[0] for x in result_list]
        busted_years_dict_list = [x[1] for x in result_list]
        busted_cnt_list = [x[2] for x in result_list]
        # Concatenate the final result series into a single series
        self.final_result_series = pd.concat(final_result_series_list, ignore_index=True)
        # Aggregate the busted ages dict into a single dict
        self.busted_years_dict = sum((Counter(d) for d in busted_years_dict_list), Counter())
        self.busted_cnt = sum(busted_cnt_list)

        return None

    def _update_confidence_level(self) -> None:
        """Compute the confidence level of the last run and record the run"""
        self.confidence_level = 100.0 *  (self.run_cnt - self.busted_cnt) / self.run_cnt
        self.busted_years_dict = dict(sorted(self.busted_years_dict.items(), key=lambda item: item[0]))
        self.iteration += 1
        self.simulation_run_lst.append(SimulationRun(
            model=self.capital_model.name, adjustment=str(self.adjustment), iteration=self.iteration,
            multiplier=self.multiplier, adjusted_value=self.adjusted_value(self.multiplier),
            confidence_level=self.confidence_level, busted_cnt=self.busted_cnt, run_cnt=self.run_cnt))
        return None

    def evaluate(self, multiplier: float) -> float:
        """Run the simulation at this multiplier and return its confidence level"""
        self.reinitialize_data(multiplier)
        self.run()
        self.nb_iter += 1
        self._update_confidence_level()
        self.display_results()
        return self.confidence_level

    def analyze_results(self) -> tuple[bool,float, float]:
        """Analyze the results of the Montecarlo simulation and adjust the assets multiplier"""
        self._update_confidence_level()
        self.display_results()
        self.result_multiplier, self.result_confidence_level = self.multiplier, self.confidence_level

        delta_confidence_level = self.confidence_level - self.target_confidence_level
        if abs(delta_confidence_level) <= self.confidence_level_tolerance:
            keep_running = False
            self.status = STATUS_TARGET_REACHED
        elif self.prev_delta_confidence_level * delta_confidence_level < 0:
            # The target is between this run and the previous run: keep the run that meets the target
            keep_running = False
            self.status = STATUS_TARGET_REACHED
            if delta_confidence_level < 0:
                self.result_multiplier, self.result_confidence_level = self.prev_multiplier, self.prev_confidence_level
        else:
            keep_running = True

        if keep_running:
            self.prev_delta_confidence_level = delta_confidence_level
            self.prev_multiplier, self.prev_confidence_level = self.multiplier, self.confidence_level
            # Delta positive -> reduce assets multiplier
            new_multiplier = self.multiplier - np.sign(delta_confidence_level) * self.delta_multiplier
            if new_multiplier < 0.0:
                # Keep the multiplier of the last run - its results are the final results
                keep_running = False
                self.status = STATUS_UNREACHABLE
                logger.warning(f"{self.adjustment}: target confidence level {self.target_confidence_level:.2f}% is unreachable - "
                               f"the multiplier must be less than zero. Continue with the next adjustment.")
            else:
                self.multiplier = new_multiplier
                logger.info(f"Delta confidence level: {delta_confidence_level:.2f} - New {self.adjustment} multiplier: {self.multiplier:.3f}\n")

        return keep_running, self.multiplier, self.confidence_level

    def display_results(self) -> None:
        """Display the results of the Montecarlo simulation"""
        logger.info(f"{self.adjustment} multiplier: {self.multiplier:.3f} -- {self.adjustment.value_label()}: ${self.adjusted_value(self.multiplier):,.0f} - Confidence Level: {self.confidence_level:.2f}%")
        return None

def run_assets_adjustment(simulation_runner: RunMontecarloSimulation) -> ModelResult:
    """Adjust the starting portfolio of one capital markets model until it reaches the target confidence level"""
    adjustment = Adjustment(AdjustmentMode.ASSETS)
    capital_model = simulation_runner.capital_model
    logger.info(f"==== Capital model: {capital_model.name} - Adjustment: {adjustment} ====")
    simulation_runner.start_adjustment(adjustment)

    nb_iter = 0
    keep_running = True
    initial_confidence_level = 0.0 # Confidence level for portfolio 'as is' - multiplier is 1.0
    while keep_running:
        logger.info(f"Starting iteration {nb_iter + 1}")
        simulation_runner.run()
        keep_running, multiplier, confidence_level = simulation_runner.analyze_results()
        if nb_iter == 0:
            initial_confidence_level = confidence_level
        nb_iter += 1
        if nb_iter >= simulation_runner.config['max_iter']:
            keep_running = False
        if keep_running:
            simulation_runner.reinitialize_data(multiplier)

    # The result is the run that analyze_results() keeps - not always the last run
    result_multiplier = simulation_runner.result_multiplier
    result_confidence_level = simulation_runner.result_confidence_level
    adjusted_value = simulation_runner.adjusted_value(result_multiplier)
    log_blank_line()
    logger.info(f"{capital_model.name} - {adjustment}: done after {nb_iter} iterations")
    logger.info(f"Initial confidence level (multiplier: 1.0): {initial_confidence_level:.2f}%")
    logger.info(f"Final results: {adjustment} multiplier: {result_multiplier:.3f} -- {adjustment.value_label()}: "
                f"${adjusted_value:,.0f} - Confidence Level: {result_confidence_level:.2f}%")
    return ModelResult(model=capital_model.name, adjustment=str(adjustment), nb_iter=nb_iter,
                       initial_confidence_level=initial_confidence_level, multiplier=result_multiplier,
                       adjusted_value=adjusted_value, final_confidence_level=result_confidence_level,
                       status=simulation_runner.status)


class CashflowAdjuster:
    """
    Find, for each N, the highest multiplier of the adjusted withdrawals that meets the target. The mode selects the
    adjusted withdrawals: the first N years (CASHFLOW) or the years after the first N years (LATE_CASHFLOW).
    A multiplier meets the target when its confidence level is at least target_confidence_level - confidence_level_tolerance.
    The multiplier cannot be less than 1 - max_cashflow_adjustment (the floor).

    For each N:
    1. Run at 100%. If it meets the target, increase the multiplier step by step while it meets the target.
    2. If not, run at the floor. If the floor fails, the target is unreachable for this N.
    3. If the floor meets the target, increase the multiplier step by step - below 100% - while it meets the target.
    When no N of cashflow_adjust_years meets the target, try values of N that adjust more years until one N meets it:
    CASHFLOW: max(N) + 1, max(N) + 2, ... up to the length of the plan. LATE_CASHFLOW: min(N) - 1, min(N) - 2, ... down to 1.
    LATE_CASHFLOW only: when max(N) meets the target, try max(N) + 1, max(N) + 2, ... - fewer adjusted years - to find
    the largest N that meets the target.
    """
    def __init__(self, runner: RunMontecarloSimulation, mode: AdjustmentMode) -> None:
        """runner: the simulation of one capital markets model - every N runs on it. mode: one of CASHFLOW_MODES"""
        self.runner = runner
        self.mode = mode
        self.capital_model = runner.capital_model
        self.nb_plan_years = runner.nb_plan_years
        config = runner.config
        max_cashflow_adjustment = config['max_cashflow_adjustment']
        if not 0.0 <= max_cashflow_adjustment < 1.0:
            error_exit(f"max_cashflow_adjustment: {max_cashflow_adjustment!r} must be at least 0 and less than 1")
        self.min_multiplier = round(1.0 - max_cashflow_adjustment, MULTIPLIER_DECIMALS)
        self.delta_multiplier = config['delta_multiplier']
        self.min_confidence_level = config['target_confidence_level'] - config['confidence_level_tolerance']
        self.max_iter = config['max_iter']

    def meets_target(self, confidence_level: float) -> bool:
        return confidence_level >= self.min_confidence_level

    def run(self, nb_years_lst: list[int]) -> list[ModelResult]:
        """
        Search each N of nb_years_lst. If none meets the target, add the first N - that adjusts more years - that
        meets it, or, if none meets it, the last N tried.
        LATE_CASHFLOW: if max(N) meets the target, add the largest N above it that meets the target.
        """
        result_dict = {nb_years: result for nb_years in nb_years_lst if (result := self.search(nb_years)) is not None}
        result_lst = list(result_dict.values())
        if any(result.status != STATUS_UNREACHABLE for result in result_lst):
            max_years_result = result_dict.get(max(nb_years_lst))
            if self.mode == AdjustmentMode.LATE_CASHFLOW and max_years_result is not None \
                    and max_years_result.status != STATUS_UNREACHABLE:
                largest_result = self._find_largest_late_years(max(nb_years_lst))
                if largest_result is not None:
                    result_lst.append(largest_result)
            return result_lst

        logger.info(f"{self.capital_model.name} - {self.mode}: no value of cashflow_adjust_years meets the target - "
                    f"adjust more years")
        last_result: ModelResult | None = None
        for nb_years in self._more_years_range(nb_years_lst):
            last_result = self.search(nb_years)
            if last_result is not None and last_result.status != STATUS_UNREACHABLE:
                result_lst.append(last_result)
                return result_lst
        logger.warning(f"{self.capital_model.name} - {self.mode}: the target is unreachable for every number of years")
        if last_result is not None:
            result_lst.append(last_result)
        return result_lst

    def _find_largest_late_years(self, nb_years: int) -> ModelResult | None:
        """
        Try N = nb_years + 1, nb_years + 2, ... - fewer adjusted years - while N meets the target
        Return the result of the largest N that meets the target - None if nb_years + 1 does not meet it
        """
        logger.info(f"{self.capital_model.name} - {self.mode}: {nb_years} years meets the target - "
                    f"find the largest number of years that meets it")
        largest_nb_years = nb_years
        largest_result: ModelResult | None = None
        for next_nb_years in range(nb_years + 1, self.nb_plan_years + 1):
            result = self.search(next_nb_years)
            if result is None or result.status == STATUS_UNREACHABLE:
                break
            largest_nb_years, largest_result = next_nb_years, result
        logger.info(f"{self.capital_model.name} - {self.mode}: largest number of years that meets the target: {largest_nb_years}")
        return largest_result

    def _more_years_range(self, nb_years_lst: list[int]) -> range:
        """Values of N that adjust more years than every N of nb_years_lst - the closest first"""
        if self.mode == AdjustmentMode.LATE_CASHFLOW:
            return range(min(nb_years_lst) - 1, 0, -1)
        return range(max(nb_years_lst) + 1, self.nb_plan_years + 1)

    def search(self, nb_years: int) -> ModelResult | None:
        """
        Find the highest multiplier of the adjusted withdrawals that meets the target
        Return None when the adjusted years have no withdrawals - nothing to adjust
        """
        adjustment = Adjustment(self.mode, nb_years)
        logger.info(f"==== Capital model: {self.capital_model.name} - Adjustment: {adjustment} ====")
        runner = self.runner
        runner.start_adjustment(adjustment)
        if runner.adjusted_value(1.0) <= 0.0:
            logger.warning(f"{self.capital_model.name} - {adjustment}: no withdrawals to adjust - skipped")
            return None
        initial_confidence_level = runner.evaluate(1.0)
        if self.meets_target(initial_confidence_level):
            multiplier, confidence_level, status = self._search_upward(runner, 1.0, initial_confidence_level, None)
        else:
            floor_confidence_level = runner.evaluate(self.min_multiplier)
            if self.meets_target(floor_confidence_level):
                multiplier, confidence_level, status = self._search_upward(
                    runner, self.min_multiplier, floor_confidence_level, 1.0)
            else:
                multiplier, confidence_level, status = self.min_multiplier, floor_confidence_level, STATUS_UNREACHABLE

        adjusted_value = runner.adjusted_value(multiplier)
        logger.info(f"{self.capital_model.name} - {adjustment}: {status} - multiplier: {multiplier:.3f} - "
                    f"{adjustment.value_label().lower()}: ${adjusted_value:,.0f} - "
                    f"confidence level: {confidence_level:.2f}%\n")
        return ModelResult(model=self.capital_model.name, adjustment=str(adjustment), nb_iter=runner.nb_iter,
                           initial_confidence_level=initial_confidence_level, multiplier=multiplier,
                           adjusted_value=adjusted_value, final_confidence_level=confidence_level, status=status)

    def _search_upward(self, runner: RunMontecarloSimulation, multiplier: float, confidence_level: float,
                       upper_multiplier: float | None) -> tuple[float, float, str]:
        """
        Increase the multiplier while it meets the target - and stays below upper_multiplier (None: no limit)
        Return the highest multiplier that meets the target, its confidence level and the status
        """
        while runner.nb_iter < self.max_iter:
            next_multiplier = round(multiplier + self.delta_multiplier, MULTIPLIER_DECIMALS)
            if upper_multiplier is not None and next_multiplier >= upper_multiplier:
                return multiplier, confidence_level, STATUS_TARGET_REACHED
            next_confidence_level = runner.evaluate(next_multiplier)
            if not self.meets_target(next_confidence_level):
                return multiplier, confidence_level, STATUS_TARGET_REACHED
            multiplier, confidence_level = next_multiplier, next_confidence_level
        return multiplier, confidence_level, STATUS_MAX_ITER


def make_summary_df(model_result_lst: list[ModelResult]) -> pd.DataFrame:
    """One row per capital markets model and adjustment"""
    return pd.DataFrame([asdict(model_result) for model_result in model_result_lst]).rename(columns=SUMMARY_COLUMNS)


def make_run_df(simulation_run_lst: list[SimulationRun]) -> pd.DataFrame:
    """One row per simulation run - all models and all adjustments"""
    return pd.DataFrame([asdict(simulation_run) for simulation_run in simulation_run_lst]).rename(columns=RUN_COLUMNS)


def log_results(summary_df: pd.DataFrame, run_df: pd.DataFrame) -> None:
    """Log the table of all simulation runs, then the summary"""
    with pd.option_context('display.max_rows', None):
        logger.info(f"All simulation runs:\n"
                    f"{run_df.to_string(index=False, formatters={RUN_COLUMNS['adjusted_value']: DOLLAR_FORMATTER, RUN_COLUMNS['multiplier']: MULTIPLIER_FORMATTER})}")
    summary_index_df = summary_df.set_index([SUMMARY_COLUMNS['model'], SUMMARY_COLUMNS['adjustment']])
    logger.info(f"Summary:\n{summary_index_df.to_string(formatters={SUMMARY_COLUMNS['adjusted_value']: DOLLAR_FORMATTER, SUMMARY_COLUMNS['multiplier']: MULTIPLIER_FORMATTER})}")


def save_results_to_excel(summary_df: pd.DataFrame, run_df: pd.DataFrame, excel_path: Path) -> None:
    """Write the summary and all simulation runs to two formatted worksheets"""
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for sheet_name, result_df in ((SUMMARY_SHEET, summary_df), (RUNS_SHEET, run_df)):
            result_df.to_excel(writer, sheet_name=sheet_name, index=False)
            format_worksheet(writer.sheets[sheet_name])
        shade_reached_rows(writer.sheets[SUMMARY_SHEET], summary_df)
    logger.info(f"Results saved: {excel_path}")


def shade_reached_rows(worksheet, summary_df: pd.DataFrame) -> None:
    """Shade in green every cell of each row whose status is STATUS_TARGET_REACHED"""
    reached_flag_lst = list(summary_df[SUMMARY_COLUMNS['status']] == STATUS_TARGET_REACHED)
    for row_idx, reached_flag in enumerate(reached_flag_lst, start=2):  # row 1 is the header
        if reached_flag:
            for cell in worksheet[row_idx]:
                cell.fill = TARGET_REACHED_FILL
    return None


def main(cmd_line: list[str]) -> None:
    start_time = dt.datetime.now()
    prog_name = Path(cmd_line[0]).stem
    # One log file for each run, in Logs/ - log level from [meta] log_level in <prog>.toml
    setup_logger(prog_name, session_log_path(prog_name, start_time))
    logger.info(f"Git version: {git_version()} - Start time: {start_time:%Y-%m-%d %H:%M:%S}")
    config_manager = ConfigurationManager(cmd_line)
    capital_model_loader = CapitalModelLoader(config_manager)
    capital_model_lst = capital_model_loader.select_models()
    capital_model_loader.check_inputs_current(capital_model_lst)  # stops before any simulation if an input is stale
    adjustment_lst = make_adjustments(config_manager.get_class_config(RunMontecarloSimulation.__name__))
    cashflow_years_lst = make_cashflow_years_lst(adjustment_lst)
    cashflow_mode_lst = [mode for mode in CASHFLOW_MODES if any(adjustment.mode == mode for adjustment in adjustment_lst)]

    # Run the Montecarlo simulation for each selected capital markets model and each adjustment
    # One runner per model: the data is loaded and the worker processes start once for all its adjustments
    model_result_lst: list[ModelResult] = []
    simulation_run_lst: list[SimulationRun] = []
    for capital_model in capital_model_lst:
        simulation_runner = RunMontecarloSimulation(config_manager, capital_model)
        logger.info(f"{capital_model.name}: initialization done - initial portfolio value: ${simulation_runner.initial_pfolio_value:,.0f}")
        try:
            if Adjustment(AdjustmentMode.ASSETS) in adjustment_lst:
                model_result_lst.append(run_assets_adjustment(simulation_runner))
            for mode in cashflow_mode_lst:
                model_result_lst.extend(CashflowAdjuster(simulation_runner, mode).run(cashflow_years_lst))
        finally:
            simulation_runner.close()
        simulation_run_lst.extend(simulation_runner.simulation_run_lst)

    summary_df = make_summary_df(model_result_lst)
    run_df = make_run_df(simulation_run_lst)
    log_results(summary_df, run_df)
    results_dir = config_manager.resolve_path(config_manager.get_class_config(RunMontecarloSimulation.__name__)['results_directory'])
    save_results_to_excel(summary_df, run_df, results_dir / f"{prog_name}_{start_time.strftime(LOG_FILE_TIMESTAMP_FORMAT)}.xlsx")

if __name__ == "__main__":
    start_time = time.perf_counter()
    main(sys.argv)
    print_elapsed_time(start_time)
