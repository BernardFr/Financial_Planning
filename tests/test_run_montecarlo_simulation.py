#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Tests for RunMontecarloSimulation: every iteration starts from the same random-number state (common random numbers),
for single- and multi-CPU runs and for each adjustment - so repeating an iteration with the same multiplier gives
identical results. Also tests the list of adjustments and the direction of the multiplier step.
Uses the real input files in ./Data and the settings in src/run_montecarlo_simulation.toml
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/
sys.path.insert(0, str(TESTS_DIR))

from montecarlo_simulation_class import Adjustment, AdjustmentMode  # noqa: E402
from openpyxl import load_workbook  # noqa: E402
from run_montecarlo_simulation import (RUN_COLUMNS, RUNS_SHEET, STATUS_TARGET_REACHED, STATUS_UNREACHABLE,  # noqa: E402
                                       SUMMARY_SHEET, TARGET_REACHED_COLOR,
                                       ModelResult, RunMontecarloSimulation, make_adjustments,
                                       make_cashflow_years_lst, make_run_df,
                                       make_summary_df, save_results_to_excel)
from test_montecarlo_data_loader import DEFAULT_MODEL, FileConfigManager, capital_model  # noqa: E402

RUN_CNT = 30
MULTIPLIER = 1.1
CASHFLOW_ADJUST_YEARS = 5
ASSETS_ADJUSTMENT = Adjustment(AdjustmentMode.ASSETS)
CASHFLOW_ADJUSTMENT = Adjustment(AdjustmentMode.CASHFLOW, CASHFLOW_ADJUST_YEARS)
CONFIDENCE_ABOVE_TARGET_BUSTED_CNT = 0  # 100% confidence level - above the target
RESULTS_FILE = TESTS_DIR / "test_simulation_results.xlsx"


def make_runner(nb_cpu: int, cross_correlated_rvs_flag: bool,
                adjustment: Adjustment = ASSETS_ADJUSTMENT) -> RunMontecarloSimulation:
    config_manager = FileConfigManager(cross_correlated_rvs_flag)
    config_manager.full_config["default"].update({"nb_cpu": nb_cpu, "run_cnt": RUN_CNT})
    config_manager.config = config_manager.get_class_config("ConfigurationManager")  # type: ignore[attr-defined]
    runner = RunMontecarloSimulation(config_manager, capital_model(config_manager, DEFAULT_MODEL))  # type: ignore[arg-type]
    runner.start_adjustment(adjustment)
    return runner


def run_once(runner: RunMontecarloSimulation) -> tuple[pd.Series, int]:
    runner.reinitialize_data(MULTIPLIER)
    runner.run()
    return runner.final_result_series.copy(), runner.busted_cnt


@pytest.mark.parametrize("adjustment", [ASSETS_ADJUSTMENT, CASHFLOW_ADJUSTMENT])
@pytest.mark.parametrize("nb_cpu", [1, 2])
@pytest.mark.parametrize("cross_correlated_rvs_flag", [False, True])
def test_repeated_iteration_gives_identical_results(nb_cpu: int, cross_correlated_rvs_flag: bool,
                                                    adjustment: Adjustment) -> None:
    runner = make_runner(nb_cpu, cross_correlated_rvs_flag, adjustment)
    try:
        first_series, first_busted_cnt = run_once(runner)
        second_series, second_busted_cnt = run_once(runner)
    finally:
        runner.close()

    assert first_busted_cnt == second_busted_cnt
    pd.testing.assert_series_equal(first_series, second_series)


@pytest.mark.parametrize("cross_correlated_rvs_flag", [False, True])
def test_one_runner_switches_adjustments_without_side_effects(cross_correlated_rvs_flag: bool) -> None:
    runner = make_runner(2, cross_correlated_rvs_flag)
    try:
        first_series, first_busted_cnt = run_once(runner)
        runner.start_adjustment(CASHFLOW_ADJUSTMENT)
        cashflow_series, _ = run_once(runner)
        runner.start_adjustment(ASSETS_ADJUSTMENT)
        second_series, second_busted_cnt = run_once(runner)
    finally:
        runner.close()

    assert first_busted_cnt == second_busted_cnt
    pd.testing.assert_series_equal(first_series, second_series)
    assert not cashflow_series.equals(first_series)  # the workers applied the cashflow adjustment


def test_start_adjustment_resets_iteration_state() -> None:
    runner = make_runner(1, False)
    try:
        runner.evaluate(MULTIPLIER)
        runner.status = STATUS_UNREACHABLE
        runner.start_adjustment(CASHFLOW_ADJUSTMENT)
    finally:
        runner.close()

    assert (runner.adjustment, runner.multiplier, runner.nb_iter) == (CASHFLOW_ADJUSTMENT, 1.0, 0)
    assert runner.status != STATUS_UNREACHABLE


def test_every_run_is_recorded_across_adjustments() -> None:
    runner = make_runner(1, False)
    try:
        runner.evaluate(1.0)
        runner.evaluate(MULTIPLIER)
        runner.start_adjustment(CASHFLOW_ADJUSTMENT)
        runner.evaluate(MULTIPLIER)
    finally:
        runner.close()

    run_df = make_run_df(runner.simulation_run_lst)
    assert list(run_df.columns) == list(RUN_COLUMNS.values())
    assert list(run_df[RUN_COLUMNS["adjustment"]]) == [str(ASSETS_ADJUSTMENT)] * 2 + [str(CASHFLOW_ADJUSTMENT)]
    assert list(run_df[RUN_COLUMNS["iteration"]]) == [1, 2, 1]
    assert list(run_df[RUN_COLUMNS["multiplier"]]) == [1.0, MULTIPLIER, MULTIPLIER]
    assert run_df[RUN_COLUMNS["confidence_level"]].iloc[-1] == runner.confidence_level


def test_results_are_saved_to_two_excel_sheets() -> None:
    runner = make_runner(1, False)
    try:
        runner.evaluate(1.0)
    finally:
        runner.close()
    run_df = make_run_df(runner.simulation_run_lst)
    summary_df = make_summary_df([ModelResult(model=DEFAULT_MODEL, adjustment=str(ASSETS_ADJUSTMENT), nb_iter=1,
                                              initial_confidence_level=runner.confidence_level, multiplier=1.0,
                                              adjusted_value=runner.adjusted_value(1.0),
                                              final_confidence_level=runner.confidence_level, status=STATUS_UNREACHABLE)])

    save_results_to_excel(summary_df, run_df, RESULTS_FILE)

    sheet_dict = pd.read_excel(RESULTS_FILE, sheet_name=None, engine="openpyxl")
    assert list(sheet_dict) == [SUMMARY_SHEET, RUNS_SHEET]
    pd.testing.assert_frame_equal(sheet_dict[RUNS_SHEET], run_df, check_dtype=False)
    assert list(sheet_dict[SUMMARY_SHEET].columns) == list(summary_df.columns)


def test_summary_shades_rows_of_reached_targets_only() -> None:
    status_lst = [STATUS_TARGET_REACHED, STATUS_UNREACHABLE, STATUS_TARGET_REACHED]
    summary_df = make_summary_df([ModelResult(model=DEFAULT_MODEL, adjustment=f"Adjustment {i}", nb_iter=1,
                                              initial_confidence_level=50.0, multiplier=1.0, adjusted_value=1.0,
                                              final_confidence_level=80.0, status=status)
                                  for i, status in enumerate(status_lst)])
    run_df = make_run_df([])

    save_results_to_excel(summary_df, run_df, RESULTS_FILE)

    worksheet = load_workbook(RESULTS_FILE)[SUMMARY_SHEET]
    shaded_flag_lst_lst = [[str(cell.fill.fgColor.rgb).endswith(TARGET_REACHED_COLOR) for cell in worksheet[row_idx]]
                           for row_idx in range(1, len(status_lst) + 2)]
    nb_columns = len(summary_df.columns)
    assert shaded_flag_lst_lst == [[False] * nb_columns,  # header
                                   [True] * nb_columns, [False] * nb_columns, [True] * nb_columns]


def test_confidence_above_target_lowers_assets() -> None:
    runner = make_runner(1, False)
    try:
        runner.busted_cnt = CONFIDENCE_ABOVE_TARGET_BUSTED_CNT
        runner.busted_years_dict = {}
        keep_running, new_multiplier, _ = runner.analyze_results()
    finally:
        runner.close()

    assert keep_running
    assert new_multiplier == pytest.approx(1.0 - runner.delta_multiplier)


def test_negative_assets_multiplier_stops_as_unreachable() -> None:
    runner = make_runner(1, False)
    try:
        last_run_multiplier = runner.delta_multiplier / 2  # next step goes below zero
        runner.reinitialize_data(last_run_multiplier)
        runner.busted_cnt = CONFIDENCE_ABOVE_TARGET_BUSTED_CNT
        runner.busted_years_dict = {}
        keep_running, new_multiplier, _ = runner.analyze_results()
    finally:
        runner.close()

    assert not keep_running
    assert runner.status == STATUS_UNREACHABLE
    assert new_multiplier == last_run_multiplier


def test_sign_change_keeps_previous_run_when_below_target() -> None:
    runner = make_runner(1, False)
    try:
        runner.busted_years_dict = {}
        runner.busted_cnt = CONFIDENCE_ABOVE_TARGET_BUSTED_CNT  # 100%: above the target
        first_multiplier = runner.multiplier
        keep_running, new_multiplier, _ = runner.analyze_results()
        assert keep_running
        runner.reinitialize_data(new_multiplier)
        runner.busted_cnt = runner.run_cnt  # 0%: below the target - the target is between the two runs
        keep_running, _, _ = runner.analyze_results()
    finally:
        runner.close()

    assert not keep_running
    assert runner.status == STATUS_TARGET_REACHED
    assert runner.result_multiplier == first_multiplier
    assert runner.result_confidence_level == pytest.approx(100.0)


def test_sign_change_keeps_last_run_when_above_target() -> None:
    runner = make_runner(1, False)
    try:
        runner.busted_years_dict = {}
        runner.busted_cnt = runner.run_cnt  # 0%: below the target
        keep_running, new_multiplier, _ = runner.analyze_results()
        assert keep_running
        runner.reinitialize_data(new_multiplier)
        runner.busted_cnt = CONFIDENCE_ABOVE_TARGET_BUSTED_CNT  # 100%: above the target
        keep_running, _, _ = runner.analyze_results()
    finally:
        runner.close()

    assert not keep_running
    assert runner.status == STATUS_TARGET_REACHED
    assert runner.result_multiplier == new_multiplier
    assert runner.result_confidence_level == pytest.approx(100.0)


def test_evaluate_returns_confidence_level_and_counts_runs() -> None:
    runner = make_runner(1, False, CASHFLOW_ADJUSTMENT)
    try:
        confidence_level = runner.evaluate(MULTIPLIER)
    finally:
        runner.close()

    assert confidence_level == pytest.approx(100.0 * (runner.run_cnt - runner.busted_cnt) / runner.run_cnt)
    assert runner.multiplier == MULTIPLIER
    assert runner.nb_iter == 1


def test_cashflow_adjusted_value_is_total_of_first_years_withdrawals() -> None:
    runner = make_runner(1, False, CASHFLOW_ADJUSTMENT)
    runner.close()
    first_years_ser = runner.initial_cashflow_df.iloc[:CASHFLOW_ADJUST_YEARS, 0]
    expected_total = MULTIPLIER * first_years_ser.clip(lower=0).sum()
    assert runner.adjusted_value(MULTIPLIER) == pytest.approx(expected_total)


def test_make_adjustments_runs_cashflow_once_per_number_of_years() -> None:
    config = {"adjustment_modes": ["assets", "cashflow"], "cashflow_adjust_years": [5, 10]}
    assert make_adjustments(config) == [Adjustment(AdjustmentMode.ASSETS),
                                        Adjustment(AdjustmentMode.CASHFLOW, 5),
                                        Adjustment(AdjustmentMode.CASHFLOW, 10)]


def test_make_adjustments_runs_late_cashflow_once_per_number_of_years() -> None:
    config = {"adjustment_modes": ["cashflow", "late_cashflow"], "cashflow_adjust_years": [5, 10]}
    adjustment_lst = make_adjustments(config)
    assert adjustment_lst[2:] == [Adjustment(AdjustmentMode.LATE_CASHFLOW, 5), Adjustment(AdjustmentMode.LATE_CASHFLOW, 10)]
    assert make_cashflow_years_lst(adjustment_lst) == [5, 10]


@pytest.mark.parametrize("config", [{"adjustment_modes": ["spending"], "cashflow_adjust_years": [5]},
                                    {"adjustment_modes": ["cashflow"], "cashflow_adjust_years": [0]},
                                    {"adjustment_modes": ["cashflow"], "cashflow_adjust_years": [2.5]},
                                    {"adjustment_modes": ["cashflow"], "cashflow_adjust_years": []}])
def test_make_adjustments_rejects_invalid_config(config: dict) -> None:
    with pytest.raises(SystemExit):
        make_adjustments(config)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
