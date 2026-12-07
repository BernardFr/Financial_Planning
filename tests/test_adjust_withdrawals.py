#!/Users/bfraenkel/Documents/Code/Financial_Plan/.venv/bin/python3
"""
Tests for the adjustment of a MontecarloSimulation: adjust_withdrawals scales only the withdrawals of the first N years
(cashflow) or of the years after the first N years (late cashflow),
and initialize_data scales either the starting holdings or the cashflow - never both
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

from montecarlo_simulation_class import (Adjustment, AdjustmentMode, MontecarloSimulation,  # noqa: E402
                                          MontecarloSimulationDataLoader, adjust_withdrawals)
from test_montecarlo_data_loader import DEFAULT_MODEL, FileConfigManager, capital_model  # noqa: E402

MULTIPLIER = 1.2
NB_YEARS = 3
FIRST_YEARS_ADJUSTMENT = Adjustment(AdjustmentMode.CASHFLOW, NB_YEARS)
LATE_ADJUSTMENT = Adjustment(AdjustmentMode.LATE_CASHFLOW, NB_YEARS)
CASHFLOW_DF = pd.DataFrame({"Cashflow": [100, -50, 200, 300, 400]}, index=pd.Index([2026, 2027, 2028, 2029, 2030], name="Year"))


def test_only_withdrawals_of_first_years_are_multiplied() -> None:
    adjusted_df = adjust_withdrawals(CASHFLOW_DF, MULTIPLIER, FIRST_YEARS_ADJUSTMENT)
    assert list(adjusted_df["Cashflow"]) == pytest.approx([120.0, -50.0, 240.0, 300.0, 400.0])


def test_input_cashflow_is_not_modified() -> None:
    original_df = CASHFLOW_DF.copy(deep=True)
    adjust_withdrawals(CASHFLOW_DF, MULTIPLIER, FIRST_YEARS_ADJUSTMENT)
    pd.testing.assert_frame_equal(CASHFLOW_DF, original_df)


def test_more_years_than_cashflow_adjusts_all_withdrawals() -> None:
    adjusted_df = adjust_withdrawals(CASHFLOW_DF, MULTIPLIER, Adjustment(AdjustmentMode.CASHFLOW, len(CASHFLOW_DF) + 10))
    assert list(adjusted_df["Cashflow"]) == pytest.approx([120.0, -50.0, 240.0, 360.0, 480.0])


def make_simulation(adjustment_mode: AdjustmentMode) -> MontecarloSimulation:
    config_manager = FileConfigManager(cross_correlated_rvs_flag=False)
    data_loader = MontecarloSimulationDataLoader(config_manager, capital_model(config_manager, DEFAULT_MODEL))  # type: ignore[arg-type]
    simulation = MontecarloSimulation(config_manager, data_loader, 0)  # type: ignore[arg-type]
    simulation.set_adjustment(Adjustment(adjustment_mode, NB_YEARS), MULTIPLIER)
    simulation.initialize_data()
    return simulation


def test_assets_mode_scales_holdings_only() -> None:
    simulation = make_simulation(AdjustmentMode.ASSETS)
    assert simulation.holdings_ser.sum() == pytest.approx(simulation.initial_pfolio_value * MULTIPLIER)
    pd.testing.assert_frame_equal(simulation.cashflow_df, simulation.initial_cashflow_df)


def test_cashflow_mode_scales_first_years_withdrawals_only() -> None:
    simulation = make_simulation(AdjustmentMode.CASHFLOW)
    assert simulation.holdings_ser.sum() == pytest.approx(simulation.initial_pfolio_value)
    expected_df = adjust_withdrawals(simulation.initial_cashflow_df, MULTIPLIER, FIRST_YEARS_ADJUSTMENT)
    pd.testing.assert_frame_equal(simulation.cashflow_df, expected_df)


def test_late_cashflow_multiplies_only_withdrawals_after_first_years() -> None:
    cashflow_df = pd.DataFrame({"Cashflow": [100, -50, 200, 300, -20, 400]})
    adjusted_df = adjust_withdrawals(cashflow_df, MULTIPLIER, LATE_ADJUSTMENT)
    assert list(adjusted_df["Cashflow"]) == pytest.approx([100.0, -50.0, 200.0, 360.0, -20.0, 480.0])


def test_late_cashflow_after_all_years_changes_nothing() -> None:
    adjusted_df = adjust_withdrawals(CASHFLOW_DF, MULTIPLIER, Adjustment(AdjustmentMode.LATE_CASHFLOW, len(CASHFLOW_DF)))
    pd.testing.assert_frame_equal(adjusted_df, CASHFLOW_DF.astype(float))


@pytest.mark.parametrize(("adjustment", "expected_label"), [
    (Adjustment(AdjustmentMode.ASSETS), "Assets"),
    (FIRST_YEARS_ADJUSTMENT, f"Cashflow {NB_YEARS} yrs"),
    (LATE_ADJUSTMENT, f"Late cashflow after {NB_YEARS} yrs")])
def test_adjustment_names(adjustment: Adjustment, expected_label: str) -> None:
    assert str(adjustment) == expected_label


def test_late_cashflow_mode_scales_later_withdrawals_only() -> None:
    simulation = make_simulation(AdjustmentMode.LATE_CASHFLOW)
    assert simulation.holdings_ser.sum() == pytest.approx(simulation.initial_pfolio_value)
    pd.testing.assert_frame_equal(simulation.cashflow_df.iloc[:NB_YEARS], simulation.initial_cashflow_df.iloc[:NB_YEARS].astype(float))
    expected_df = adjust_withdrawals(simulation.initial_cashflow_df, MULTIPLIER, LATE_ADJUSTMENT)
    pd.testing.assert_frame_equal(simulation.cashflow_df, expected_df)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
