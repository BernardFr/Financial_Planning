#!/usr/local/bin/python3
"""
Tests for CashflowAdjuster: the search of the highest multiplier of the withdrawals of the first N years that meets
the target, the floor set by max_cashflow_adjustment, and the increase of N when no value of the list meets the target
Uses a fake runner - its confidence level depends only on N and on the multiplier
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/

from run_montecarlo_simulation import (STATUS_MAX_ITER, STATUS_TARGET_REACHED,  # noqa: E402
                                       STATUS_UNREACHABLE, CashflowAdjuster)

PASS_CONFIDENCE_LEVEL = 85.0  # meets the target: 80 - 2
FAIL_CONFIDENCE_LEVEL = 60.0
PLAN_NB_YEARS = 30
ROUNDING_TOLERANCE = 1e-9
RUNNER_CONFIG = {"max_cashflow_adjustment": 0.2, "delta_multiplier": 0.025, "target_confidence_level": 80.0,
                 "confidence_level_tolerance": 2.0, "max_iter": 50}
CAPITAL_MODEL = SimpleNamespace(name="Test_Model")


class FakeRunner:
    """
    Stand-in for RunMontecarloSimulation: for N years, a multiplier meets the target when it is at most
    max_passing_multiplier_dict[N] - N not in the dict never meets the target. Records (N, multiplier) of every run.
    """
    def __init__(self, max_passing_multiplier_dict: dict[int, float], plan_nb_years: int, config: dict[str, Any]) -> None:
        self.max_passing_multiplier_dict = max_passing_multiplier_dict
        self.nb_plan_years = plan_nb_years
        self.config = config
        self.capital_model = CAPITAL_MODEL
        self.nb_years = 0
        self.nb_iter = 0
        self.run_lst: list[tuple[int, float]] = []

    def start_adjustment(self, adjustment: Any) -> None:
        self.nb_years = adjustment.nb_years
        self.nb_iter = 0

    def evaluate(self, multiplier: float) -> float:
        self.nb_iter += 1
        self.run_lst.append((self.nb_years, multiplier))
        max_passing_multiplier = self.max_passing_multiplier_dict.get(self.nb_years)
        if max_passing_multiplier is not None and multiplier <= max_passing_multiplier + ROUNDING_TOLERANCE:
            return PASS_CONFIDENCE_LEVEL
        return FAIL_CONFIDENCE_LEVEL

    def adjusted_value(self, multiplier: float) -> float:
        return multiplier


def make_adjuster(max_passing_multiplier_dict: dict[int, float], plan_nb_years: int = PLAN_NB_YEARS,
                  **config_overrides: Any) -> tuple[CashflowAdjuster, list]:
    """CashflowAdjuster on a fake runner - also returns the list of (N, multiplier) of every run"""
    runner = FakeRunner(max_passing_multiplier_dict, plan_nb_years, {**RUNNER_CONFIG, **config_overrides})
    return CashflowAdjuster(runner), runner.run_lst  # type: ignore[arg-type]


def test_target_met_at_100_percent_searches_above() -> None:
    adjuster, run_lst = make_adjuster({5: 1.3})
    result = adjuster.search(5)
    assert result.status == STATUS_TARGET_REACHED
    assert result.multiplier == pytest.approx(1.3)
    assert result.final_confidence_level == PASS_CONFIDENCE_LEVEL
    assert run_lst[-1][1] == pytest.approx(1.325)  # first multiplier that fails


def test_target_failed_at_floor_is_unreachable() -> None:
    adjuster, run_lst = make_adjuster({})
    result = adjuster.search(5)
    assert result.status == STATUS_UNREACHABLE
    assert result.multiplier == pytest.approx(0.8)
    assert [multiplier for _, multiplier in run_lst] == pytest.approx([1.0, 0.8])


def test_target_met_at_floor_searches_up_from_floor() -> None:
    adjuster, run_lst = make_adjuster({5: 0.9})
    result = adjuster.search(5)
    assert result.status == STATUS_TARGET_REACHED
    assert result.multiplier == pytest.approx(0.9)
    assert result.initial_confidence_level == FAIL_CONFIDENCE_LEVEL
    assert [multiplier for _, multiplier in run_lst] == pytest.approx([1.0, 0.8, 0.825, 0.85, 0.875, 0.9, 0.925])


def test_search_up_from_floor_does_not_run_100_percent_again() -> None:
    adjuster, run_lst = make_adjuster({5: 0.99})
    result = adjuster.search(5)
    assert result.multiplier == pytest.approx(0.975)
    assert [multiplier for _, multiplier in run_lst].count(1.0) == 1


def test_search_stops_at_max_iter() -> None:
    adjuster, run_lst = make_adjuster({5: 10.0}, max_iter=3)
    result = adjuster.search(5)
    assert result.status == STATUS_MAX_ITER
    assert len(run_lst) == 3
    assert result.multiplier == pytest.approx(1.05)


def test_every_value_of_the_list_runs_and_no_larger_value() -> None:
    adjuster, run_lst = make_adjuster({5: 0.9})
    result_lst = adjuster.run([5, 10])
    assert [result.adjustment for result in result_lst] == ["Cashflow 5 yrs", "Cashflow 10 yrs"]
    assert {nb_years for nb_years, _ in run_lst} == {5, 10}


def test_no_value_of_the_list_meets_target_increases_years() -> None:
    adjuster, run_lst = make_adjuster({12: 0.85})
    result_lst = adjuster.run([5, 10])
    assert [result.adjustment for result in result_lst] == ["Cashflow 5 yrs", "Cashflow 10 yrs", "Cashflow 12 yrs"]
    assert result_lst[-1].status == STATUS_TARGET_REACHED
    assert result_lst[-1].multiplier == pytest.approx(0.85)
    assert sorted({nb_years for nb_years, _ in run_lst}) == [5, 10, 11, 12]


def test_increase_of_years_stops_at_plan_length_and_adds_last_attempt() -> None:
    adjuster, run_lst = make_adjuster({}, plan_nb_years=12)
    result_lst = adjuster.run([5, 10])
    assert [result.adjustment for result in result_lst] == ["Cashflow 5 yrs", "Cashflow 10 yrs", "Cashflow 12 yrs"]
    assert [result.status for result in result_lst] == [STATUS_UNREACHABLE] * 3
    assert sorted({nb_years for nb_years, _ in run_lst}) == [5, 10, 11, 12]


def test_list_reaching_plan_length_adds_no_row() -> None:
    adjuster, run_lst = make_adjuster({}, plan_nb_years=10)
    result_lst = adjuster.run([5, 10])
    assert [result.adjustment for result in result_lst] == ["Cashflow 5 yrs", "Cashflow 10 yrs"]
    assert {nb_years for nb_years, _ in run_lst} == {5, 10}


@pytest.mark.parametrize("max_cashflow_adjustment", [-0.1, 1.0])
def test_invalid_max_cashflow_adjustment_exits(max_cashflow_adjustment: float) -> None:
    with pytest.raises(SystemExit):
        make_adjuster({}, max_cashflow_adjustment=max_cashflow_adjustment)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
