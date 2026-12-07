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


class StubConfigManager:
    def __init__(self, **overrides: Any) -> None:
        self.runner_config = {**RUNNER_CONFIG, **overrides}

    def get_class_config(self, class_name: str) -> dict[str, Any]:
        return dict(self.runner_config)


def make_adjuster(monkeypatch: pytest.MonkeyPatch, max_passing_multiplier_dict: dict[int, float],
                  plan_nb_years: int = PLAN_NB_YEARS, **config_overrides: Any) -> tuple[CashflowAdjuster, list]:
    """
    CashflowAdjuster with a fake runner: for N years, a multiplier meets the target when it is at most
    max_passing_multiplier_dict[N] - N not in the dict never meets the target
    Also returns the list of (N, multiplier) of every run
    """
    run_lst: list[tuple[int, float]] = []

    class FakeRunner:
        def __init__(self, config_manager: Any, capital_model: Any, adjustment: Any) -> None:
            self.nb_years = adjustment.nb_years
            self.nb_plan_years = plan_nb_years
            self.nb_iter = 0

        def evaluate(self, multiplier: float) -> float:
            self.nb_iter += 1
            run_lst.append((self.nb_years, multiplier))
            max_passing_multiplier = max_passing_multiplier_dict.get(self.nb_years)
            if max_passing_multiplier is not None and multiplier <= max_passing_multiplier + ROUNDING_TOLERANCE:
                return PASS_CONFIDENCE_LEVEL
            return FAIL_CONFIDENCE_LEVEL

        def adjusted_value(self, multiplier: float) -> float:
            return multiplier

        def close(self) -> None:
            pass

    monkeypatch.setattr(CashflowAdjuster, "runner_class", FakeRunner)
    return CashflowAdjuster(StubConfigManager(**config_overrides), CAPITAL_MODEL), run_lst  # type: ignore[arg-type]


def test_target_met_at_100_percent_searches_above(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {5: 1.3})
    result = adjuster.search(5)
    assert result.status == STATUS_TARGET_REACHED
    assert result.multiplier == pytest.approx(1.3)
    assert result.final_confidence_level == PASS_CONFIDENCE_LEVEL
    assert run_lst[-1][1] == pytest.approx(1.325)  # first multiplier that fails


def test_target_failed_at_floor_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {})
    result = adjuster.search(5)
    assert result.status == STATUS_UNREACHABLE
    assert result.multiplier == pytest.approx(0.8)
    assert [multiplier for _, multiplier in run_lst] == pytest.approx([1.0, 0.8])


def test_target_met_at_floor_searches_up_from_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {5: 0.9})
    result = adjuster.search(5)
    assert result.status == STATUS_TARGET_REACHED
    assert result.multiplier == pytest.approx(0.9)
    assert result.initial_confidence_level == FAIL_CONFIDENCE_LEVEL
    assert [multiplier for _, multiplier in run_lst] == pytest.approx([1.0, 0.8, 0.825, 0.85, 0.875, 0.9, 0.925])


def test_search_up_from_floor_does_not_run_100_percent_again(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {5: 0.99})
    result = adjuster.search(5)
    assert result.multiplier == pytest.approx(0.975)
    assert [multiplier for _, multiplier in run_lst].count(1.0) == 1


def test_search_stops_at_max_iter(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {5: 10.0}, max_iter=3)
    result = adjuster.search(5)
    assert result.status == STATUS_MAX_ITER
    assert len(run_lst) == 3
    assert result.multiplier == pytest.approx(1.05)


def test_every_value_of_the_list_runs_and_no_larger_value(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {5: 0.9})
    result_lst = adjuster.run([5, 10])
    assert [result.adjustment for result in result_lst] == ["Cashflow 5 yrs", "Cashflow 10 yrs"]
    assert {nb_years for nb_years, _ in run_lst} == {5, 10}


def test_no_value_of_the_list_meets_target_increases_years(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {12: 0.85})
    result_lst = adjuster.run([5, 10])
    assert [result.adjustment for result in result_lst] == ["Cashflow 5 yrs", "Cashflow 10 yrs", "Cashflow 12 yrs"]
    assert result_lst[-1].status == STATUS_TARGET_REACHED
    assert result_lst[-1].multiplier == pytest.approx(0.85)
    assert sorted({nb_years for nb_years, _ in run_lst}) == [5, 10, 11, 12]


def test_increase_of_years_stops_at_plan_length_and_adds_last_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {}, plan_nb_years=12)
    result_lst = adjuster.run([5, 10])
    assert [result.adjustment for result in result_lst] == ["Cashflow 5 yrs", "Cashflow 10 yrs", "Cashflow 12 yrs"]
    assert [result.status for result in result_lst] == [STATUS_UNREACHABLE] * 3
    assert sorted({nb_years for nb_years, _ in run_lst}) == [5, 10, 11, 12]


def test_list_reaching_plan_length_adds_no_row(monkeypatch: pytest.MonkeyPatch) -> None:
    adjuster, run_lst = make_adjuster(monkeypatch, {}, plan_nb_years=10)
    result_lst = adjuster.run([5, 10])
    assert [result.adjustment for result in result_lst] == ["Cashflow 5 yrs", "Cashflow 10 yrs"]
    assert {nb_years for nb_years, _ in run_lst} == {5, 10}


@pytest.mark.parametrize("max_cashflow_adjustment", [-0.1, 1.0])
def test_invalid_max_cashflow_adjustment_exits(monkeypatch: pytest.MonkeyPatch, max_cashflow_adjustment: float) -> None:
    with pytest.raises(SystemExit):
        make_adjuster(monkeypatch, {}, max_cashflow_adjustment=max_cashflow_adjustment)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
