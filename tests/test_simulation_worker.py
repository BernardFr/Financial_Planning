#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Tests for SimulationWorker: per-worker setup runs once, every iteration starts from the same state,
the parent's multiplier is applied, worker errors reach the parent, and the worker's logger is set up
and writes to the log file of the main program
"""
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/

from simulation_worker_class import SimulationWorker  # noqa: E402

NB_ITERATIONS = 3
ADJUSTMENT = "Cashflow 5 yrs"  # the fake simulation stores it as is
PROG_NAME = "run_montecarlo_simulation"  # src/<PROG_NAME>.toml has the [meta] log level


class FakeSimulation:
    """Picklable stand-in for MontecarloSimulation that records what the worker did to it"""
    def __init__(self, cross_correlated_rvs_flag: bool = True, fail: bool = False) -> None:
        self.cross_correlated_rvs_flag = cross_correlated_rvs_flag
        self.correlated_ror: list[int] | None = None
        self.generate_cnt = 0
        self.run_cnt_on_this_copy = 0  # > 0 at run() time would mean state leaked from a previous iteration
        self.multiplier = 1.0
        self.fail = fail

    def generate_correlated_ror(self) -> None:
        self.generate_cnt += 1
        self.correlated_ror = [1, 2, 3]

    def set_adjustment(self, adjustment: str, multiplier: float) -> None:
        self.adjustment = adjustment
        self.multiplier = multiplier

    def initialize_data(self) -> None:
        pass

    def run(self) -> tuple[int, int, float]:
        if self.fail:
            raise ValueError("simulation failed")
        self.run_cnt_on_this_copy += 1
        return self.generate_cnt, self.run_cnt_on_this_copy, self.multiplier


def run_iterations(worker: SimulationWorker, multipliers: list[float]) -> list[tuple[int, int, float]]:
    results = []
    for multiplier in multipliers:
        worker.submit(ADJUSTMENT, multiplier)
        results.append(worker.result())
    return results


def test_correlated_ror_generated_once_across_iterations() -> None:
    worker = SimulationWorker(FakeSimulation(), PROG_NAME)
    try:
        results = run_iterations(worker, [1.0] * NB_ITERATIONS)
    finally:
        worker.close()
    assert [generate_cnt for generate_cnt, _, _ in results] == [1] * NB_ITERATIONS


def test_each_iteration_starts_from_a_fresh_copy() -> None:
    worker = SimulationWorker(FakeSimulation(), PROG_NAME)
    try:
        results = run_iterations(worker, [1.0] * NB_ITERATIONS)
    finally:
        worker.close()
    assert [run_cnt for _, run_cnt, _ in results] == [1] * NB_ITERATIONS


def test_multiplier_is_applied() -> None:
    multipliers = [1.0, 1.1, 0.95]
    worker = SimulationWorker(FakeSimulation(), PROG_NAME)
    try:
        results = run_iterations(worker, multipliers)
    finally:
        worker.close()
    assert [multiplier for _, _, multiplier in results] == multipliers


def test_no_generation_in_independent_mode() -> None:
    worker = SimulationWorker(FakeSimulation(cross_correlated_rvs_flag=False), PROG_NAME)
    try:
        results = run_iterations(worker, [1.0])
    finally:
        worker.close()
    assert results[0][0] == 0


def test_worker_error_is_raised_in_parent_and_worker_survives() -> None:
    worker = SimulationWorker(FakeSimulation(fail=True), PROG_NAME)
    try:
        for _ in range(2):  # second call proves the worker is still responsive
            worker.submit(ADJUSTMENT, 1.0)
            with pytest.raises(ValueError, match="simulation failed"):
                worker.result()
    finally:
        worker.close()
    assert not worker.process.is_alive()


class LoggerProbeSimulation(FakeSimulation):
    """run() reports whether the logger of the worker process has handlers"""
    def run(self) -> bool:  # type: ignore[override]
        from fin_shared.custom_logger import custom_logger
        return bool(custom_logger.handlers)


def test_worker_process_sets_up_its_logger() -> None:
    worker = SimulationWorker(LoggerProbeSimulation(), PROG_NAME)
    try:
        worker.submit(ADJUSTMENT, 1.0)
        assert worker.result() is True
    finally:
        worker.close()



class LogPathProbeSimulation(FakeSimulation):
    """run() reports the log file of the worker process"""
    def run(self) -> Path | None:  # type: ignore[override]
        from fin_shared.custom_logger import log_file_path
        return log_file_path()


def test_worker_process_logs_to_the_file_of_the_main_program(tmp_path: Path) -> None:
    log_path = tmp_path / "Logs" / "run.log"
    worker = SimulationWorker(LogPathProbeSimulation(), PROG_NAME, log_path)
    try:
        worker.submit(ADJUSTMENT, 1.0)
        assert worker.result() == log_path
    finally:
        worker.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
