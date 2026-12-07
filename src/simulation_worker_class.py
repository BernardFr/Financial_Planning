#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
SimulationWorker: runs one MontecarloSimulation in a dedicated, long-lived process

The process keeps the simulation alive across iterations, so expensive per-CPU setup - generating the
cross-correlated RoR table - happens once, inside the worker. Each iteration runs on a fresh copy of the
prepared simulation, so every iteration starts from the same random-number state (common random numbers):
the adjustment and its multiplier are the only difference between iterations - also between adjustments.

Protocol over the pipe: parent sends (adjustment, multiplier) to run one iteration, or None to stop.
Worker replies with the result of MontecarloSimulation.run() - or the exception it raised.
"""

import copy
from multiprocessing import Pipe, Process
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from fin_shared.custom_logger import setup_logger

STOP_COMMAND = None
CONFIG_DIR = Path(__file__).resolve().parent  # folder of <prog_name>.toml


def _worker_loop(simulation: Any, conn: Connection, prog_name: str, log_path: Path | None) -> None:
    """Entry point of the worker process"""
    setup_logger(prog_name, log_path, CONFIG_DIR)  # a spawned process starts with an unconfigured logger
    if simulation.cross_correlated_rvs_flag and simulation.correlated_ror is None:
        simulation.generate_correlated_ror()  # once per worker
    while (request := conn.recv()) is not STOP_COMMAND:
        try:
            adjustment, multiplier = request
            iteration_simulation = copy.deepcopy(simulation)
            iteration_simulation.set_adjustment(adjustment, multiplier)
            iteration_simulation.initialize_data()
            conn.send(iteration_simulation.run())
        except Exception as exc:  # report to the parent instead of leaving it blocked on recv()
            conn.send(exc)
    conn.close()


class SimulationWorker:
    """Parent-side handle on a worker process that owns one MontecarloSimulation"""

    def __init__(self, simulation: Any, prog_name: str, log_path: Path | None = None) -> None:
        """log_path: log file of the main program - the worker adds to it"""
        self.conn, child_conn = Pipe()
        self.process = Process(target=_worker_loop, args=(simulation, child_conn, prog_name, log_path), daemon=True)
        self.process.start()
        child_conn.close()  # the child owns its end

    def submit(self, adjustment: Any, multiplier: float) -> None:
        """Start one iteration with this adjustment and multiplier - returns immediately so all workers run in parallel"""
        self.conn.send((adjustment, multiplier))

    def result(self) -> Any:
        """Wait for the iteration started by submit() and return its result"""
        result = self.conn.recv()
        if isinstance(result, Exception):
            raise result
        return result

    def close(self) -> None:
        """Stop the worker process"""
        if self.process.is_alive():
            self.conn.send(STOP_COMMAND)
            self.process.join()
        self.conn.close()
