from collections import defaultdict
from typing import DefaultDict, List

import numpy as np

from alns.Outcome import Outcome


class Statistics:
    """
    Statistics object that stores some iteration results. Populated by the ALNS
    algorithm.
    """

    def __init__(self):
        self._objectives = []
        self._runtimes = []

        self._destroy_operator_counts = defaultdict(lambda: [0, 0, 0, 0])
        self._repair_operator_counts = defaultdict(lambda: [0, 0, 0, 0])

    @property
    def objectives(self) -> np.ndarray:
        """
        Returns an array of previous objective values, tracking progress.
        """
        return np.array(self._objectives)

    @property
    def start_time(self) -> float:
        """
        Return the reference start time to compute the runtimes.
        """
        return self._runtimes[0]

    @property
    def total_runtime(self) -> float:
        """
        Return the total runtime (in seconds).
        """
        return self._runtimes[-1] - self._runtimes[0]

    @property
    def runtimes(self) -> np.ndarray:
        """
        Returns an array of iteration run times (in seconds).
        """
        return np.diff(self._runtimes)

    @property
    def destroy_operator_counts(self) -> DefaultDict[str, List[float]]:
        """
        Returns the destroy operators counts, as a dictionary of operators names
        to lists of counts. Such a list consists of four elements, one for
        each possible outcome, and counts the number of times that the
        application of that operators resulted in such an outcome.

        Returns
        -------
        defaultdict
            Destroy operators counts.
        """
        return self._destroy_operator_counts

    @property
    def repair_operator_counts(self) -> DefaultDict[str, List[float]]:
        """
        Returns the repair operators counts, as a dictionary of operators names
        to lists of counts. Such a list consists of four elements, one for
        each possible outcome, and counts the number of times that the
        application of that operators resulted in such an outcome.

        Returns
        -------
        defaultdict
            Repair operators counts.
        """
        return self._repair_operator_counts

    def collect_objective(self, objective: float):
        """
        Collects an objective value.

        Parameters
        ----------
        objective
            The objective value to be collected.
        """
        self._objectives.append(objective)

    def collect_runtime(self, time: float):
        """
        Collects the time one iteration took.

        Parameters
        ----------
        time
            Time in seconds.
        """
        self._runtimes.append(time)

    def collect_destroy_operator(self, operator_name: str, outcome: Outcome):
        """
        Collects a score (index) for a used destroy operators. This maintains
        count of the number of times this operators was used, and what result
        came from its use.

        Parameters
        ----------
        operator_name
            Operator name. This was set when the operators was passed to the
            ALNS instance.
        outcome
            Score enum value used for the various iteration outcomes.
        """
        self._destroy_operator_counts[operator_name][outcome] += 1

    def collect_repair_operator(self, operator_name: str, outcome: Outcome):
        """
        Collects a score (index) for a used repair operators. This maintains
        count of the number of times this operators was used, and what result
        came from its use.

        Parameters
        ----------
        operator_name
            Operator name. This was set when the operators was passed to the
            ALNS instance.
        outcome
            Score enum value used for the various iteration outcomes.
        """
        self._repair_operator_counts[operator_name][outcome] += 1
