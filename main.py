import abc
from abc import abstractmethod

import matplotlib.pyplot as plt
import numpy as np


class Learner(abc.ABC):
    def __init__(self, width=10):
        self.weights = np.random.rand(width)

    @abstractmethod
    def update(self, examples: np.ndarray): ...


class TDLearner(Learner):
    def update(self, examples: np.ndarray):
        pass


class SupervisedLearner(Learner):
    def update(self, examples: np.ndarray):
        pass


class MarkovProcess:
    def __init__(
        self,
        state_count: int,
        terminal_count: int,
        transition_probs: np.ndarray,
        state: np.ndarray | None = None,
        state_offset=0,
        reserve_timesteps=10,
    ):
        state_values = np.arange(state_count) + state_offset
        self.state = state if state is not None else np.copy(state_values)

        self._history = np.empty(
            (len(self.state), reserve_timesteps + 1), dtype=np.int32
        )
        self._history[:, 0] = self.state
        self.t = 1

        self.state_count = state_count
        self.state_offset = state_offset
        self.terminal_count = terminal_count
        self.total_count = self.state_count + self.terminal_count

        self.transition_probs = transition_probs
        self.cumulative_probs = (
            np.cumsum(self.transition_probs, axis=1)
            + np.arange(self.total_count)[:, None]
        ).ravel()

        self.rng = np.random.default_rng()

        assert np.all(np.isin(self.state, state_values))
        assert self.transition_probs.shape == (self.total_count, self.total_count)
        assert np.allclose(self.transition_probs.sum(axis=1), 1)

    @property
    def history(self):
        return self._history[:, : self.t]

    @staticmethod
    def uniform(
        state_count: int,
        terminal_count: int,
        state: np.ndarray | None = None,
    ):
        total = state_count + terminal_count
        transition_probs = np.zeros((total, total)) + 1.0 / (total)
        return MarkovProcess(state_count, terminal_count, transition_probs, state)

    @staticmethod
    def random_walk(
        state_count: int,
        down_prob=0.5,
        up_prob=0.5,
        state: np.ndarray | None = None,
    ):
        assert np.isclose(down_prob + up_prob, 1.0)

        n = state_count
        terminal_count = 2
        total = n + terminal_count

        down_probs = np.eye(n, total, k=0) * down_prob
        up_probs = np.eye(n, total, k=2) * up_prob
        transition_probs = down_probs + up_probs
        transition_probs = np.concat(
            [np.zeros(total)[None], transition_probs, np.zeros(total)[None]]
        )
        transition_probs[0, 0] = 1
        transition_probs[-1, -1] = 1

        return MarkovProcess(
            state_count, terminal_count, transition_probs, state, state_offset=1
        )

    def extend_history(self, by: int | None = None):

        h, len = self._history.shape
        dtype = self._history.dtype
        self._history = np.concatenate(
            [self._history, np.empty((h, by if by is not None else len), dtype=dtype)],
            axis=1,
            dtype=dtype,
        )

    def timestep(self):
        uniform = self.rng.random(len(self.state))
        new_state = (
            self.cumulative_probs.searchsorted(self.state + uniform)
            - self.state * self.total_count
        )

        if self.t >= self._history.shape[1]:
            self.extend_history()

        self._history[:, self.t] = new_state
        self.t += 1

        self.state = new_state

    def run(self, timesteps=int(1e3)):
        (len,) = self._history.shape[1:]
        self.extend_history(max(0, timesteps - len + 1))
        for _ in range(timesteps):
            self.timestep()


STATES = int(1e4)
WALKERS = int(1e2)
TIMESTEPS = int(1e6)


def main():
    start_state = STATES // 2
    p = MarkovProcess.random_walk(
        STATES, state=np.array([start_state]).repeat(int(WALKERS))
    )

    p.run(TIMESTEPS)

    plt.plot(p.history.T)
    plt.show()


if __name__ == "__main__":
    main()
