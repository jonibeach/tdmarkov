import matplotlib.pyplot as plt
import numpy as np


class MarkovProcess:
    def __init__(
        self,
        state_count: int,
        terminal_count: int,
        transition_probs: np.ndarray,
        state: np.ndarray | None = None,
    ):

        self.state = state if state is not None else np.arange(state_count)
        assert np.all(np.isin(self.state, np.arange(state_count)))

        self.history = np.copy(self.state)[:, None]

        self.state_count = state_count
        self.terminal_count = terminal_count
        self.total_count = self.state_count + self.terminal_count

        assert transition_probs.shape == (self.state_count, self.total_count)

        self.transition_probs = np.concat(
            [transition_probs, np.eye(self.total_count)[self.state_count :]]
        )
        assert np.allclose(self.transition_probs.sum(axis=1), 1)

    @classmethod
    def uniform(
        cls,
        state_count: int,
        terminal_count: int,
        state: np.ndarray | None = None,
    ):
        total = state_count + terminal_count
        transition_probs = np.zeros((state_count, total)) + 1.0 / (total)
        return cls(state_count, terminal_count, transition_probs, state)

    @classmethod
    def random_walk(
        cls,
        state_count: int,
        down_prob=0.5,
        up_prob=0.5,
        state: np.ndarray | None = None,
    ):
        assert np.isclose(down_prob + up_prob, 1.0)

        n = state_count
        terminal_count = 2
        total = n + terminal_count

        down_probs = np.eye(n, total, k=-1) * down_prob
        up_probs = np.eye(n, total, k=1) * up_prob
        transition_probs = down_probs + up_probs

        transition_probs[0, -2] = down_prob
        transition_probs[n - 1, -2:] = [0, up_prob]

        return cls(state_count, terminal_count, transition_probs, state)

    def timestep(self):
        new_state_with_terminal = self.transition_probs[self.state]
        uniform = np.random.rand(new_state_with_terminal.shape[0], 1)
        acc = np.cumsum(new_state_with_terminal[:, :-1], axis=1)
        new_state = (uniform > acc).sum(axis=1)
        self.history = np.column_stack((self.history, new_state[:, None]))

        self.state = new_state


STATES = int(1e3)
WALKERS = int(1e1)
TIMESTEPS = int(1e5)


def main():
    p = MarkovProcess.random_walk(
        STATES, state=np.array([STATES // 2]).repeat(int(WALKERS))
    )

    [p.timestep() for x in range(TIMESTEPS)]

    plt.plot(p.history.T)
    plt.show()


if __name__ == "__main__":
    main()
