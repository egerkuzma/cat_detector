"""Stand-ins that let main() run one bounded timeline instead of forever."""
from __future__ import annotations

import numpy as np

FRAME = np.zeros((4, 4, 3), dtype=np.uint8)


class StopLoop(Exception):
    """Breaks out of main()'s `while True` once the timeline is done."""


class FakeTime:
    """Stand-in for the `time` module with a wall clock we can step."""

    def __init__(self, *, polls: int, jump_after: int = 0, jump_by: float = 0.0):
        self.wall = 1_700_000_000.0
        self.mono = 5_000.0
        self.polls = 0
        self._max_polls = polls
        self._jump_after = jump_after
        self._jump_by = jump_by

    def time(self) -> float:
        return self.wall

    def monotonic(self) -> float:
        return self.mono

    def sleep(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds
        self.polls += 1
        if self.polls == self._jump_after:
            self.wall += self._jump_by  # NTP steps the clock
        if self.polls >= self._max_polls:
            raise StopLoop


class FakeInterpreter:
    def __init__(self, model_path):
        pass

    def allocate_tensors(self):
        pass


class NoSignals:
    """`signal` module stub — pytest's main thread would accept the handlers,
    but installing them leaks into the rest of the session."""

    SIGINT = 2
    SIGTERM = 15

    def signal(self, *_args):
        return None


def fixed_datetime(moment):
    """`datetime` stub whose now() is `moment`, keeping strftime and the rest."""

    class _Fixed(type(moment)):
        @classmethod
        def now(cls, tz=None):
            return moment

    return _Fixed


class SunriseDatetime:
    """`datetime` stub that steps from `night` to `morning` on a given poll."""

    def __init__(self, clock: FakeTime, *, at_poll: int, night, morning):
        self._clock = clock
        self._at_poll = at_poll
        self._night = night
        self._morning = morning

    def now(self, tz=None):
        return self._morning if self._clock.polls >= self._at_poll else self._night
