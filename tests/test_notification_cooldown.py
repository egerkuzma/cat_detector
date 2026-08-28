"""The notification cooldown must survive a backwards jump of the wall clock.

A Raspberry Pi has no RTC. It boots with a stale clock and NTP steps it once
the network is up, which can move the clock hours backwards. Every timer in
main() is a difference between two samples of the same clock, so a backwards
step makes `now - last_sent_time` negative and the cooldown never expires
again until the clock catches up. Nothing is logged: the detector keeps
polling, keeps finding the cat, and silently sends nothing.
"""
from __future__ import annotations

import numpy as np
import pytest

FRAME = np.zeros((4, 4, 3), dtype=np.uint8)


class _StopLoop(Exception):
    """Breaks out of main()'s `while True` once the timeline is done."""


class FakeTime:
    """Stand-in for the `time` module with a wall clock we can step."""

    def __init__(self, *, polls: int, jump_after: int, jump_by: float):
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
            raise _StopLoop


class FakeInterpreter:
    def __init__(self, model_path):
        pass

    def allocate_tensors(self):
        pass


def test_cooldown_survives_ntp_stepping_the_clock_backwards(
    cat_detector, monkeypatch, tmp_path
):
    cd = cat_detector

    labels = tmp_path / "coco_labels.txt"
    labels.write_text("cat\n")

    sent = []
    clock = FakeTime(polls=8, jump_after=1, jump_by=-7200.0)

    monkeypatch.setattr(cd, "time", clock)
    monkeypatch.setattr(cd, "signal", _NoSignals())
    monkeypatch.setattr(cd.tflite, "Interpreter", FakeInterpreter)
    monkeypatch.setattr(cd, "capture_frame", lambda: FRAME)
    monkeypatch.setattr(cd, "detect_cat", lambda interpreter, frame: True)
    monkeypatch.setattr(cd, "mean_brightness", lambda frame: 200.0)
    monkeypatch.setattr(
        cd, "send_telegram_photo", lambda path, caption="": sent.append(path)
    )
    monkeypatch.setattr(cd, "SAVE_DIR", tmp_path)
    monkeypatch.setattr(cd, "LABELS_PATH", labels)
    monkeypatch.setattr(cd, "NOTIFICATION_INTERVAL", 30)
    monkeypatch.setattr(cd, "POLL_INTERVAL_S", 10)

    with pytest.raises(_StopLoop):
        cd.main()

    # The cat is in every frame and 70 seconds of polling happen after the
    # jump, so the 30-second cooldown must expire at least once more.
    assert len(sent) >= 2, (
        f"only {len(sent)} photo(s) sent: the cooldown froze when the clock "
        f"stepped backwards"
    )


class _NoSignals:
    SIGINT = 2
    SIGTERM = 15

    def signal(self, *_args):
        return None
