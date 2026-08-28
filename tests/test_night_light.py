"""The LEDs must stay on for the whole night, not blink through it.

The lamps light the frame the camera hands back, so `mean_brightness` reads
the lamps, not the yard. Once they switch on the frame goes bright, the "it's
dark" condition stops holding, and the only thing left keeping them lit is the
LIGHT_ON_DURATION timer. When it expires the loop turns them off, the next
frame is dark again, and they come back on. That is a lamp blinking once a
minute from dusk to dawn — and every frame captured in the dark gap is one the
detector looks at unlit.
"""
from __future__ import annotations

from datetime import datetime

import pytest

from fakes import FRAME, FakeInterpreter, FakeTime, NoSignals, StopLoop, fixed_datetime

NIGHT = datetime(2026, 1, 1, 23, 0, 0)


def test_leds_stay_on_for_the_whole_night(cat_detector, monkeypatch, tmp_path):
    cd = cat_detector

    labels = tmp_path / "coco_labels.txt"
    labels.write_text("cat\n")

    duty_cycles = []
    clock = FakeTime(polls=20)  # 20 polls x 10s = 200 seconds of night

    monkeypatch.setattr(cd, "time", clock)
    monkeypatch.setattr(cd, "signal", NoSignals())
    monkeypatch.setattr(cd, "datetime", fixed_datetime(NIGHT))
    monkeypatch.setattr(cd.tflite, "Interpreter", FakeInterpreter)
    monkeypatch.setattr(cd, "capture_frame", lambda: FRAME)
    monkeypatch.setattr(cd, "detect_cat", lambda interpreter, frame: False)
    monkeypatch.setattr(cd, "send_telegram_photo", lambda path, caption="": None)
    monkeypatch.setattr(cd, "set_leds", lambda pwms, duty: duty_cycles.append(duty))
    monkeypatch.setattr(cd, "SAVE_DIR", tmp_path)
    monkeypatch.setattr(cd, "LABELS_PATH", labels)
    monkeypatch.setattr(cd, "POLL_INTERVAL_S", 10)

    with pytest.raises(StopLoop):
        cd.main()

    assert duty_cycles, "the LEDs were never switched on during the night"
    assert duty_cycles[0] == cd.PWM_DUTY_CYCLE
    assert 0 not in duty_cycles, (
        f"the LEDs were switched off {duty_cycles.count(0)} time(s) in a "
        f"200-second night: {duty_cycles}"
    )
