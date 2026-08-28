"""The cat class id must come from the labelmap, not from a constant.

The old code hard-coded 17, which is the row `cat` sits on in labelmap.txt.
The model's output indices skip that file's leading '???' row, so 17 is what
the model emits for `dog` — the detector could never see a cat.

Nothing here is mocked and nothing is skipped: the real model from the README
is downloaded (hash-pinned), run on the two cat photos in docs/, and the id it
emits is compared with the id the code derives. No network, no model or no
interpreter means a red test, not a silent one.

Scope: this proves that the labelmap and the model named in the README agree.
It says nothing about a custom MODEL_PATH.
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cat_detector import class_id_for, load_labels

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:  # tflite-runtime has no wheels for Python 3.12+
    from ai_edge_litert.interpreter import Interpreter

MODEL_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/models/tflite/"
    "coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip"
)
MODEL_SHA256 = "a809cd290b4d6a2e8a9d5dad076e0bd695b8091974e0eed1052b480b2f21b6dc"

DOCS = Path(__file__).resolve().parent.parent / "docs"
CAT_PHOTOS = [DOCS / "cat_assembly.jpg", DOCS / "telegram.jpg"]
OLD_HARDCODED_ID = 17


@pytest.fixture(scope="session")
def model_files(tmp_path_factory):
    """Download and unpack the model the README tells people to use."""
    work = tmp_path_factory.mktemp("coco_ssd")
    archive = work / "model.zip"
    urllib.request.urlretrieve(MODEL_URL, archive)

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest == MODEL_SHA256, f"model archive changed upstream: {digest}"

    with zipfile.ZipFile(archive) as z:
        z.extractall(work)
    return work / "detect.tflite", work / "labelmap.txt"


@pytest.fixture(scope="session")
def interpreter(model_files):
    model_path, _ = model_files
    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    return interp


def top_detection(interp, image_path: Path) -> tuple[int, float]:
    """Run the model on one photo, return (class id, score) of the best box."""
    frame = cv2.imread(str(image_path))
    assert frame is not None, f"cannot read {image_path}"

    in_det = interp.get_input_details()
    out_det = interp.get_output_details()
    _, height, width, _ = in_det[0]["shape"]
    resized = cv2.resize(frame, (width, height))

    interp.set_tensor(in_det[0]["index"], np.expand_dims(resized, 0).astype(np.uint8))
    interp.invoke()
    classes = interp.get_tensor(out_det[1]["index"])[0]
    scores = interp.get_tensor(out_det[2]["index"])[0]

    best = int(np.argmax(scores))
    return int(classes[best]), float(scores[best])


@pytest.mark.parametrize("photo", CAT_PHOTOS, ids=lambda p: p.name)
def test_derived_id_matches_what_the_model_emits(interpreter, model_files, photo):
    _, labels_path = model_files
    expected = class_id_for(load_labels(labels_path))

    class_id, score = top_detection(interpreter, photo)
    assert score > 0.5, f"{photo.name}: nothing detected confidently ({score:.2f})"
    assert class_id == expected, (
        f"{photo.name}: model says class {class_id}, code derived {expected}"
    )


@pytest.mark.parametrize("photo", CAT_PHOTOS, ids=lambda p: p.name)
def test_old_hardcoded_id_never_fires(interpreter, photo):
    """The regression itself: 17 matches neither photo of Pavel's cat."""
    class_id, _ = top_detection(interpreter, photo)
    assert class_id != OLD_HARDCODED_ID


def test_offset_applies_only_to_the_leading_background_row(model_files):
    """'???' also fills gaps in COCO numbering, so only row 0 may be trusted."""
    _, labels_path = model_files
    with_background = load_labels(labels_path)
    assert with_background[0] == "???"
    assert with_background.count("???") > 1, "gap rows are what makes this subtle"

    without_background = with_background[1:]
    assert class_id_for(with_background) == class_id_for(without_background)
