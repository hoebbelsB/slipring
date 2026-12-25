"""The outline tracker on a real person: frames of the demo clip. Needs the downloaded model."""
import logging
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from slipring.matte import MODEL, SIZE, Matte

DEMO = Path(__file__).resolve().parent.parent / "docs/media/slipring-demo.mp4"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run tools/fetch_models.py first")


@pytest.fixture(scope="module")
def frames():
    video = cv2.VideoCapture(str(DEMO))
    for _ in range(270):  # the clip starts with an empty chair; he is there from 4 to 6 seconds
        video.grab()
    return [cv2.resize(video.read()[1], (1920, 1080)) for _ in range(10)]


@pytest.fixture
def matte():
    return Matte()


def test_finds_the_person(matte, frames):
    for frame in frames:
        person = matte.update(frame)
    assert matte.healthy and person.shape == SIZE[::-1] and person.dtype == np.float32
    assert 0 <= person.min() and person.max() <= 1
    assert 0.12 < (person > 0.5).mean() < 0.25
    assert person[330:480, 300:420].mean() > 0.95 and person[:, :200].max() < 0.05  # his chest, and the empty left edge


def test_nobody_in_an_empty_picture(matte):
    for _ in range(5):
        person = matte.update(np.full((1080, 1920, 3), 90, np.uint8))
    assert matte.healthy and (person > 0.5).mean() < 0.001


def test_an_outline_is_not_overwritten_by_the_next(matte, frames):
    """The engine draws an outline while the next one is being made."""
    first = matte.update(frames[0])
    kept = first.copy()
    matte.update(frames[-1][:, ::-1].copy())
    assert (first == kept).all()


def test_remembers_frames_until_reset(matte, frames):
    fresh = matte.update(frames[0])
    assert np.abs(matte.update(frames[0]) - fresh).max() > 0.001
    matte.reset()
    assert np.abs(matte.update(frames[0]) - fresh).max() < 0.001


def test_failure_is_reported_and_recovered_from(matte, frames, caplog):
    with caplog.at_level(logging.ERROR):
        assert not matte.update(None).any()
    assert not matte.healthy and "Outline tracking failed" in caplog.text
    assert matte.update(frames[0]).any() and matte.healthy


def test_nothing_is_reported_to_anyone(tmp_path):
    """OpenVINO's telemetry leaves an analytics ID in the home folder and connects to Google when it is imported."""
    code = "import sys, slipring.matte as m; m.Matte(); print([k for k in sys.modules if k.startswith('openvino_telemetry.')])"
    done = subprocess.run([sys.executable, "-c", code], env={"HOME": str(tmp_path)}, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]" and not list(tmp_path.iterdir())
