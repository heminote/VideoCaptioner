"""Tests for the workflow auto-start countdown bar."""

import sys

import pytest
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from videocaptioner.ui.components.StepCountdownBar import StepCountdownBar


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication(sys.argv)
    yield app


@pytest.fixture
def bar(qapp):
    widget = StepCountdownBar()
    yield widget
    widget.discard()


def test_zero_seconds_starts_immediately(bar):
    calls = []
    bar.schedule("step", 0, lambda: calls.append(1))

    assert calls == [1]
    assert not bar.is_pending


def test_runs_once_after_countdown(bar):
    calls = []
    bar.schedule("step", 1, lambda: calls.append(1))
    assert calls == [] and bar.is_pending

    QTest.qWait(1300)

    assert calls == [1]
    assert not bar.is_pending
    QTest.qWait(1200)
    assert calls == [1]


def test_pause_holds_until_start_now(bar):
    calls = []
    bar.schedule("step", 1, lambda: calls.append(1))
    bar.toggle_pause()

    QTest.qWait(1300)
    assert calls == [] and bar.is_pending

    bar.start_now()
    assert calls == [1]


def test_cancel_and_discard_never_run(bar):
    calls, cancelled = [], []
    bar.cancelled.connect(cancelled.append)

    bar.schedule("first", 1, lambda: calls.append("first"))
    bar.cancel()
    bar.schedule("second", 1, lambda: calls.append("second"))
    bar.discard()
    QTest.qWait(1300)

    assert calls == []
    assert cancelled == ["first"]


def test_new_schedule_replaces_pending(bar):
    calls = []
    bar.schedule("old", 1, lambda: calls.append("old"))
    bar.schedule("new", 1, lambda: calls.append("new"))

    QTest.qWait(1300)

    assert calls == ["new"]
