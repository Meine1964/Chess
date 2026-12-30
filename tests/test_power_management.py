import pytest

from src.chess_camera.power_management import CameraAwakeInhibitor


def test_camera_awake_inhibitor_acquires_and_releases_once() -> None:
    states: list[int] = []
    inhibitor = CameraAwakeInhibitor(states.append)

    inhibitor.acquire()
    inhibitor.acquire()
    assert inhibitor.active

    inhibitor.release()
    inhibitor.release()
    assert not inhibitor.active
    assert states == [0x80000003, 0x80000000]


def test_camera_awake_inhibitor_preserves_state_after_api_failure() -> None:
    def fail(_state: int) -> None:
        raise OSError("execution state unavailable")

    inhibitor = CameraAwakeInhibitor(fail)

    with pytest.raises(OSError, match="execution state unavailable"):
        inhibitor.acquire()
    assert not inhibitor.active


def test_camera_awake_inhibitor_keeps_active_state_after_release_failure() -> None:
    calls = 0

    def fail_release(_state: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("execution state unavailable")

    inhibitor = CameraAwakeInhibitor(fail_release)
    inhibitor.acquire()

    with pytest.raises(OSError, match="execution state unavailable"):
        inhibitor.release()
    assert inhibitor.active
