import ctypes
import sys
from collections.abc import Callable


_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002
_ES_CONTINUOUS = 0x80000000
_CAMERA_AWAKE_STATE = (
    _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED
)


def _set_windows_execution_state(state: int) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    set_execution_state = kernel32.SetThreadExecutionState
    set_execution_state.argtypes = [ctypes.c_uint]
    set_execution_state.restype = ctypes.c_uint
    if set_execution_state(state) == 0:
        error_code = ctypes.get_last_error()
        raise OSError(
            error_code,
            "SetThreadExecutionState failed: "
            f"{ctypes.FormatError(error_code)}",
        )


class CameraAwakeInhibitor:
    def __init__(
        self,
        set_execution_state: Callable[[int], None] | None = None,
    ) -> None:
        self._set_execution_state = (
            set_execution_state
            if set_execution_state is not None
            else (
                _set_windows_execution_state
                if sys.platform == "win32"
                else None
            )
        )
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def acquire(self) -> None:
        if self._active:
            return
        if self._set_execution_state is not None:
            self._set_execution_state(_CAMERA_AWAKE_STATE)
        self._active = True

    def release(self) -> None:
        if not self._active:
            return
        if self._set_execution_state is not None:
            self._set_execution_state(_ES_CONTINUOUS)
        self._active = False
