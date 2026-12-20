try:
    from . import _native
except ImportError as error:
    _native = None
    _native_import_error = error
else:
    _native_import_error = None

from .exceptions import NativeModuleError


def require_native():
    if _native is None:
        raise NativeModuleError(
            "The native extension is unavailable. Build the _native CMake target "
            "and check its runtime dependencies."
        ) from _native_import_error
    return _native
