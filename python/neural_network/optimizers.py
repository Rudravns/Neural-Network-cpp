"""Native C++ optimizer types."""

from .exceptions import NativeModuleError

try:
    from ._native import Adam, AdamW, SGD
except ImportError as error:
    raise NativeModuleError(
        "The C++ extension could not be loaded. Build the _native CMake target "
        "before importing neural_network optimizers."
    ) from error

__all__ = ["Adam", "AdamW", "SGD"]
