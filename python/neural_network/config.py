"""@file config.py
@brief Python-facing configuration type implemented by the C++ extension.

The exported :class:`NNConfig` object is the native C++ configuration. This
module contains no Python-side configuration logic.
"""

from .exceptions import NativeModuleError

try:
    from ._native import NNConfig
except ImportError as error:
    raise NativeModuleError(
        "The C++ extension could not be loaded. Build the _native CMake target "
        "before importing neural_network classes."
    ) from error

__all__ = ["NNConfig"]