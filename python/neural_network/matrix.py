"""@file matrix.py
@brief Python-facing matrix type implemented by the C++ extension.

The exported :class:`Matrix` object owns its matrix data and operations in
native C++ code. This module only re-exports that type.
"""

from .exceptions import NativeModuleError

try:
    from ._native import Matrix
except ImportError as error:
    raise NativeModuleError(
        "The C++ extension could not be loaded. Build the _native CMake target "
        "before importing neural_network classes."
    ) from error

__all__ = ["Matrix"]