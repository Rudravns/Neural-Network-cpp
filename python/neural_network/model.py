"""@file model.py
@brief Python-facing neural-network model implemented by the C++ extension.

The exported :class:`Model` runs inference in native C++. This module only
re-exports that type.
"""

from .exceptions import NativeModuleError

try:
    from importlib import import_module

    _native = import_module(f"{__package__}._native")
    Model = getattr(_native, "Model")
except ImportError as error:
    raise NativeModuleError(
        "The C++ extension could not be loaded. Build the _native CMake target "
        "before importing neural_network classes."
    ) from error

__all__ = ["Model"]