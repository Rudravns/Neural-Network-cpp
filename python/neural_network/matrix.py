from __future__ import annotations

from typing import TYPE_CHECKING

from .native import require_native
from .exceptions import ShapeError

if TYPE_CHECKING:
    from ._native import Matrix as NativeMatrix


class Matrix:
    """A two-dimensional matrix backed by the native C++ implementation."""

    def __init__(
        self,
        rows: int,
        cols: int,
        data: list[list[float]] | None = None
    ):
        """
        Initialize a matrix.

        Args:
            rows: Number of rows.
            cols: Number of columns.
            data: Optional 2D list containing initial values.

        Raises:
            ShapeError: If dimensions or data shape are invalid.
        """
        if rows <= 0 or cols <= 0:
            raise ShapeError("Matrix dimensions must be positive.")

        nn = require_native()
        self._matrix = nn.Matrix(rows, cols)

        if data is not None:
            if len(data) != rows or any(len(row) != cols for row in data):
                raise ShapeError("Data dimensions do not match matrix dimensions.")

            self._matrix.data = data

    @property
    def rows(self) -> int:
        """Number of rows in the matrix."""
        return self._matrix.rows

    @property
    def cols(self) -> int:
        """Number of columns in the matrix."""
        return self._matrix.cols

    @property
    def data(self) -> list[list[float]]:
        """Return the matrix values as a 2D list."""
        return self._matrix.data

    def fill_random(self) -> None:
        """Fill the matrix with randomly initialized values."""
        self._matrix.fill_random()

    def relu(self) -> None:
        """Apply the ReLU activation function in place."""
        self._matrix.relu()

    def sigmoid(self) -> None:
        """Apply the sigmoid activation function in place."""
        self._matrix.sigmoid()

    def softmax(self) -> None:
        """Apply the softmax function in place."""
        self._matrix.softmax()

    def transpose(self) -> "Matrix":
        """
        Return the transpose of this matrix.

        Returns:
            A new Matrix with rows and columns swapped.
        """
        transposed = [list(values) for values in zip(*self.data)]
        return Matrix(self.cols, self.rows, transposed)

    def get_raw(self) -> NativeMatrix:
        """Return the underlying native matrix."""
        return self._matrix

    @classmethod
    def from_cpp(cls, matrix: NativeMatrix) -> "Matrix":
        """Create a Python Matrix wrapper around an existing native matrix."""
        instance = cls.__new__(cls)
        instance._matrix = matrix
        return instance

    def __repr__(self) -> str:
        return f"Matrix({self.rows}, {self.cols}, {self.data})"