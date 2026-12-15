class Matrix:
    """@brief A dense two-dimensional matrix backed by native C++ storage.

    @param rows Number of rows; must be positive.
    @param cols Number of columns; must be positive.
    @throws ValueError If either dimension is not positive.
    """

    def __init__(self, rows: int, cols: int) -> None: ...
    """@brief Number of matrix rows."""
    rows: int
    """@brief Number of matrix columns."""
    cols: int
    """@brief Matrix values stored as a list of rows."""
    data: list[list[float]]
    """@brief Fill the matrix with native random values."""
    def fill_random(self) -> None: ...
    """@brief Set every matrix value to zero."""
    def empty(self) -> None: ...
    """@brief Apply the ReLU function to each value in place."""
    def relu(self) -> None: ...
    """@brief Apply the sigmoid function to each value in place."""
    def sigmoid(self) -> None: ...
    """@brief Apply softmax independently to each row in place."""
    def softmax(self) -> None: ...
    """@brief Transpose this matrix in place."""
    def transpose(self) -> None: ...
