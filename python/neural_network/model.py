
from __future__ import annotations

import numpy as np

from .config import NNConfig
from .exceptions import NeuralNetworkError, ShapeError
from .native import require_native


class Model:
    """
    A neural network model backed by the native C++ implementation.

    The Python class handles input validation and provides a
    user-friendly interface. Numerical computations are performed in C++.
    """

    def __init__(self, config: NNConfig | None = None):
        """
        Initialize a neural network model.

        Args:
            config: Model configuration. Uses default settings if omitted.

        Raises:
            TypeError: If config is not a supported configuration.
            NeuralNetworkError: If native model initialization fails.
        """
        self.config = config if config is not None else NNConfig()

        if not isinstance(self.config, NNConfig):
            raise TypeError("config must be an NNConfig instance.")
        self.config.validate()

        try:
            nn = require_native()
            self._model = nn.Model(self.config.to_cpp_config())
        except (RuntimeError, ValueError) as e:
            raise NeuralNetworkError(
                f"Failed to initialize the model: {e}"
            ) from e

    def forward(self, input_data) -> list[list[float]]:
        """
        Perform a forward pass through the neural network.

        Args:
            input_data: Input features as a 1D or 2D array-like object.
                A 1D input represents a single sample.

        Returns:
            A 2D list containing the output values for each sample.

        Raises:
            ShapeError: If the input dimensions do not match the model.
            ValueError: If the input contains non-finite values.
            NeuralNetworkError: If the native forward pass fails.
        """
        try:
            values = np.asarray(input_data, dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ShapeError(
                "Input must contain valid numeric values."
            ) from e

        # Allow a single sample.
        if values.ndim == 1:
            values = values.reshape(1, -1)

        if values.ndim != 2:
            raise ShapeError(
                "Input must be a one-dimensional or two-dimensional array."
            )

        if values.shape[0] == 0 or values.shape[1] == 0:
            raise ShapeError("Input cannot be empty.")

        if values.shape[1] != self.config.input_size:
            raise ShapeError(
                f"Expected {self.config.input_size} input features, "
                f"but received {values.shape[1]}."
            )

        if not np.isfinite(values).all():
            raise ValueError("Input values must be finite.")

        try:
            return self._model.forward(values.tolist())
        except (RuntimeError, ValueError) as e:
            raise NeuralNetworkError(
                f"Forward pass failed: {e}"
            ) from e

    def predict(self, input_data) -> list[list[float]]:
        """
        Generate predictions using the neural network.

        Args:
            input_data: Input features as a 1D or 2D array-like object.

        Returns:
            A 2D list containing the output values for each sample.

        Note:
            The current C++ forward pass returns raw output values.
            These are not necessarily probabilities.
        """
        return self.forward(input_data)

    def __repr__(self) -> str:
        return (
            f"Model("
            f"input_size={self.config.input_size}, "
            f"hidden_size={self.config.hidden_size}, "
            f"hidden_layers={self.config.num_hidden_layers}, "
            f"output_size={self.config.output_size}"
            f")"
        )
