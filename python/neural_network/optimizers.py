from __future__ import annotations

from typing import Sequence

import numpy as np

from .exceptions import ConfigurationError, ShapeError


def _validate_learning_rate(learning_rate: float) -> None:
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigurationError("learning_rate must be a positive finite number.")


def _validated_gradients(
    parameters: Sequence[np.ndarray], gradients: Sequence[np.ndarray]
) -> list[np.ndarray]:
    if len(parameters) != len(gradients):
        raise ShapeError("parameters and gradients must have the same length.")

    result = []
    for parameter, gradient in zip(parameters, gradients):
        if not isinstance(parameter, np.ndarray):
            raise TypeError("parameters must be NumPy arrays.")
        if not np.issubdtype(parameter.dtype, np.floating):
            raise TypeError("parameter arrays must have a floating-point dtype.")
        if not parameter.flags.writeable:
            raise ValueError("parameter arrays must be writable.")

        values = np.asarray(gradient, dtype=np.float64)
        if values.shape != parameter.shape:
            raise ShapeError("each gradient must match its parameter's shape.")
        result.append(values)
    return result


class SGD:
    """In-place stochastic gradient descent with optional momentum."""

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        _validate_learning_rate(learning_rate)
        if not np.isfinite(momentum) or not 0 <= momentum < 1:
            raise ConfigurationError("momentum must be in the range [0, 1).")
        self.learning_rate = learning_rate
        self.momentum = momentum
        self._velocity: list[np.ndarray] | None = None

    def step(
        self, parameters: Sequence[np.ndarray], gradients: Sequence[np.ndarray]
    ) -> None:
        gradient_values = _validated_gradients(parameters, gradients)
        if self._velocity is None:
            self._velocity = [np.zeros_like(parameter) for parameter in parameters]
        if len(self._velocity) != len(parameters):
            raise ShapeError("parameter count changed after optimizer initialization.")

        for parameter, gradient, velocity in zip(
            parameters, gradient_values, self._velocity
        ):
            if parameter.shape != velocity.shape:
                raise ShapeError("parameter shape changed after optimizer initialization.")
            velocity *= self.momentum
            velocity += gradient
            parameter -= self.learning_rate * velocity


class Adam:
    """In-place Adam optimizer."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        _validate_learning_rate(learning_rate)
        if not np.isfinite(beta1) or not 0 <= beta1 < 1:
            raise ConfigurationError("beta1 must be in the range [0, 1).")
        if not np.isfinite(beta2) or not 0 <= beta2 < 1:
            raise ConfigurationError("beta2 must be in the range [0, 1).")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ConfigurationError("epsilon must be a positive finite number.")

        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._step_count = 0
        self._first_moment: list[np.ndarray] | None = None
        self._second_moment: list[np.ndarray] | None = None

    def step(
        self, parameters: Sequence[np.ndarray], gradients: Sequence[np.ndarray]
    ) -> None:
        gradient_values = _validated_gradients(parameters, gradients)
        if self._first_moment is None:
            self._first_moment = [np.zeros_like(parameter) for parameter in parameters]
            self._second_moment = [np.zeros_like(parameter) for parameter in parameters]
        if len(self._first_moment) != len(parameters):
            raise ShapeError("parameter count changed after optimizer initialization.")

        self._step_count += 1
        correction1 = 1 - self.beta1**self._step_count
        correction2 = 1 - self.beta2**self._step_count
        for parameter, gradient, first, second in zip(
            parameters, gradient_values, self._first_moment, self._second_moment
        ):
            if parameter.shape != first.shape or parameter.shape != second.shape:
                raise ShapeError("parameter shape changed after optimizer initialization.")
            first *= self.beta1
            first += (1 - self.beta1) * gradient
            second *= self.beta2
            second += (1 - self.beta2) * np.square(gradient)
            parameter -= (
                self.learning_rate
                * (first / correction1)
                / (np.sqrt(second / correction2) + self.epsilon)
            )


class AdamW(Adam):
    """Adam with decoupled weight decay."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        super().__init__(learning_rate, beta1, beta2, epsilon)
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ConfigurationError("weight_decay must be non-negative and finite.")
        self.weight_decay = weight_decay

    def step(
        self, parameters: Sequence[np.ndarray], gradients: Sequence[np.ndarray]
    ) -> None:
        gradient_values = _validated_gradients(parameters, gradients)
        if self._first_moment is not None:
            if len(self._first_moment) != len(parameters):
                raise ShapeError("parameter count changed after optimizer initialization.")
            if any(
                parameter.shape != moment.shape
                for parameter, moment in zip(parameters, self._first_moment)
            ):
                raise ShapeError("parameter shape changed after optimizer initialization.")

        for parameter in parameters:
            parameter *= 1 - self.learning_rate * self.weight_decay
        super().step(parameters, gradient_values)
