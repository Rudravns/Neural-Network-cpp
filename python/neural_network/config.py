from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .exceptions import ConfigurationError
from .native import require_native

if TYPE_CHECKING:
    from ._native import NNConfig as NativeConfig


class NNConfig:
    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 256,
        num_hidden_layers: int = 2,
        output_size: int = 10,
        activation: str = "relu",
        use_bias: bool = True,
        dropout: float = 0.2,
        weight_decay: float = 1e-4,
        use_batch_norm: bool = False,
        batch_size: int = 64,
        epochs: int = 50,
        learning_rate: float = 0.001,
        optimizer: str = "adam",
        loss_fn: str = "cross_entropy",
        lr_step_size: int = 15,
        lr_gamma: float = 0.5,
        early_stopping_patience: int = 5,
        random_seed: int = 42,
        log_interval: int = 5,
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.output_size = output_size
        self.activation = activation
        self.use_bias = use_bias
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.use_batch_norm = use_batch_norm
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.lr_step_size = lr_step_size
        self.lr_gamma = lr_gamma
        self.early_stopping_patience = early_stopping_patience
        self.random_seed = random_seed
        self.log_interval = log_interval

        self.validate()

    def validate(self) -> None:
        for key, value in vars(self).items():
            self.__check_for_errors(key, value)

    def to_cpp_config(self) -> NativeConfig:
        self.validate()
        config = require_native().NNConfig()

        for key, value in vars(self).items():
            setattr(config, key, value)

        return config

    def __check_for_errors(self, key: str, value: object) -> None:
        integer_fields = {
            "input_size", "hidden_size", "num_hidden_layers",
            "output_size", "batch_size", "epochs", "lr_step_size",
            "early_stopping_patience", "random_seed", "log_interval"
        }

        positive_float_fields = {"learning_rate", "lr_gamma"}
        non_negative_float_fields = {"dropout", "weight_decay"}

        string_fields = {"activation", "optimizer", "loss_fn"}
        boolean_fields = {"use_bias", "use_batch_norm"}

        if key in integer_fields:
            if type(value) is not int or value <= 0:
                raise ConfigurationError(f"{key} must be a positive integer.")

        elif key in positive_float_fields:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ConfigurationError(f"{key} must be a number.")

            if not math.isfinite(value) or value <= 0:
                raise ConfigurationError(f"{key} must be positive and finite.")

        elif key in non_negative_float_fields:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ConfigurationError(f"{key} must be a number.")

            if not math.isfinite(value) or value < 0:
                raise ConfigurationError(f"{key} must be non-negative and finite.")

            if key == "dropout" and value >= 1:
                raise ConfigurationError("dropout must be less than 1.")

        elif key in string_fields:
            if not isinstance(value, str):
                raise ConfigurationError(f"{key} must be a string.")

        elif key in boolean_fields:
            if not isinstance(value, bool):
                raise ConfigurationError(f"{key} must be a boolean.")

        if key == "activation" and value not in ("relu", "sigmoid"):
            raise ConfigurationError("Unsupported activation function.")

        if key == "optimizer" and value not in ("sgd", "adam", "adamw"):
            raise ConfigurationError("Unsupported optimizer.")

        if key == "loss_fn" and value not in ("mse", "cross_entropy"):
            raise ConfigurationError("Unsupported loss function.")