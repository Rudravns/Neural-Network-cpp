from typing import Sequence
from .config import NNConfig

_native: object

class Model:
    """@brief Native feed-forward neural-network model.

    @param config Network architecture and runtime settings.
    @throws ConfigurationError If the configuration has invalid dimensions
        or an unsupported activation.
    """

    def __init__(self, config: NNConfig) -> None: ...
    @property
    def config(self) -> NNConfig: ...
    """@brief Run a batch of input samples through the model.

    @param input_data A non-empty sequence of equally sized input rows. Each
        row must contain ``config.input_size`` values.
    @return Output activations as a list of rows, one row per sample.
    @throws ShapeError If the batch is empty, a row is empty, or an input row
        has the wrong width.
    """
    def forward(
        self, input_data: Sequence[Sequence[float]]
    ) -> list[list[float]]: ...
