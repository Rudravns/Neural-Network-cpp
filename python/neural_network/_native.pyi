class NNConfig:
    input_size: int
    hidden_size: int
    num_hidden_layers: int
    output_size: int
    activation: str
    use_bias: bool
    dropout: float
    weight_decay: float
    use_batch_norm: bool
    batch_size: int
    epochs: int
    learning_rate: float
    optimizer: str
    loss_fn: str
    lr_step_size: int
    lr_gamma: float
    early_stopping_patience: int
    random_seed: int
    log_interval: int

    def __init__(self) -> None: ...


class Matrix:
    rows: int
    cols: int
    data: list[list[float]]

    def __init__(self, rows: int, cols: int) -> None: ...
    def fill_random(self) -> None: ...
    def empty(self) -> None: ...
    def relu(self) -> None: ...
    def sigmoid(self) -> None: ...
    def softmax(self) -> None: ...
    def transpose(self) -> None: ...
    def __str__(self) -> str: ...


class Model:
    config: NNConfig

    def __init__(self, config: NNConfig) -> None: ...
    def forward(self, input_data: list[list[float]]) -> list[list[float]]: ...
