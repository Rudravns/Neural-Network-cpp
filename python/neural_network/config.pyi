class NNConfig:
    """@brief Configuration values for the native neural-network model.

    @details
    Instances are created by the C++ extension. Values are mutable after
    construction; model construction validates the supported architecture
    settings.
    """

    def __init__(
        self,
        *,
        input_size: int = 784,
        hidden_size: int = 256,
        num_hidden_layers: int = 2,
        output_size: int = 10,
        activation: str = "relu",
        use_bias: bool = True,
        dropout: float = 0.2,
        weight_decay: float = 0.0001,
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
    ) -> None: ...

    """@brief Number of features in each input sample."""
    input_size: int
    """@brief Width of every hidden layer."""
    hidden_size: int
    """@brief Number of hidden layers."""
    num_hidden_layers: int
    """@brief Number of output values produced by the model."""
    output_size: int
    """@brief Hidden-layer activation; currently ``"relu"`` or ``"sigmoid"``."""
    activation: str
    """@brief Whether model layers use bias values."""
    use_bias: bool
    """@brief Dropout rate, in the range [0, 1)."""
    dropout: float
    """@brief L2 weight-decay strength."""
    weight_decay: float
    """@brief Whether batch normalization is enabled."""
    use_batch_norm: bool
    """@brief Number of samples per training batch."""
    batch_size: int
    """@brief Number of training epochs."""
    epochs: int
    """@brief Optimizer learning rate."""
    learning_rate: float
    """@brief Optimizer name, such as ``"sgd"``, ``"adam"``, or ``"adamw"``."""
    optimizer: str
    """@brief Loss-function name, such as ``"mse"`` or ``"cross_entropy"``."""
    loss_fn: str
    """@brief Number of epochs between learning-rate schedule steps."""
    lr_step_size: int
    """@brief Multiplicative learning-rate decay factor."""
    lr_gamma: float
    """@brief Epoch patience used for early stopping."""
    early_stopping_patience: int
    """@brief Seed used by native randomized initialization."""
    random_seed: int
    """@brief Interval, in epochs, for reporting training metrics."""
    log_interval: int
