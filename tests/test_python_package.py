import struct
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from neural_network import (
    Adam,
    AdamW,
    ConfigurationError,
    DatasetFormatError,
    Model,
    NNConfig,
    NativeModuleError,
    SGD,
    ShapeError,
    load_mnist_images,
    load_mnist_labels,
)
from neural_network.native import require_native

try:
    require_native()
except NativeModuleError:
    NATIVE_EXTENSION_AVAILABLE = False
else:
    NATIVE_EXTENSION_AVAILABLE = True


class ConfigTests(unittest.TestCase):
    def test_rejects_non_positive_layer_sizes(self):
        with self.assertRaises(ConfigurationError):
            NNConfig(input_size=0)


class OptimizerTests(unittest.TestCase):
    def test_sgd_updates_parameters_in_place(self):
        parameter = np.array([1.0, -1.0])
        SGD(learning_rate=0.1).step([parameter], [np.array([2.0, 4.0])])
        np.testing.assert_allclose(parameter, [0.8, -1.4])

    def test_adam_rejects_gradient_shape_mismatch(self):
        with self.assertRaises(ShapeError):
            Adam().step([np.zeros(2)], [np.zeros(3)])

    def test_adamw_applies_decoupled_weight_decay(self):
        parameter = np.array([2.0])
        AdamW(learning_rate=0.1, weight_decay=0.5).step(
            [parameter], [np.zeros(1)]
        )
        self.assertLess(parameter[0], 2.0)


@unittest.skipUnless(
    NATIVE_EXTENSION_AVAILABLE, "build the native extension to test native wrappers"
)
class ModelTests(unittest.TestCase):
    def test_forward_returns_one_output_row_per_input(self):
        model = Model(
            NNConfig(input_size=2, hidden_size=3, num_hidden_layers=1, output_size=2)
        )
        result = model.forward([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 2)

    def test_forward_rejects_wrong_input_width(self):
        model = Model(
            NNConfig(input_size=2, hidden_size=3, num_hidden_layers=1, output_size=2)
        )
        with self.assertRaises(ShapeError):
            model.forward([[1.0]])

    def test_model_revalidates_mutated_configuration(self):
        config = NNConfig(input_size=2, hidden_size=3, num_hidden_layers=1, output_size=2)
        config.input_size = 0
        with self.assertRaises(ConfigurationError):
            Model(config)


@unittest.skipUnless(
    NATIVE_EXTENSION_AVAILABLE, "build the native extension to test native wrappers"
)
class MatrixTests(unittest.TestCase):
    def test_transpose_returns_a_transposed_copy(self):
        from neural_network import Matrix

        matrix = Matrix(2, 3, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        transposed = matrix.transpose()
        self.assertEqual(transposed.data, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        self.assertEqual(matrix.data, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


class DatasetTests(unittest.TestCase):
    def test_loads_idx_image_and_label_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_file = root / "images.idx3-ubyte"
            label_file = root / "labels.idx1-ubyte"
            image_file.write_bytes(
                struct.pack(">IIII", 2051, 1, 1, 2) + bytes([3, 255])
            )
            label_file.write_bytes(struct.pack(">II", 2049, 1) + bytes([7]))

            np.testing.assert_array_equal(load_mnist_images(image_file), [[[3, 255]]])
            np.testing.assert_array_equal(load_mnist_labels(label_file), [7])

    def test_rejects_truncated_image_payload(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_file = Path(temporary_directory) / "bad-images.idx3-ubyte"
            image_file.write_bytes(struct.pack(">IIII", 2051, 1, 2, 2) + b"\x00")
            with self.assertRaises(DatasetFormatError):
                load_mnist_images(image_file)


if __name__ == "__main__":
    unittest.main()
