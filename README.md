# Neural Network C++

A C++20 neural-network core exposed through a Python package.

```text
cpp/
├── include/
│   ├── model.h
│   ├── matrix.h
│   └── config.h
├── src/
└── bindings.cpp
python/
└── neural_network/
    ├── __init__.py
    ├── model.py
    ├── config.py
    ├── optimizers.py
    ├── datasets.py
    └── exceptions.py
tests/
examples/
├── mnist.py
└── test_image.py
```

The MNIST dataset remains in `Dataset/MNIST/`.

## Requirements

- C++20 compiler
- CMake 3.20 or newer
- Python 3.10 or newer

Install the Python dependencies:

```text
python -m pip install -r requirements.txt
```

Build the native Python extension:

```text
cmake -S . -B build -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build --config Release
```

On Windows PowerShell, use `./build_python.ps1 -RunTest`.

The Python package lives under `python/`; add that directory to `PYTHONPATH`
when using it outside the examples. `NNConfig`, `Matrix`, `Model`, `SGD`,
`Adam`, and `AdamW` are native C++ types re-exported by the Python modules;
Python stub files provide editor hints and documentation. The current native
`Model` provides forward inference, and C++ does not yet expose training or
parameter gradients.

Run the unit tests from the project root:

```text
python -m unittest discover -s tests
```
