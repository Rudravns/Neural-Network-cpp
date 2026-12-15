
#ifndef __INTELLISENSE__

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <exception>
#include <string>
#include <vector>

#include "config.h"
#include "matrix.h"
#include "model.h"

namespace py = pybind11;

namespace {

struct ConfigurationErrorCpp : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct ShapeErrorCpp : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct SGD
{
    double learning_rate;

    explicit SGD(double learning_rate = 0.01) : learning_rate(learning_rate) {}

    void step(py::sequence parameters, py::sequence gradients)
    {
        if (parameters.size() != gradients.size()) {
            throw ShapeErrorCpp(
                "parameters and gradients must contain the same number of arrays.");
        }

        for (py::size_t i = 0; i < parameters.size(); ++i) {
            auto parameter = py::array_t<double, py::array::c_style>::ensure(parameters[i]);
            auto gradient = py::array_t<double, py::array::c_style>::ensure(gradients[i]);
            if (!parameter || !gradient) {
                throw ShapeErrorCpp("parameters and gradients must be arrays.");
            }
            if (parameter.size() != gradient.size()) {
                throw ShapeErrorCpp(
                    "parameter and gradient shapes must match.");
            }

            auto parameter_view = parameter.mutable_unchecked<1>();
            auto gradient_view = gradient.unchecked<1>();
            for (py::ssize_t j = 0; j < parameter_view.shape(0); ++j) {
                parameter_view(j) -= learning_rate * gradient_view(j);
            }
        }
    }
};

struct AdamBase
{
    double learning_rate;
    double weight_decay;
    double beta1;
    double beta2;
    double epsilon;
    py::ssize_t step_number = 0;
    bool decoupled_weight_decay;
    std::vector<std::vector<double>> first_moments;
    std::vector<std::vector<double>> second_moments;

    AdamBase(double learning_rate, double weight_decay, double beta1,
             double beta2, double epsilon, bool decoupled_weight_decay = false)
        : learning_rate(learning_rate),
          weight_decay(weight_decay),
          beta1(beta1),
          beta2(beta2),
          epsilon(epsilon),
          decoupled_weight_decay(decoupled_weight_decay) {}

    void step(py::sequence parameters, py::sequence gradients)
    {
        if (parameters.size() != gradients.size()) {
            throw ShapeErrorCpp(
                "parameters and gradients must contain the same number of arrays.");
        }

        ++step_number;
        if (first_moments.size() < parameters.size()) {
            first_moments.resize(parameters.size());
            second_moments.resize(parameters.size());
        }

        const double bias_correction1 = 1.0 - std::pow(beta1, step_number);
        const double bias_correction2 = 1.0 - std::pow(beta2, step_number);

        for (py::size_t i = 0; i < parameters.size(); ++i) {
            auto parameter = py::array_t<double, py::array::c_style>::ensure(parameters[i]);
            auto gradient = py::array_t<double, py::array::c_style>::ensure(gradients[i]);
            if (!parameter || !gradient) {
                throw ShapeErrorCpp("parameters and gradients must be arrays.");
            }
            if (parameter.size() != gradient.size()) {
                throw ShapeErrorCpp(
                    "parameter and gradient shapes must match.");
            }
            if (parameter.ndim() != 1 || gradient.ndim() != 1) {
                throw ShapeErrorCpp(
                    "parameters and gradients must be one-dimensional arrays.");
            }

            auto& first = first_moments[i];
            auto& second = second_moments[i];
            if (first.size() != static_cast<std::size_t>(parameter.size())) {
                first.assign(parameter.size(), 0.0);
                second.assign(parameter.size(), 0.0);
            }

            auto parameter_view = parameter.mutable_unchecked<1>();
            auto gradient_view = gradient.unchecked<1>();
            for (py::ssize_t j = 0; j < parameter_view.shape(0); ++j) {
                first[j] = beta1 * first[j] + (1.0 - beta1) * gradient_view(j);
                second[j] = beta2 * second[j]
                    + (1.0 - beta2) * gradient_view(j) * gradient_view(j);
                const double corrected_first = first[j] / bias_correction1;
                const double corrected_second = second[j] / bias_correction2;
                if (decoupled_weight_decay) {
                    parameter_view(j) *= 1.0 - learning_rate * weight_decay;
                }
                parameter_view(j) -= learning_rate
                    * (corrected_first
                       / (std::sqrt(corrected_second) + epsilon));
            }
        }
    }
};

struct Adam : AdamBase
{
    Adam(double learning_rate = 0.001, double beta1 = 0.9,
         double beta2 = 0.999, double epsilon = 1e-8)
        : AdamBase(learning_rate, 0.0, beta1, beta2, epsilon) {}
};

struct AdamW : AdamBase
{
    AdamW(double learning_rate = 0.001, double weight_decay = 0.01,
          double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)
        : AdamBase(learning_rate, weight_decay, beta1, beta2, epsilon, true) {}
};

} // namespace

static void register_native_exceptions()
{
    py::register_exception_translator([](std::exception_ptr pointer) {
        try {
            std::rethrow_exception(pointer);
        } catch (const ConfigurationErrorCpp& error) {
            py::object exception_class =
                py::module_::import("neural_network.exceptions")
                    .attr("ConfigurationError");
            PyErr_SetObject(exception_class.ptr(), py::str(error.what()).ptr());
        } catch (const ShapeErrorCpp& error) {
            py::object exception_class =
                py::module_::import("neural_network.exceptions")
                    .attr("ShapeError");
            PyErr_SetObject(exception_class.ptr(), py::str(error.what()).ptr());
        }
    });
}

PYBIND11_MODULE(_native, module)
{
    module.doc() = "C++ neural network module";
    register_native_exceptions();

    py::class_<NNConfig>(
        module, "NNConfig",
        R"doc(@brief Configuration values for the native neural-network model.

Instances are created by the C++ extension. Values are mutable after
construction; model construction validates supported architecture settings.)doc")
        .def(py::init<>())
        .def(py::init([](py::kwargs kwargs) {
            NNConfig config;

            auto set_field = [&kwargs](const char* name, auto& value) {
                if (kwargs.contains(name)) {
                    value = py::cast<std::remove_cv_t<std::remove_reference_t<decltype(value)>>>(kwargs[name]);
                }
            };

            set_field("input_size", config.input_size);
            set_field("hidden_size", config.hidden_size);
            set_field("num_hidden_layers", config.num_hidden_layers);
            set_field("output_size", config.output_size);
            set_field("activation", config.activation);
            set_field("use_bias", config.use_bias);
            set_field("dropout", config.dropout);
            set_field("weight_decay", config.weight_decay);
            set_field("use_batch_norm", config.use_batch_norm);
            set_field("batch_size", config.batch_size);
            set_field("epochs", config.epochs);
            set_field("learning_rate", config.learning_rate);
            set_field("optimizer", config.optimizer);
            set_field("loss_fn", config.loss_fn);
            set_field("lr_step_size", config.lr_step_size);
            set_field("lr_gamma", config.lr_gamma);
            set_field("early_stopping_patience", config.early_stopping_patience);
            set_field("random_seed", config.random_seed);
            set_field("log_interval", config.log_interval);

            const std::vector<std::string> allowed_fields{
                "input_size", "hidden_size", "num_hidden_layers", "output_size",
                "activation", "use_bias", "dropout", "weight_decay",
                "use_batch_norm", "batch_size", "epochs", "learning_rate",
                "optimizer", "loss_fn", "lr_step_size", "lr_gamma",
                "early_stopping_patience", "random_seed", "log_interval"
            };
            for (auto item : kwargs) {
                const std::string field_name = py::cast<std::string>(item.first);
                if (std::find(allowed_fields.begin(), allowed_fields.end(), field_name)
                    != allowed_fields.end()) {
                    continue;
                }
                throw ConfigurationErrorCpp(
                    "Unknown NNConfig field: " + field_name);
            }

            if (config.input_size <= 0 || config.hidden_size <= 0 ||
                config.num_hidden_layers <= 0 || config.output_size <= 0) {
                throw ConfigurationErrorCpp(
                    "Network dimensions must be positive.");
            }
            if (config.activation != "relu" && config.activation != "sigmoid") {
                throw ConfigurationErrorCpp(
                    "activation must be 'relu' or 'sigmoid'.");
            }

            return config;
        }))
        .def_readwrite("input_size", &NNConfig::input_size,
                       "@brief Number of features in each input sample.")
        .def_readwrite("hidden_size", &NNConfig::hidden_size,
                       "@brief Width of every hidden layer.")
        .def_readwrite("num_hidden_layers", &NNConfig::num_hidden_layers,
                       "@brief Number of hidden layers.")
        .def_readwrite("output_size", &NNConfig::output_size,
                       "@brief Number of output values produced by the model.")
        .def_readwrite("activation", &NNConfig::activation,
                       "@brief Hidden-layer activation: ``relu`` or ``sigmoid``.")
        .def_readwrite("use_bias", &NNConfig::use_bias,
                       "@brief Whether model layers use bias values.")
        .def_readwrite("dropout", &NNConfig::dropout,
                       "@brief Dropout rate, in the range [0, 1).")
        .def_readwrite("weight_decay", &NNConfig::weight_decay,
                       "@brief L2 weight-decay strength.")
        .def_readwrite("use_batch_norm", &NNConfig::use_batch_norm,
                       "@brief Whether batch normalization is enabled.")
        .def_readwrite("batch_size", &NNConfig::batch_size,
                       "@brief Number of samples per training batch.")
        .def_readwrite("epochs", &NNConfig::epochs,
                       "@brief Number of training epochs.")
        .def_readwrite("learning_rate", &NNConfig::learning_rate,
                       "@brief Optimizer learning rate.")
        .def_readwrite("optimizer", &NNConfig::optimizer,
                       "@brief Optimizer name, such as ``sgd``, ``adam``, or ``adamw``.")
        .def_readwrite("loss_fn", &NNConfig::loss_fn,
                       "@brief Loss name, such as ``mse`` or ``cross_entropy``.")
        .def_readwrite("lr_step_size", &NNConfig::lr_step_size,
                       "@brief Epoch interval between learning-rate steps.")
        .def_readwrite("lr_gamma", &NNConfig::lr_gamma,
                       "@brief Multiplicative learning-rate decay factor.")
        .def_readwrite("early_stopping_patience", &NNConfig::early_stopping_patience,
                       "@brief Epoch patience used for early stopping.")
        .def_readwrite("random_seed", &NNConfig::random_seed,
                       "@brief Seed used by native randomized initialization.")
        .def_readwrite("log_interval", &NNConfig::log_interval,
                       "@brief Interval, in epochs, for reporting metrics.");

    py::class_<neural_network::Matrix>(
        module, "Matrix",
        R"doc(@brief A dense two-dimensional matrix backed by native C++ storage.

@param rows Number of rows; must be positive.
@param cols Number of columns; must be positive.
@throws ValueError If either dimension is not positive.)doc")
        .def(py::init<int, int>())
        .def_readwrite("rows", &neural_network::Matrix::rows)
        .def_readwrite("cols", &neural_network::Matrix::cols)
        .def_readwrite("data", &neural_network::Matrix::data)
        .def("fill_random", &neural_network::Matrix::FillRandom,
             "@brief Fill the matrix with native random values.")
        .def("empty", &neural_network::Matrix::Empty,
             "@brief Set every matrix value to zero.")
        .def("relu", &neural_network::Matrix::relu,
             "@brief Apply the ReLU function to each value in place.")
        .def("sigmoid", &neural_network::Matrix::applySigmoid,
             "@brief Apply the sigmoid function to each value in place.")
        .def("softmax", &neural_network::Matrix::softmax,
             "@brief Apply softmax independently to each row in place.")
        .def("transpose", &neural_network::Matrix::transpose,
             "@brief Transpose this matrix in place.")
        .def("__str__", &neural_network::Matrix::toString);

    py::class_<neural_network::Model>(
        module, "Model",
        R"doc(@brief Native feed-forward neural-network model.

@param config Network architecture and runtime settings.
@throws ConfigurationError If the configuration has invalid dimensions or an
unsupported activation.)doc")
        .def(py::init([](NNConfig config) {
            if (config.input_size <= 0 || config.hidden_size <= 0 ||
                config.num_hidden_layers <= 0 || config.output_size <= 0) {
                throw ConfigurationErrorCpp(
                    "Network dimensions must be positive.");
            }
            if (config.activation != "relu" && config.activation != "sigmoid") {
                throw ConfigurationErrorCpp(
                    "activation must be 'relu' or 'sigmoid'.");
            }
            return new neural_network::Model(config);
        }))
        .def_readonly("config", &neural_network::Model::config)
        .def(
            "forward",
            [](neural_network::Model& model,
               const std::vector<std::vector<double>>& inputData)
                -> std::vector<std::vector<double>> {
                if (inputData.empty()) {
                    throw ShapeErrorCpp("Input matrix cannot be empty.");
                }

                const int rows = static_cast<int>(inputData.size());
                const int cols = static_cast<int>(inputData.front().size());
                if (cols == 0) {
                    throw ShapeErrorCpp("Input matrix rows cannot be empty.");
                }
                if (cols != model.config.input_size) {
                    throw ShapeErrorCpp(
                        "Input width must match NNConfig.input_size.");
                }

                neural_network::Matrix input(rows, cols);
                input.data = inputData;
                model.forward(input);
                return model.activations.back().data;
            },
            R"doc(@brief Run a batch of input samples through the model.

@param inputData A non-empty sequence of equally sized input rows. Each row
must contain ``config.input_size`` values.
@return Output activations as a list of rows, one row per sample.
@throws ShapeError If the batch is empty, a row is empty, or an input row has
the wrong width.)doc");

    py::class_<SGD>(module, "SGD")
        .def(py::init([](py::kwargs kwargs) {
            double learning_rate = 0.01;
            if (kwargs.contains("learning_rate")) {
                learning_rate = py::cast<double>(kwargs["learning_rate"]);
            }
            return SGD(learning_rate);
        }))
        .def_readonly("learning_rate", &SGD::learning_rate)
        .def("step", &SGD::step);

    py::class_<Adam>(module, "Adam")
        .def(py::init([](py::kwargs kwargs) {
            double learning_rate = 0.001;
            double beta1 = 0.9;
            double beta2 = 0.999;
            double epsilon = 1e-8;
            if (kwargs.contains("learning_rate")) {
                learning_rate = py::cast<double>(kwargs["learning_rate"]);
            }
            if (kwargs.contains("beta1")) {
                beta1 = py::cast<double>(kwargs["beta1"]);
            }
            if (kwargs.contains("beta2")) {
                beta2 = py::cast<double>(kwargs["beta2"]);
            }
            if (kwargs.contains("epsilon")) {
                epsilon = py::cast<double>(kwargs["epsilon"]);
            }
            return Adam(learning_rate, beta1, beta2, epsilon);
        }))
        .def("step", [](Adam& optimizer, py::sequence parameters, py::sequence gradients) {
            optimizer.step(parameters, gradients);
        });

    py::class_<AdamW>(module, "AdamW")
        .def(py::init([](py::kwargs kwargs) {
            double learning_rate = 0.001;
            double weight_decay = 0.01;
            double beta1 = 0.9;
            double beta2 = 0.999;
            double epsilon = 1e-8;
            if (kwargs.contains("learning_rate")) {
                learning_rate = py::cast<double>(kwargs["learning_rate"]);
            }
            if (kwargs.contains("weight_decay")) {
                weight_decay = py::cast<double>(kwargs["weight_decay"]);
            }
            if (kwargs.contains("beta1")) {
                beta1 = py::cast<double>(kwargs["beta1"]);
            }
            if (kwargs.contains("beta2")) {
                beta2 = py::cast<double>(kwargs["beta2"]);
            }
            if (kwargs.contains("epsilon")) {
                epsilon = py::cast<double>(kwargs["epsilon"]);
            }
            return AdamW(learning_rate, weight_decay, beta1, beta2, epsilon);
        }))
        .def_readonly("learning_rate", &AdamW::learning_rate)
        .def_readonly("weight_decay", &AdamW::weight_decay)
        .def("step", [](AdamW& optimizer, py::sequence parameters, py::sequence gradients) {
            optimizer.step(parameters, gradients);
        });
}
#endif