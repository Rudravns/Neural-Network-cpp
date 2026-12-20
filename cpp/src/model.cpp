#include "model.h"

namespace neural_network {

Model::Model(NNConfig cfg)
    : config(cfg),
      weightsOutput(cfg.hidden_size, cfg.output_size),
      biasOutput(1, cfg.output_size)
{
    if (cfg.input_size <= 0 || cfg.hidden_size <= 0 ||
        cfg.num_hidden_layers <= 0 || cfg.output_size <= 0) {
        throw std::invalid_argument("Network dimensions must be positive.");
    }

    for (int i = 0; i < cfg.num_hidden_layers; ++i) 
    {
        int inputDim = (i == 0)? cfg.input_size: cfg.hidden_size; //check if its the first layer or not

        weightsHidden.emplace_back(inputDim, cfg.hidden_size);
        weightsHidden.back().FillRandom();
        biasesHidden.emplace_back(1, cfg.hidden_size);
        biasesHidden.back().Empty();
    }

    weightsOutput.FillRandom();
    biasOutput.FillRandom();
}

void Model::forward(const Matrix &input)
{
    preActivations.clear();
    activations.clear();

    activations.push_back(input);

    Matrix current = input;

    // Hidden layers
    for (std::size_t i = 0; i < weightsHidden.size(); ++i)
    {
        current.multiply(weightsHidden[i]);
        current.add(biasesHidden[i]);

        preActivations.push_back(current);

        if (config.activation == "relu")
            current.relu();

        else if (config.activation == "sigmoid")
            current.applySigmoid();

        else
            throw std::invalid_argument(
                "Unsupported activation: " + config.activation);

        activations.push_back(current);
    }

    // Output layer
    current.multiply(weightsOutput);
    current.add(biasOutput);
    activations.push_back(current);
}

void Model::backward(const Matrix &targets)
{

}

}