#pragma once

#include "model.h"
namespace neural_network
{
    void train_model(Model &model, const std::vector<Matrix> &inputs,
                     const std::vector<Matrix> &targets);


}