#include <train.h>

namespace neural_network
{
    void train_model(Model &model, const std::vector<Matrix> &inputs,
                     const std::vector<Matrix> &targets)
    {
        if (inputs.size() != targets.size())
        {
            throw std::invalid_argument(
                "Inputs and targets must have the same number of samples.");
        }

        for (std::size_t i = 0; i < inputs.size(); ++i)
        {
            model.forward(inputs[i]);
            model.backward(targets[i]);
            
        }
    }
}