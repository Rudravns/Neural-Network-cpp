#include "NN_math.h"

namespace neural_network
{
    
Matrix reluDerivative(const Matrix &input) {
    Matrix result(input.rows(), input.cols());

    for (size_t i = 0; i < input.rows(); i++) {
        for (size_t j = 0; j < input.cols(); j++) {
            result(i, j) = input(i, j) > 0.0 ? 1.0 : 0.0;
        }
    }

    return result;
}
}