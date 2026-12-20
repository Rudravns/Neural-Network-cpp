#include "NN_math.h"

namespace neural_network
{
    
Matrix reluDerivative(const Matrix &input) {
    Matrix result(input.rows, input.cols);

    for (int i = 0; i < input.rows; i++) {
        for (int j = 0; j < input.cols; j++) {
            result.data[i][j] = input.data[i][j] > 0.0 ? 1.0 : 0.0;
        }
    }

    return result;
}
}