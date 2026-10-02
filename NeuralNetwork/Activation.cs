using System;

namespace NeuralNetwork
{
    public enum ActivationType 
    { 
        LINEAR,      // Linear
        SIGMOID,     // Sigmoid
        TANH,        // Hyperbolic tangent
        RELU,        // Rectified Linear Unit
        LEAKY_RELU,  // Leaky Rectified Linear Unit
        ELU,         // Exponential Linear Unit
        GELU,        // Gaussian Error Linear Unit
        SOFTMAX      // SoftMax
    };

    public interface IActivation
    {
        Matrix Function(Matrix matrix);
        Matrix Gradient(Matrix matrix);

        // Maps the error with respect to the activation output (dL/da) to the error
        // with respect to the pre-activation (dL/dz). Element-wise activations only
        // need their derivative, activations with a full Jacobian override this.
        Matrix Backward(Matrix output, Matrix outputError)
        {
            return outputError * Gradient(output);
        }
    }

    public class ActivationFactory
    {
        public static IActivation Get(ActivationType activationType)
        {
            IActivation activation = null;

            switch (activationType)
            {
                case ActivationType.LINEAR: 
                    activation = new LinearActivation();
                    break;
                case ActivationType.SIGMOID:
                    activation = new SigmoidActivation();
                    break;
                case ActivationType.TANH:
                    activation = new TanHActivation();
                    break;
                case ActivationType.RELU:
                    activation = new ReLUActivation();
                    break;
                case ActivationType.LEAKY_RELU:
                    activation = new LeakyReLUActivation();
                    break;
                case ActivationType.ELU:
                    activation = new ELUActivation();
                    break;
                case ActivationType.GELU:
                    activation = new GELUActivation();
                    break;
                case ActivationType.SOFTMAX:
                    activation = new SoftmaxActivation();
                    break;
            }

            return activation;
        }
    }

    internal class SigmoidActivation : IActivation
    {
        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => 1.0 / (1.0 + Math.Exp(-z)));
        }

        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z * (1.0 - z));
        }
    }

    internal class SoftmaxActivation : IActivation
    {
        public Matrix Function(Matrix matrix)
        {
            var maxValue = matrix.Max();
            Matrix newMatrix = matrix.Loop(z => Math.Exp(z - maxValue));
            var sumValue = newMatrix.Sum();
            return newMatrix.Loop(z => z / sumValue);
        }

        // Diagonal of the Jacobian only, Backward uses the full Jacobian
        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z * (1.0 - z));
        }

        public Matrix Backward(Matrix output, Matrix outputError)
        {
            // dL/dz_i = a_i * (dL/da_i - sum_j(dL/da_j * a_j))
            var weightedSum = (outputError * output).Sum();
            return output * (outputError - weightedSum);
        }
    }

    internal class LinearActivation : IActivation
    {
        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => z);
        }

        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => 1.0);
        }
    }

    internal class TanHActivation : IActivation
    {
        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => Math.Tanh(z));
        }

        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => 1.0 - Math.Pow(z, 2));
        }
    }

    internal class ReLUActivation : IActivation
    {
        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => Math.Max(0.0, z));
        }

        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z > 0.0 ? 1.0 : 0.0);
        }
    }

    internal class LeakyReLUActivation : IActivation
    {
        const double ALPHA = 0.3;

        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => z >= 0 ? z : ALPHA * z);
        }

        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z > 0.0 ? 1.0 : ALPHA);
        }
    }

    internal class ELUActivation : IActivation
    {
        const double ALPHA = 0.3;

        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => z >= 0 ? z : ALPHA * (Math.Exp(z) - 1));
        }

        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z > 0.0 ? 1.0 : z + ALPHA);
        }
    }

    internal class GELUActivation : IActivation
    {
        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => Math.Exp(-z * z));
        }

        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => -2.0 * z * Math.Exp(-z * z));
        }
    }
}
