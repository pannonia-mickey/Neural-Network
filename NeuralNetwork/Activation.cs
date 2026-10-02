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
        // a = f(z), applied to the pre-activation z
        Matrix Function(Matrix matrix);

        // Element-wise derivative f'(z), expressed by the OUTPUT a = f(z), not by z.
        // The lambdas below name their parameter z, but it holds the activation output,
        // e.g. the sigmoid derivative a * (1 - a).
        Matrix Gradient(Matrix matrix);

        // Maps the error with respect to the activation output (dL/da) to the error
        // with respect to the pre-activation (dL/dz). Element-wise activations whose
        // derivative can be expressed by the output only need Gradient, activations with
        // a full Jacobian or a derivative depending on the input (z) override this.
        Matrix Backward(Matrix input, Matrix output, Matrix outputError)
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
                default:
                    throw new ArgumentOutOfRangeException(nameof(activationType), activationType, "Unknown activation type.");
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
        // Normalizes over the whole (column) vector. Subtracting the maximum does not change
        // the result, but prevents Math.Exp from overflowing for large inputs.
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

        public Matrix Backward(Matrix input, Matrix output, Matrix outputError)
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

        // tanh'(z) = 1 - a^2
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

        // a > 0 exactly when z > 0 (ALPHA is positive), so the output decides the branch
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

        // For z < 0: a = ALPHA * (e^z - 1), so f'(z) = ALPHA * e^z = a + ALPHA
        public Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z > 0.0 ? 1.0 : z + ALPHA);
        }
    }

    // Tanh approximation of GELU(z) = z * PHI(z) (Hendrycks & Gimpel, 2016)
    internal class GELUActivation : IActivation
    {
        static readonly double C = Math.Sqrt(2.0 / Math.PI);
        const double K = 0.044715;

        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => 0.5 * z * (1.0 + Math.Tanh(C * (z + K * z * z * z))));
        }

        // The derivative cannot be expressed by the output, Backward uses the input instead
        public Matrix Gradient(Matrix matrix)
        {
            throw new NotSupportedException("The GELU gradient depends on the input, use Backward.");
        }

        // With t = tanh(C * (z + K * z^3)) and GELU(z) = 0.5 * z * (1 + t), the product rule gives
        // GELU'(z) = 0.5 * (1 + t) + 0.5 * z * (1 - t^2) * C * (1 + 3 * K * z^2)
        public Matrix Backward(Matrix input, Matrix output, Matrix outputError)
        {
            return outputError * input.Loop(z =>
            {
                var t = Math.Tanh(C * (z + K * z * z * z));
                return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * C * (1.0 + 3.0 * K * z * z);
            });
        }
    }
}
