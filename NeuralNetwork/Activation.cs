using System;

namespace NeuralNetwork
{
    // Background: an activation function f is applied element-wise to the pre-activation
    // z = W * x + b of a layer. It must be NON-LINEAR: a chain of linear layers collapses
    // into a single linear map (W2 * (W1 * x) = (W2 * W1) * x), so without f the network
    // could only learn linear functions no matter how many layers it has (it could not
    // even solve XOR, see Program.cs).
    // Training uses the derivative f'(z) in the backward pass (chain rule), so the shape of
    // f' matters as much as f itself:
    // - Saturating functions (sigmoid, tanh) are flat for large |z|, f' ~ 0 there, and the
    //   gradient shrinks layer by layer ("vanishing gradient"), which slows deep networks.
    // - ReLU-like functions have f' = 1 for z > 0, so the gradient passes through unchanged.
    //   Plain ReLU has f' = 0 for z < 0, a node stuck there never learns again ("dying
    //   ReLU"); Leaky ReLU, ELU and GELU keep a small gradient for negative inputs.
    // - Output layer activations are chosen by the task: linear for regression (any real
    //   value), sigmoid for independent yes/no outputs (each in (0, 1)), softmax for
    //   mutually exclusive classes (a probability distribution summing to 1).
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

        // Maps the error with respect to the activation output (dL/da) to the error
        // with respect to the pre-activation (dL/dz), given the input z and the output a
        // of the last Function call. For element-wise activations this is dL/da * f'(z),
        // activations with a full Jacobian (softmax) compute the Jacobian-vector product.
        Matrix Backward(Matrix input, Matrix output, Matrix outputError);

        // One random initial weight for a layer with fanIn inputs and fanOut outputs.
        // Glorot initialization suits the saturating activations (sigmoid, tanh, softmax),
        // He initialization the ReLU-like ones, which zero out about half of their inputs.
        // Both keep the variance of the activations roughly constant across the layers.
        double InitialWeight(int fanIn, int fanOut);
    }

    // Base of the element-wise activations whose derivative can be expressed by the output
    // a = f(z) alone, so Backward needs only Gradient. Weights use He initialization unless
    // a derived class overrides InitialWeight.
    internal abstract class ElementwiseActivation : IActivation
    {
        public abstract Matrix Function(Matrix matrix);

        // Element-wise derivative f'(z), expressed by the OUTPUT a = f(z), not by z.
        // The lambdas below name their parameter z, but it holds the activation output,
        // e.g. the sigmoid derivative a * (1 - a).
        public abstract Matrix Gradient(Matrix matrix);

        public Matrix Backward(Matrix input, Matrix output, Matrix outputError)
        {
            return outputError * Gradient(output);
        }

        public virtual double InitialWeight(int fanIn, int fanOut)
        {
            return Initializer.HeEtAlUniform(fanIn);
        }
    }

    public class ActivationFactory
    {
        public static IActivation Get(ActivationType activationType)
        {
            return activationType switch
            {
                ActivationType.LINEAR => new LinearActivation(),
                ActivationType.SIGMOID => new SigmoidActivation(),
                ActivationType.TANH => new TanHActivation(),
                ActivationType.RELU => new ReLUActivation(),
                ActivationType.LEAKY_RELU => new LeakyReLUActivation(),
                ActivationType.ELU => new ELUActivation(),
                ActivationType.GELU => new GELUActivation(),
                ActivationType.SOFTMAX => new SoftmaxActivation(),
                _ => throw new ArgumentOutOfRangeException(nameof(activationType), activationType, "Unknown activation type."),
            };
        }
    }

    // sigma(z) = 1 / (1 + e^-z) squashes any real number into (0, 1), so the output can be
    // read as a probability. Its derivative a * (1 - a) is at most 0.25 (at z = 0), so every
    // sigmoid layer shrinks the backpropagated gradient by at least 4x.
    internal class SigmoidActivation : ElementwiseActivation
    {
        public override Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => 1.0 / (1.0 + Math.Exp(-z)));
        }

        public override Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z * (1.0 - z));
        }

        public override double InitialWeight(int fanIn, int fanOut)
        {
            return Initializer.GlorotNormal(fanIn, fanOut);
        }
    }

    // softmax(z)_i = e^z_i / sum_j e^z_j turns the raw scores ("logits") of the output layer
    // into a probability distribution: every output is in (0, 1) and they sum to 1. Unlike the
    // other activations it is NOT element-wise, each output depends on every input, so the
    // derivative is a full Jacobian matrix: da_i/dz_j = a_i * (delta_ij - a_j).
    internal class SoftmaxActivation : IActivation
    {
        // Normalizes every column (sample) separately. Subtracting the column's maximum does
        // not change the result, but prevents Math.Exp from overflowing for large inputs.
        public Matrix Function(Matrix matrix)
        {
            var result = Matrix.Create(matrix.Rows, matrix.Columns);
            for (int j = 0; j < matrix.Columns; j++)
            {
                double maxValue = double.MinValue;
                for (int i = 0; i < matrix.Rows; i++)
                {
                    maxValue = Math.Max(maxValue, matrix[i, j]);
                }

                double sumValue = 0.0;
                for (int i = 0; i < matrix.Rows; i++)
                {
                    result[i, j] = Math.Exp(matrix[i, j] - maxValue);
                    sumValue += result[i, j];
                }

                for (int i = 0; i < matrix.Rows; i++)
                {
                    result[i, j] /= sumValue;
                }
            }
            return result;
        }

        public Matrix Backward(Matrix input, Matrix output, Matrix outputError)
        {
            // Jacobian-vector product without building the Jacobian, per column:
            // dL/dz_i = sum_j dL/da_j * a_j * (delta_ij - a_i)
            //         = a_i * (dL/da_i - sum_j(dL/da_j * a_j))
            var result = Matrix.Create(output.Rows, output.Columns);
            for (int j = 0; j < output.Columns; j++)
            {
                double weightedSum = 0.0;
                for (int i = 0; i < output.Rows; i++)
                {
                    weightedSum += outputError[i, j] * output[i, j];
                }

                for (int i = 0; i < output.Rows; i++)
                {
                    result[i, j] = output[i, j] * (outputError[i, j] - weightedSum);
                }
            }
            return result;
        }

        public double InitialWeight(int fanIn, int fanOut)
        {
            return Initializer.GlorotNormal(fanIn, fanOut);
        }
    }

    // f(z) = z, the identity. Only useful in the output layer of a regression network, where
    // the output must be able to take any real value (see the notes in NeuralNetwork.cs).
    internal class LinearActivation : ElementwiseActivation
    {
        public override Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => z);
        }

        public override Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => 1.0);
        }
    }

    // tanh(z) = 2 * sigma(2z) - 1, a rescaled sigmoid with outputs in (-1, 1). Being centered
    // around zero, the next layer gets inputs of both signs, which usually trains faster
    // than sigmoid in hidden layers. It still saturates for large |z|.
    internal class TanHActivation : ElementwiseActivation
    {
        public override Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => Math.Tanh(z));
        }

        // tanh'(z) = 1 - a^2
        public override Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => 1.0 - Math.Pow(z, 2));
        }

        public override double InitialWeight(int fanIn, int fanOut)
        {
            return Initializer.GlorotNormal(fanIn, fanOut);
        }
    }

    // ReLU(z) = max(0, z). Cheap, does not saturate for z > 0 and its gradient is exactly 1
    // there, which makes deep networks trainable. The derivative at z = 0 is undefined, 0 is
    // used by convention. Nodes whose z stays negative get no gradient ("dying ReLU").
    internal class ReLUActivation : ElementwiseActivation
    {
        public override Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => Math.Max(0.0, z));
        }

        public override Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z > 0.0 ? 1.0 : 0.0);
        }
    }

    // Like ReLU, but negative inputs are scaled by a small slope ALPHA instead of being zeroed,
    // so the gradient never vanishes completely and nodes cannot die.
    internal class LeakyReLUActivation : ElementwiseActivation
    {
        const double ALPHA = 0.3;

        public override Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => z >= 0 ? z : ALPHA * z);
        }

        // a > 0 exactly when z > 0 (ALPHA is positive), so the output decides the branch
        public override Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z > 0.0 ? 1.0 : ALPHA);
        }
    }

    // Like ReLU for z >= 0, but smooth for z < 0: approaches -ALPHA as z -> -infinity.
    // The negative outputs push the mean activation towards zero, similar to tanh.
    internal class ELUActivation : ElementwiseActivation
    {
        const double ALPHA = 0.3;

        public override Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => z >= 0 ? z : ALPHA * (Math.Exp(z) - 1));
        }

        // For z < 0: a = ALPHA * (e^z - 1), so f'(z) = ALPHA * e^z = a + ALPHA
        public override Matrix Gradient(Matrix matrix)
        {
            return matrix.Loop(z => z > 0.0 ? 1.0 : z + ALPHA);
        }
    }

    // Tanh approximation of GELU(z) = z * PHI(z) (Hendrycks & Gimpel, 2016), where PHI is the
    // cumulative distribution function of the standard normal distribution. A smooth ReLU:
    // the input is weighted by the probability that a standard normal value is below it.
    // Used e.g. in transformers (BERT, GPT). It is not monotonic: it dips slightly below zero
    // around z ~ -0.75, so the output cannot tell which branch z was on.
    internal class GELUActivation : IActivation
    {
        static readonly double C = Math.Sqrt(2.0 / Math.PI);
        const double K = 0.044715;

        public Matrix Function(Matrix matrix)
        {
            return matrix.Loop(z => 0.5 * z * (1.0 + Math.Tanh(C * (z + K * z * z * z))));
        }

        // The derivative cannot be expressed by the output, so it is computed from the input.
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

        public double InitialWeight(int fanIn, int fanOut)
        {
            return Initializer.HeEtAlUniform(fanIn);
        }
    }
}
