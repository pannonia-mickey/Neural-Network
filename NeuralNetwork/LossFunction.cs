using System;
using System.Threading.Tasks;

namespace NeuralNetwork
{
    // Background: the loss (cost) function L(a, y) measures how far the network output a is
    // from the expected target y for one sample. Training minimizes the mean loss over the
    // training data, so the loss defines what "good" means. It must be differentiable,
    // because backpropagation starts from its gradient dL/da.
    // - MSE: regression (predicting real values), pairs with a linear output layer.
    // - Huber: regression that is robust to outliers, quadratic like MSE for small errors
    //   but linear for large ones, also pairs with a linear output layer.
    // - Binary cross-entropy: one or more independent yes/no outputs, targets 0 or 1,
    //   pairs with a sigmoid output layer.
    // - Multiclass (categorical) cross-entropy: exactly one correct class out of several,
    //   targets are one-hot vectors (1 for the correct class, 0 elsewhere, e.g. [0, 1, 0]),
    //   pairs with a softmax output layer.
    // Cross-entropy is the negative log-likelihood of the targets under the probabilities
    // predicted by the network, so minimizing it is maximum likelihood estimation. It
    // penalizes confident wrong predictions very strongly (-log(a) -> infinity as a -> 0).
    // New values go at the end, so the numeric values of the existing ones never change
    public enum LossType
    {
        MSE,
        BINARY_CROSS_ENTROPY,
        MULTICLASS_CROSS_ENTROPY,
        HUBER
    };

    public interface ILossFunction
    {
        // Loss of one sample, summed over the outputs
        double Function(double[] output, double[] target);
        // dL/da, the derivative of Function with respect to each network output
        Matrix Gradient(Matrix output, Matrix target);
    }

    // A loss whose gradient with respect to the output PRE-activation simplifies when it is
    // paired with a matching output activation (see NeuralNetwork.HasFusedOutputGradient).
    internal interface IFusedOutputLoss
    {
        // True if FusedOutputGradient is exact for this output activation
        bool CanFuseWith(IActivation outputActivation);
        // dL/dz of the output layer, computed from the outputs aL and the targets y
        Matrix FusedOutputGradient(Matrix outputs, Matrix targets);
    }

    public class LossFunctionFactory
    {
        public static ILossFunction Get(LossType lossType)
        {
            return lossType switch
            {
                LossType.MSE => new MSE(),
                LossType.HUBER => new Huber(),
                LossType.BINARY_CROSS_ENTROPY => new BinaryCrossEntropy(),
                LossType.MULTICLASS_CROSS_ENTROPY => new MulticlassCrossEntropy(),
                _ => throw new ArgumentOutOfRangeException(nameof(lossType), lossType, "Unknown loss type."),
            };
        }
    }

    public abstract class LossFunctionBase : ILossFunction
    {
        // Keeps the output away from 0 and 1 to avoid Log(0) and division by zero
        protected const double EPSILON = 1e-15;

        protected static double Clip(double value)
        {
            return Math.Clamp(value, EPSILON, 1.0 - EPSILON);
        }

        public abstract double Function(double[] output, double[] target);
        public abstract Matrix Gradient(Matrix output, Matrix target);

        // The cost is the sum over the outputs, so Gradient is exactly its derivative
        protected double CalculateCost(double[] output, double[] target, Func<double, double, double> lossFunction)
        {
            double sumValue = 0.0;

            for (int i = 0; i < output.Length; i++)
            {
                sumValue += lossFunction(output[i], target[i]);
            }

            return sumValue;
        }

        protected Matrix GetLossGradient(Matrix output, Matrix target, Func<double, double, double> lossGradient)
        {
            Matrix m = Matrix.Create(output.Rows, output.Columns);

            for (int i = 0; i < output.Rows; i++)
            {
                for (int j = 0; j < output.Columns; j++)
                {
                    m[i, j] = lossGradient(output[i, j], target[i, j]);
                }
            }

            return m;
        }
    }

    internal class MSE : LossFunctionBase
    {
        // Halved squared error, so the derivative is simply aL - y
        public override double Function(double[] output, double[] target)
        {
            return CalculateCost(output, target, (aL, y) => ((aL - y) * (aL - y)) / 2.0);
        }

        public override Matrix Gradient(Matrix output, Matrix target)
        {
            return GetLossGradient(output, target, (aL, y) => aL - y);
        }
    }

    // Quadratic like MSE for small errors, linear for large ones (|aL - y| > DELTA), so
    // outliers (e.g. noisy Q-value targets) get a bounded gradient of at most DELTA.
    internal class Huber : LossFunctionBase
    {
        const double DELTA = 1.0;

        public override double Function(double[] output, double[] target)
        {
            return CalculateCost(output, target, (aL, y) =>
            {
                double e = Math.Abs(aL - y);
                return e <= DELTA ? 0.5 * e * e : DELTA * (e - 0.5 * DELTA);
            });
        }

        public override Matrix Gradient(Matrix output, Matrix target)
        {
            return GetLossGradient(output, target, (aL, y) => Math.Clamp(aL - y, -DELTA, DELTA));
        }
    }

    internal class BinaryCrossEntropy : LossFunctionBase, IFusedOutputLoss
    {
        public override double Function(double[] output, double[] target)
        {
            return CalculateCost(output, target, (aL, y) => -(y * Math.Log(Clip(aL)) + (1.0 - y) * Math.Log(1.0 - Clip(aL))));
        }

        // dL/da = -(y / a - (1 - y) / (1 - a)). With a sigmoid output layer the network
        // uses the fused dL/dz = aL - y instead.
        public override Matrix Gradient(Matrix output, Matrix target)
        {
            return GetLossGradient(output, target, (aL, y) => -((y / Clip(aL)) - ((1.0 - y) / (1.0 - Clip(aL)))));
        }

        public bool CanFuseWith(IActivation outputActivation)
        {
            return outputActivation is SigmoidActivation;
        }

        // Sigmoid works per output, so aL - y is exact for any target
        public Matrix FusedOutputGradient(Matrix outputs, Matrix targets)
        {
            return outputs - targets;
        }
    }

    internal class MulticlassCrossEntropy : LossFunctionBase, IFusedOutputLoss
    {
        // With a one-hot target only the correct class contributes: L = -log(a_correct)
        public override double Function(double[] output, double[] target)
        {
            return CalculateCost(output, target, (aL, y) => -(y * Math.Log(Clip(aL))));
        }

        // dL/da. With a softmax output layer the network uses the fused dL/dz = aL * sum(y) - y
        // instead (aL - y for a one-hot target).
        public override Matrix Gradient(Matrix output, Matrix target)
        {
            return GetLossGradient(output, target, (aL, y) => -(y / Clip(aL)));
        }

        public bool CanFuseWith(IActivation outputActivation)
        {
            return outputActivation is SoftmaxActivation;
        }

        // Background: for softmax, da_i/dz_j = a_i * (delta_ij - a_j), and with
        // dL/da_i = -y_i / a_i the chain rule gives dL/dz_j = a_j * sum(y) - y_j. For a target
        // that sums to 1 (one-hot or a probability distribution) this is the familiar aL - y,
        // but multi-hot, all-zero or unnormalized targets need the sum(y) factor.
        // Every column is a separate sample with its own sum(y).
        public Matrix FusedOutputGradient(Matrix outputs, Matrix targets)
        {
            var result = Matrix.Create(outputs.Rows, outputs.Columns);
            for (int j = 0; j < outputs.Columns; j++)
            {
                double targetSum = 0.0;
                for (int i = 0; i < targets.Rows; i++)
                {
                    targetSum += targets[i, j];
                }

                for (int i = 0; i < outputs.Rows; i++)
                {
                    result[i, j] = outputs[i, j] * targetSum - targets[i, j];
                }
            }
            return result;
        }
    }
}
