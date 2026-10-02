using System;
using System.Threading.Tasks;

namespace NeuralNetwork
{
    public enum LossType 
    {
        MSE, 
        BINARY_CROSS_ENTROPY, 
        MULTICLASS_CROSS_ENTROPY
    };

    public interface ILossFunction
    {
        // Loss of one sample, summed over the outputs
        double Function(double[] output, double[] target);
        // dL/da, the derivative of Function with respect to each network output
        Matrix Gradient(Matrix output, Matrix target);
    }

    public class LossFunctionFactory
    {
        public static ILossFunction Get(LossType lossType)
        {
            ILossFunction lossFunction = null;

            switch (lossType)
            {
                case LossType.MSE:
                    lossFunction = new MSE();
                    break;
                case LossType.BINARY_CROSS_ENTROPY:
                    lossFunction = new BinaryCrossEntropy();
                    break;
                case LossType.MULTICLASS_CROSS_ENTROPY:
                    lossFunction = new MulticlassCrossEntropy();
                    break;
                default:
                    throw new ArgumentOutOfRangeException(nameof(lossType), lossType, "Unknown loss type.");
            }

            return lossFunction;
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

    internal class BinaryCrossEntropy : LossFunctionBase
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
    }

    internal class MulticlassCrossEntropy : LossFunctionBase
    {
        public override double Function(double[] output, double[] target)
        {
            return CalculateCost(output, target, (aL, y) => -(y * Math.Log(Clip(aL))));
        }

        // dL/da. With a softmax output layer the network uses the fused dL/dz = aL - y instead.
        public override Matrix Gradient(Matrix output, Matrix target)
        {
            return GetLossGradient(output, target, (aL, y) => -(y / Clip(aL)));
        }
    }
}
