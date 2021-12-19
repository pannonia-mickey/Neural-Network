using System;
using System.Linq;
using System.Threading.Tasks;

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

    internal abstract class ActivationBase : IActivation
    {
        public abstract Matrix Function(Matrix matrix);
        public abstract Matrix Gradient(Matrix matrix);
        
        protected void LoopMatrix(Matrix matrix, Matrix newMatrix, Func<double, double> activation)
        {
            Parallel.For(0, matrix.Rows, x =>
            {
                for (var y = 0; y < matrix.Columns; y++)
                {
                    newMatrix[x, y] = activation(matrix[x, y]);
                }
            });
        }
    }

    internal class SigmoidActivation : ActivationBase
    {
        public override Matrix Function(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => 1.0 / (1.0 + Math.Exp(-z)));
            return newMatrix;
        }

        public override Matrix Gradient(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => z * (1.0 - z));
            return newMatrix;
        }
    }

    internal class SoftmaxActivation : ActivationBase
    {
        public override Matrix Function(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            var maxValue = GetMaxValue(matrix);
            LoopMatrix(matrix, newMatrix, z => Math.Exp(z - maxValue));
            var sumValue = GetSumValue(newMatrix);
            LoopMatrix(newMatrix, newMatrix, z => z / sumValue);
            return newMatrix;
        }

        public override Matrix Gradient(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => z * (1.0 - z));
            return newMatrix;
        }


        private double GetMaxValue(Matrix matrix)
        {
            double[] maxValues = new double[matrix.Rows];

            Parallel.For(0, matrix.Rows, x => {
                maxValues[x] = double.MinValue;

                for (var y = 0; y < matrix.Columns; y++)
                {
                    if (maxValues[x] < matrix[x, y])
                    {
                        maxValues[x] = matrix[x, y];
                    }
                }
            });

            return maxValues.Max();
        }

        private double GetSumValue(Matrix matrix)
        {
            double[] results = new double[matrix.Rows];

            Parallel.For(0, matrix.Rows, x =>
            {
                results[x] = 0.0;

                for (var y = 0; y < matrix.Columns; y++)
                {
                    results[x] += matrix[x, y];
                }
            });

            return results.Sum();
        }
    }

    internal class LinearActivation : ActivationBase
    {
        public override Matrix Function(Matrix matrix)
        {
            return matrix;
        }

        public override Matrix Gradient(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            newMatrix.Initialize(() => 1.0);
            return newMatrix;
        }
    }

    internal class TanHActivation : ActivationBase
    {
        public override Matrix Function(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => Math.Tanh(z));
            return newMatrix;
        }

        public override Matrix Gradient(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => 1.0 - Math.Pow(z, 2));
            return newMatrix;
        }
    }

    internal class ReLUActivation : ActivationBase
    {
        public override Matrix Function(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => Math.Max(0.0, z));
            return newMatrix;
        }

        public override Matrix Gradient(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => z > 0.0 ? 1.0 : 0.0);
            return newMatrix;
        }
    }

    internal class LeakyReLUActivation : ActivationBase
    {
        const double ALPHA = 0.3;

        public override Matrix Function(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => z >= 0 ? z : ALPHA * z);
            return newMatrix;
        }

        public override Matrix Gradient(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => z > 0.0 ? 1.0 : ALPHA);
            return newMatrix;
        }
    }

    internal class ELUActivation : ActivationBase
    {
        const double ALPHA = 0.3;

        public override Matrix Function(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => z >= 0 ? z : ALPHA * (Math.Exp(z) - 1));
            return newMatrix;
        }

        public override Matrix Gradient(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => z > 0.0 ? 1.0 : z + ALPHA);
            return newMatrix;
        }
    }

    internal class GELUActivation : ActivationBase
    {
        public override Matrix Function(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, z => Math.Exp(-z * z));
            return newMatrix;
        }

        public override Matrix Gradient(Matrix matrix)
        {
            var newMatrix = Matrix.Create(matrix.Rows, matrix.Columns);
            LoopMatrix(matrix, newMatrix, x => -2.0 * x * Math.Exp(-x * x));
            return newMatrix;
        }
    }
}
