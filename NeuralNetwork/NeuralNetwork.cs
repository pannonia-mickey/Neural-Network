using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace NeuralNetwork
{
    /// <summary>
    /// Notes:
    /// 1. ReLU activation function is the most trainable.
    /// 2. Use output layer with Linear activation function only if the loss function is MSE because.
    ///    Linear activation function can return negative value and Log(x) is undefined when x is negative.
    /// </summary>
    
    [Serializable]
    public class NeuralNetwork
    {
        const double TOLERANCE = 1e-8;

        private Layer _layer;
        [NonSerialized]
        private ILossFunction _lossFunction;

        public NeuralNetwork(Layer layer, LossType lossType, OptimizerType optimizerType)
        {
            _layer = layer;
            _layer.SetOptimizer(optimizerType);
            _lossFunction = LossFunctionFactory.Get(lossType);
        }

        private NeuralNetwork(Layer layer, ILossFunction lossFunction)
        {
            _layer = layer;
            _lossFunction = lossFunction;
        }

        public NeuralNetwork Clone()
        {
            return new NeuralNetwork(_layer.Clone(), _lossFunction);
        }

        public double[] Forward(double[] inputArray)
        {
            var inputs = Matrix.ConvertToMatrix(inputArray);
            var outputs = _layer.Forward(inputs);
            return outputs.ConvertToArray();
        }

        public double Train(List<(double[] input, double[] target)> batch, int epochs, double dropout = 0.0)
        {
            double cost = 0.0;
            double? prevCost = null;

            _layer.ResetOptimizer();

            for (var epoch = 0; epoch < epochs; epoch++)
            {
                cost = 0.0;

                foreach (var (input, target) in batch)
                {
                    var inputs = Matrix.ConvertToMatrix(input);
                    var output = _layer.Forward(inputs, dropout).ConvertToArray();

                    cost += _lossFunction.Function(output, target);
                    Debug.Assert(double.IsNaN(cost) == false, "Cost function has returned a NaN result.");

                    // The partial derivate of the error with respect to actual output
                    Matrix dError = _lossFunction.Gradient(Matrix.ConvertToMatrix(output), Matrix.ConvertToMatrix(target));
                    _layer.Backpropagate(dError);
                }

                cost /= batch.Count;

                _layer.Optimize(batch.Count);

                // Check whether the cost is converging
                if (prevCost != null)
                {
                    if (((prevCost >  cost) && ((prevCost - cost) < TOLERANCE)) ||
                        ((prevCost <= cost) && ((cost - prevCost) < TOLERANCE)))
                    {
                        // Early stopping
                        Console.WriteLine("Early stop...");
                        break;
                    }
                }

                prevCost = cost;
            }

            return cost;
        }
    }
}
