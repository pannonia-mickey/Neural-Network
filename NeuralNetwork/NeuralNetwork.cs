using System;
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

        public double Train(double[] inputs, double[] target, int epochs)
        {
            double cost = 0.0;

            for (var epoch = 0; epoch < epochs; epoch++)
            {
                var outputs = Forward(inputs);
                
                cost = _lossFunction.Function(outputs, target);
                Debug.Assert(double.IsNaN(cost) == false, "Cost function has returned a NaN result.");

                // The partial derivate of the error with respect to actual output
                Matrix dError = _lossFunction.Gradient(Matrix.ConvertToMatrix(outputs), Matrix.ConvertToMatrix(target));
                _layer.Backpropagate(dError);
            }

            return cost;
        }
    }
}
