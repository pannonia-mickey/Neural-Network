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
        [NonSerialized]
        private bool _fusedOutputGradient;

        // learningRate: null means the default learning rate of the optimizer
        // (see OptimizerFactory.GetDefaultLearningRate)
        public NeuralNetwork(Layer layer, LossType lossType, OptimizerType optimizerType, double? learningRate = null)
        {
            _layer = layer;
            _layer.SetOptimizer(optimizerType, learningRate);
            _lossFunction = LossFunctionFactory.Get(lossType);
            _fusedOutputGradient = HasFusedOutputGradient(_layer, _lossFunction);
        }

        private NeuralNetwork(Layer layer, ILossFunction lossFunction)
        {
            _layer = layer;
            _lossFunction = lossFunction;
            _fusedOutputGradient = HasFusedOutputGradient(_layer, _lossFunction);
        }

        // For softmax + multiclass cross-entropy (one-hot targets) and sigmoid + binary
        // cross-entropy the gradient with respect to the pre-activation simplifies to aL - y,
        // which is exact and numerically stable even when the output saturates.
        private static bool HasFusedOutputGradient(Layer layer, ILossFunction lossFunction)
        {
            var outputActivation = layer.OutputActivation;
            return (outputActivation is SoftmaxActivation && lossFunction is MulticlassCrossEntropy) ||
                   (outputActivation is SigmoidActivation && lossFunction is BinaryCrossEntropy);
        }

        // For tests
        internal Layer FirstLayer { get { return _layer; } }

        public NeuralNetwork Clone()
        {
            return new NeuralNetwork(_layer.Clone(), _lossFunction);
        }

        public double[] Forward(double[] inputArray)
        {
            CheckLength(inputArray, _layer.NumberOfInputs, nameof(inputArray));

            var inputs = Matrix.ConvertToMatrix(inputArray);
            var outputs = _layer.Forward(inputs);
            return outputs.ConvertToArray();
        }

        // Clears the optimizer state (e.g. Adam moments). Train() keeps the state between
        // calls, so training can be continued with further Train() calls.
        public void ResetOptimizer()
        {
            _layer.ResetOptimizer();
        }

        // batchSize: number of samples per parameter update; 0 means the whole training set
        // (full-batch gradient descent). Mini-batches are drawn from a reshuffled order every epoch.
        public double Train(List<(double[] input, double[] target)> trainingData, int epochs, double dropout = 0.0, int batchSize = 0)
        {
            if (trainingData == null)
            {
                throw new ArgumentNullException(nameof(trainingData));
            }
            if (trainingData.Count == 0)
            {
                throw new ArgumentException("Training data must not be empty.", nameof(trainingData));
            }
            if (epochs < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(epochs), epochs, "Number of epochs must not be negative.");
            }
            if (batchSize < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must not be negative.");
            }
            for (var i = 0; i < trainingData.Count; i++)
            {
                CheckLength(trainingData[i].input, _layer.NumberOfInputs, $"{nameof(trainingData)}[{i}].input");
                CheckLength(trainingData[i].target, _layer.NetworkOutputs, $"{nameof(trainingData)}[{i}].target");
            }

            if (batchSize == 0 || batchSize > trainingData.Count)
            {
                batchSize = trainingData.Count;
            }

            double cost = 0.0;
            double? prevCost = null;

            var order = new int[trainingData.Count];
            for (var i = 0; i < order.Length; i++)
            {
                order[i] = i;
            }

            for (var epoch = 0; epoch < epochs; epoch++)
            {
                cost = 0.0;

                if (batchSize < trainingData.Count)
                {
                    Shuffle(order);
                }

                for (var batchStart = 0; batchStart < order.Length; batchStart += batchSize)
                {
                    var batchEnd = Math.Min(batchStart + batchSize, order.Length);

                    for (var i = batchStart; i < batchEnd; i++)
                    {
                        var (input, target) = trainingData[order[i]];

                        var inputs = Matrix.ConvertToMatrix(input);
                        var output = _layer.Forward(inputs, dropout).ConvertToArray();

                        cost += _lossFunction.Function(output, target);
                        Debug.Assert(double.IsNaN(cost) == false, "Cost function has returned a NaN result.");

                        // The partial derivate of the error with respect to actual output,
                        // or with respect to the output pre-activation if the gradient is fused
                        Matrix outputs = Matrix.ConvertToMatrix(output);
                        Matrix targets = Matrix.ConvertToMatrix(target);
                        Matrix dError = _fusedOutputGradient
                            ? outputs - targets
                            : _lossFunction.Gradient(outputs, targets);
                        _layer.Backpropagate(dError, _fusedOutputGradient);
                    }

                    // The last mini-batch can be smaller than batchSize
                    _layer.Optimize(batchEnd - batchStart);
                }

                cost /= trainingData.Count;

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

        private static void CheckLength(double[] array, int expectedLength, string name)
        {
            if (array == null)
            {
                throw new ArgumentNullException(name);
            }
            if (array.Length != expectedLength)
            {
                throw new ArgumentException($"Expected {expectedLength} values, got {array.Length}.", name);
            }
        }

        // Fisher-Yates shuffle
        private static void Shuffle(int[] array)
        {
            for (var i = array.Length - 1; i > 0; i--)
            {
                var j = (int)(RandomGen.NextDouble() * (i + 1));
                (array[i], array[j]) = (array[j], array[i]);
            }
        }
    }
}
