using NN = NeuralNetwork.NeuralNetwork;

// RandomGen.SetSeed is global, tests that rely on it must not run concurrently
[assembly: CollectionBehavior(DisableTestParallelization = true)]

namespace NeuralNetwork.Tests
{
    internal static class TestHelpers
    {
        // The tests that look at weights, biases or the optimizer work on dense layers
        public static DenseLayer AsDense(this Layer layer)
        {
            return (DenseLayer)layer;
        }

        public static readonly List<(double[] input, double[] target)> XorOneHot = new()
        {
            (new double[] { 0, 0 }, new double[] { 0, 1 }),
            (new double[] { 1, 0 }, new double[] { 1, 0 }),
            (new double[] { 0, 1 }, new double[] { 1, 0 }),
            (new double[] { 1, 1 }, new double[] { 0, 1 }),
        };

        // Reference losses summed over the outputs, independent of LossFunction.cs
        public static double ReferenceLoss(LossType lossType, double[] output, double[] target)
        {
            double sum = 0.0;
            for (int i = 0; i < output.Length; i++)
            {
                double a = output[i], y = target[i];
                sum += lossType switch
                {
                    LossType.MSE => 0.5 * (a - y) * (a - y),
                    // delta = 1
                    LossType.HUBER => Math.Abs(a - y) <= 1.0 ? 0.5 * (a - y) * (a - y) : Math.Abs(a - y) - 0.5,
                    LossType.MULTICLASS_CROSS_ENTROPY => -y * Math.Log(a),
                    LossType.BINARY_CROSS_ENTROPY => -(y * Math.Log(a) + (1 - y) * Math.Log(1 - a)),
                    _ => throw new ArgumentOutOfRangeException(nameof(lossType)),
                };
            }
            return sum;
        }

        // Forward pass with a fixed dropout mask: the seed is reset before every pass
        public static Matrix Forward(Layer layer, double[] input, double dropout = 0.0)
        {
            RandomGen.SetSeed(42);
            return layer.Forward(Matrix.ConvertToMatrix(input), dropout);
        }

        // Maximum relative error between the backpropagated gradient with respect to the
        // input and the central finite difference of the reference loss.
        // Gradient checking: the derivative is approximated numerically by
        // dL/dx ~ (L(x + h) - L(x - h)) / (2h), which needs no calculus, only forward passes.
        // The central difference has an O(h^2) error (the one-sided one only O(h)). If the
        // analytic backpropagation agrees with it, the chain rule is implemented correctly.
        public static double MaxGradientError(Layer layer, LossType lossType, double[] input, double[] target,
                                              bool fused = false, double dropout = 0.0)
        {
            var output = Forward(layer, input, dropout);
            var targets = Matrix.ConvertToMatrix(target);
            var lossFunction = LossFunctionFactory.Get(lossType);
            var dError = fused ? NN.FusedOutputGradient(lossFunction, output, targets) : lossFunction.Gradient(output, targets);
            var analytic = layer.Backpropagate(dError, fused).ConvertToArray();

            double maxError = 0.0;
            for (int i = 0; i < input.Length; i++)
            {
                const double h = 1e-6;
                var plus = (double[])input.Clone();
                var minus = (double[])input.Clone();
                plus[i] += h;
                minus[i] -= h;

                var numeric = (ReferenceLoss(lossType, Forward(layer, plus, dropout).ConvertToArray(), target) -
                               ReferenceLoss(lossType, Forward(layer, minus, dropout).ConvertToArray(), target)) / (2 * h);

                var error = Math.Abs(numeric - analytic[i]) / Math.Max(1e-12, Math.Abs(numeric) + Math.Abs(analytic[i]));
                maxError = Math.Max(maxError, error);
            }
            return maxError;
        }

        // Like MaxGradientError for a whole batch at once, for the layers whose output for one
        // sample depends on the others (batch normalization with training = true). The loss
        // is the sum of the reference losses of the columns, the gradient is checked with
        // respect to every element of the batch matrix.
        // dropout: the seed is reset before every pass, so all of them use the same masks
        public static double MaxBatchGradientError(Layer layer, LossType lossType, double[][] inputs, double[][] targets,
                                                   bool training, bool fused = false, double dropout = 0.0)
        {
            Matrix Batch(double[][] columns) => Matrix.FromColumns(columns[0].Length, columns.Length, j => columns[j]);

            Matrix Run(double[][] columns)
            {
                if (dropout > 0.0)
                {
                    RandomGen.SetSeed(42);
                }
                return layer.Forward(Batch(columns), dropout, training);
            }

            double Loss(double[][] columns)
            {
                var output = Run(columns);
                return Enumerable.Range(0, columns.Length).Sum(j => ReferenceLoss(lossType, output.Column(j), targets[j]));
            }

            var outputs = Run(inputs);
            var targetMatrix = Batch(targets);
            var lossFunction = LossFunctionFactory.Get(lossType);
            var dError = fused ? NN.FusedOutputGradient(lossFunction, outputs, targetMatrix) : lossFunction.Gradient(outputs, targetMatrix);
            var analytic = layer.Backpropagate(dError, fused);

            double maxError = 0.0;
            for (int j = 0; j < inputs.Length; j++)
            {
                for (int i = 0; i < inputs[j].Length; i++)
                {
                    const double h = 1e-6;
                    var plus = inputs.Select(c => (double[])c.Clone()).ToArray();
                    var minus = inputs.Select(c => (double[])c.Clone()).ToArray();
                    plus[j][i] += h;
                    minus[j][i] -= h;

                    var numeric = (Loss(plus) - Loss(minus)) / (2 * h);
                    var error = Math.Abs(numeric - analytic[i, j]) / Math.Max(1e-9, Math.Abs(numeric) + Math.Abs(analytic[i, j]));
                    maxError = Math.Max(maxError, error);
                }
            }
            return maxError;
        }

        // Every weight and bias of the network, the layers without parameters are skipped
        public static IEnumerable<(Matrix matrix, int row, int col)> AllParameters(NN network)
        {
            for (var layer = network.FirstLayer; layer != null; layer = layer.Next)
            {
                if (layer is not ParametricLayer parametric)
                {
                    continue;
                }
                foreach (var matrix in new[] { parametric.Weights, parametric.Bias })
                {
                    for (int row = 0; row < matrix.Rows; row++)
                    {
                        for (int col = 0; col < matrix.Columns; col++)
                        {
                            yield return (matrix, row, col);
                        }
                    }
                }
            }
        }

        // One full-batch SGD step with the given samples must move every parameter along the
        // gradient of the mean cost, which is checked against the central finite difference
        // of the reference loss. The network must use SGD with the given learning rate.
        // batchStatistics: the network has a batch normalization layer, whose training step
        // uses the statistics of the batch. The cost is then the one of a single training
        // pass over all samples, which must fit in one chunk (at most 64).
        // dropout: the step is taken with that dropout. Train and the cost both start from the
        // same seed, so they draw the same masks (one chunk, no shuffling), and the mean cost
        // of the masked network is what the step must be the gradient of.
        public static void AssertTrainStepFollowsTheCostGradient(NN network, LossType lossType,
            List<(double[] input, double[] target)> samples, double learningRate, double maxRelativeError = 1e-5,
            bool batchStatistics = false, double dropout = 0.0)
        {
            Assert.True((!batchStatistics && dropout == 0.0) || samples.Count <= 64, "The batch statistics and the masks are per chunk of 64 samples.");

            double Cost()
            {
                if (!batchStatistics && dropout == 0.0)
                {
                    return samples.Average(s => ReferenceLoss(lossType, network.Forward(s.input), s.target));
                }

                RandomGen.SetSeed(42);
                var outputs = network.FirstLayer.Forward(
                    Matrix.FromColumns(network.FirstLayer.NumberOfInputs, samples.Count, j => samples[j].input), dropout, training: true);
                return samples.Select((s, j) => ReferenceLoss(lossType, outputs.Column(j), s.target)).Average();
            }

            var parameters = AllParameters(network).ToList();
            var numeric = parameters.Select(p =>
            {
                const double h = 1e-6;
                var value = p.matrix[p.row, p.col];
                p.matrix[p.row, p.col] = value + h;
                var plus = Cost();
                p.matrix[p.row, p.col] = value - h;
                var minus = Cost();
                p.matrix[p.row, p.col] = value;
                return (plus - minus) / (2 * h);
            }).ToList();
            var before = parameters.Select(p => p.matrix[p.row, p.col]).ToList();

            RandomGen.SetSeed(42);
            network.Train(samples, 1, dropout);

            for (int i = 0; i < parameters.Count; i++)
            {
                var p = parameters[i];
                var analytic = (before[i] - p.matrix[p.row, p.col]) / learningRate;
                var error = Math.Abs(numeric[i] - analytic) / Math.Max(1e-8, Math.Abs(numeric[i]) + Math.Abs(analytic));
                // A gradient that is exactly zero (the bias in front of a batch normalization is
                // cancelled by its mean subtraction) has only the rounding noise of the finite
                // difference (~1e-16 / h) as its numeric value, which a relative error exaggerates
                Assert.True(error < maxRelativeError || Math.Abs(numeric[i] - analytic) < 1e-9,
                    $"parameter {i}: numeric {numeric[i]}, analytic {analytic}");
            }
        }

        public static NN CreateXorNetwork(OptimizerType optimizerType = OptimizerType.ADAM, double? learningRate = 0.01)
        {
            return new NN(
                new DenseLayer(2, ActivationType.LEAKY_RELU, 4)
                    .AddLayer(ActivationType.LEAKY_RELU, 8)
                    .AddLayer(ActivationType.SOFTMAX, 2),
                LossType.MULTICLASS_CROSS_ENTROPY, optimizerType, learningRate);
        }

        public static double[][] Outputs(NN network, List<(double[] input, double[] target)> data)
        {
            return data.Select(d => network.Forward(d.input)).ToArray();
        }

        public static bool SameOutputs(double[][] a, double[][] b)
        {
            return a.Length == b.Length && a.Zip(b).All(p => p.First.SequenceEqual(p.Second));
        }
    }
}
