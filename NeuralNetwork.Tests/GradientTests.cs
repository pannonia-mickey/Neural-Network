using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class GradientTests
    {
        const double MaxRelativeError = 1e-6;

        static readonly double[] Input = { 0.3, -0.7, 1.1 };

        [Theory]
        [InlineData(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY, true)]
        [InlineData(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY, false)]
        [InlineData(ActivationType.SOFTMAX, LossType.MSE, false)]
        [InlineData(ActivationType.SIGMOID, LossType.BINARY_CROSS_ENTROPY, true)]
        [InlineData(ActivationType.SIGMOID, LossType.BINARY_CROSS_ENTROPY, false)]
        [InlineData(ActivationType.SIGMOID, LossType.MSE, false)]
        [InlineData(ActivationType.LINEAR, LossType.MSE, false)]
        [InlineData(ActivationType.LINEAR, LossType.HUBER, false)]
        public void OutputLayerGradientMatchesFiniteDifference(ActivationType outputActivation, LossType lossType, bool fused)
        {
            RandomGen.SetSeed(1);
            var target = outputActivation == ActivationType.SOFTMAX ? new double[] { 0, 1, 0 } : new double[] { 1, 0 };
            var layer = new DenseLayer(3, ActivationType.TANH, 5).AddLayer(outputActivation, target.Length);

            Assert.True(TestHelpers.MaxGradientError(layer, lossType, Input, target, fused) < MaxRelativeError);
        }

        [Theory]
        [InlineData(ActivationType.SIGMOID, 0.0)]
        [InlineData(ActivationType.SIGMOID, 0.3)]
        [InlineData(ActivationType.TANH, 0.0)]
        [InlineData(ActivationType.TANH, 0.6)]
        [InlineData(ActivationType.RELU, 0.0)]
        [InlineData(ActivationType.LEAKY_RELU, 0.0)]
        [InlineData(ActivationType.LEAKY_RELU, 0.3)]
        [InlineData(ActivationType.ELU, 0.0)]
        [InlineData(ActivationType.GELU, 0.0)]
        [InlineData(ActivationType.GELU, 0.4)]
        public void HiddenLayerGradientMatchesFiniteDifference(ActivationType hiddenActivation, double dropout)
        {
            RandomGen.SetSeed(3);
            var layer = new DenseLayer(3, hiddenActivation, 6)
                .AddLayer(hiddenActivation, 5)
                .AddLayer(ActivationType.LINEAR, 2);

            var error = TestHelpers.MaxGradientError(layer, LossType.MSE, Input, new double[] { 0.5, -1.0 }, dropout: dropout);

            Assert.True(error < MaxRelativeError, $"max relative error {error:E2}");
        }

        // Targets far from the output, so backprop goes through the linear (clipped) part of Huber
        [Fact]
        public void HuberGradientMatchesFiniteDifferenceForLargeErrors()
        {
            RandomGen.SetSeed(2);
            var layer = new DenseLayer(3, ActivationType.TANH, 5).AddLayer(ActivationType.LINEAR, 2);
            var target = new double[] { 5.0, -5.0 };
            var output = layer.Forward(Matrix.ConvertToMatrix(Input)).ConvertToArray();
            Assert.All(output.Zip(target), p => Assert.True(Math.Abs(p.First - p.Second) > 1.0));

            var error = TestHelpers.MaxGradientError(layer, LossType.HUBER, Input, target);

            Assert.True(error < MaxRelativeError, $"max relative error {error:E2}");
        }

        static IEnumerable<(Matrix matrix, int row, int col)> AllParameters(NN network)
        {
            for (var layer = network.FirstLayer; layer != null; layer = layer.Next)
            {
                foreach (var matrix in new[] { layer.AsDense().Weights, layer.AsDense().Bias })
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

        // One full-batch SGD step must follow the gradient of the cost, whether or not the
        // network uses the fused output gradient for the activation and loss combination
        [Theory]
        [InlineData(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY)]
        [InlineData(ActivationType.SIGMOID, LossType.BINARY_CROSS_ENTROPY)]
        [InlineData(ActivationType.SIGMOID, LossType.MULTICLASS_CROSS_ENTROPY)]
        [InlineData(ActivationType.SOFTMAX, LossType.BINARY_CROSS_ENTROPY)]
        [InlineData(ActivationType.SOFTMAX, LossType.MSE)]
        [InlineData(ActivationType.SIGMOID, LossType.MSE)]
        [InlineData(ActivationType.LINEAR, LossType.MSE)]
        [InlineData(ActivationType.LINEAR, LossType.HUBER)]
        public void TrainStepFollowsTheCostGradient(ActivationType outputActivation, LossType lossType)
        {
            AssertTrainStepFollowsTheCostGradient(outputActivation, lossType, new double[] { 0, 1, 0 });
        }

        // The fused softmax gradient must stay exact for targets that do not sum to 1
        [Theory]
        [InlineData(new double[] { 1, 1, 0 })]
        [InlineData(new double[] { 0, 0, 0 })]
        [InlineData(new double[] { 0.2, 0.5, 0.1 })]
        [InlineData(new double[] { 0.25, 0.5, 0.25 })]
        public void FusedSoftmaxStepFollowsTheCostGradientForAnyTarget(double[] target)
        {
            AssertTrainStepFollowsTheCostGradient(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY, target);
        }

        static void AssertTrainStepFollowsTheCostGradient(ActivationType outputActivation, LossType lossType, double[] target)
        {
            const double learningRate = 0.1;
            RandomGen.SetSeed(4);
            var network = new NN(new DenseLayer(3, ActivationType.TANH, 4).AddLayer(outputActivation, 3),
                                 lossType, OptimizerType.SGD, learningRate);

            var parameters = AllParameters(network).ToList();
            var numeric = parameters.Select(p =>
            {
                const double h = 1e-6;
                var value = p.matrix[p.row, p.col];
                p.matrix[p.row, p.col] = value + h;
                var plus = TestHelpers.ReferenceLoss(lossType, network.Forward(Input), target);
                p.matrix[p.row, p.col] = value - h;
                var minus = TestHelpers.ReferenceLoss(lossType, network.Forward(Input), target);
                p.matrix[p.row, p.col] = value;
                return (plus - minus) / (2 * h);
            }).ToList();
            var before = parameters.Select(p => p.matrix[p.row, p.col]).ToList();

            network.Train(new List<(double[], double[])> { (Input, target) }, 1);

            for (int i = 0; i < parameters.Count; i++)
            {
                var p = parameters[i];
                var analytic = (before[i] - p.matrix[p.row, p.col]) / learningRate;
                var error = Math.Abs(numeric[i] - analytic) / Math.Max(1e-8, Math.Abs(numeric[i]) + Math.Abs(analytic));
                Assert.True(error < 1e-5, $"parameter {i}: numeric {numeric[i]}, analytic {analytic}");
            }
        }

        // With a saturated output the chain rule through the activation underflows to zero,
        // the fused gradient aL - y keeps learning
        [Theory]
        [InlineData(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY)]
        [InlineData(ActivationType.SIGMOID, LossType.BINARY_CROSS_ENTROPY)]
        public void SaturatedOutputStillLearns(ActivationType outputActivation, LossType lossType)
        {
            const double learningRate = 0.1;
            var softmax = outputActivation == ActivationType.SOFTMAX;
            var network = new NN(new DenseLayer(1, outputActivation, softmax ? 2 : 1), lossType, OptimizerType.SGD, learningRate);
            var weights = network.FirstLayer.AsDense().Weights;
            weights[0, 0] = 50.0;
            if (softmax)
            {
                weights[1, 0] = -50.0;
            }
            network.FirstLayer.AsDense().Bias.Clear();
            // The output is confidently wrong: [1, e^-100] for softmax, 1 - e^-50 for sigmoid
            var target = softmax ? new double[] { 0, 1 } : new double[] { 0 };

            network.Train(new List<(double[], double[])> { (new double[] { 1 }, target) }, 1);

            // dL/dz = aL - y = 1 for the first output (and -1 for the second softmax output)
            Assert.Equal(50.0 - learningRate, weights[0, 0], 1e-9);
            if (softmax)
            {
                Assert.Equal(-50.0 + learningRate, weights[1, 0], 1e-9);
            }
        }
    }
}
