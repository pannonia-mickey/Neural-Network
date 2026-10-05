using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class DropoutTests
    {
        [Theory]
        [InlineData(0.2)]
        [InlineData(0.5)]
        public void MaskDropsTheGivenFractionAndKeepsTheExpectedValue(double dropout)
        {
            RandomGen.SetSeed(7);
            var layer = new DenseLayer(1, ActivationType.LINEAR, 10000).AddLayer(ActivationType.LINEAR, 1);

            layer.Forward(Matrix.ConvertToMatrix(new[] { 1.0 }), dropout);
            var mask = layer.DropoutMask.ConvertToArray();

            Assert.Equal(dropout, mask.Count(v => v == 0.0) / (double)mask.Length, 0.02);
            Assert.Equal(1.0, mask.Average(), 0.03);
            Assert.All(mask, v => Assert.True(v == 0.0 || Math.Abs(v - 1.0 / (1.0 - dropout)) < 1e-12));
        }

        [Fact]
        public void NoMaskWithoutDropout()
        {
            var layer = new DenseLayer(1, ActivationType.LINEAR, 4).AddLayer(ActivationType.LINEAR, 1);

            layer.Forward(Matrix.ConvertToMatrix(new[] { 1.0 }));

            Assert.Null(layer.DropoutMask);
        }

        [Theory]
        [InlineData(-0.1)]
        [InlineData(1.0)]
        public void DropoutOutsideRangeThrows(double dropout)
        {
            var layer = new DenseLayer(1, ActivationType.LINEAR, 1);

            Assert.Throws<ArgumentOutOfRangeException>(() => layer.Forward(Matrix.ConvertToMatrix(new[] { 1.0 }), dropout));
        }

        // The backward pass multiplies the error by the mask of every layer that applied one,
        // exactly once. Flatten applies none (the layer before it did), so a network with it
        // must backpropagate exactly like the same network without it, with the same masks.
        [Fact]
        public void FlattenDoesNotChangeTheMaskedBackwardPass()
        {
            RandomGen.SetSeed(70);
            Layer Stack(bool flatten)
            {
                var conv = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.TANH);
                if (flatten)
                {
                    conv.AddLayer(new FlattenLayer(new ImageShape(2, 2, 2)));
                }
                return conv.AddLayer(ActivationType.TANH, 6).AddLayer(ActivationType.LINEAR, 2);
            }
            var with = Stack(true);
            var without = Stack(false);
            int offset = 0;
            without.SetWeightsFlattened(with.GetWeightsFlattened(), ref offset);
            var random = new Random(1);
            var input = Enumerable.Range(0, 16).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();
            var error = Matrix.ConvertToMatrix(new double[] { 0.5, -1.0 });

            var outputWith = TestHelpers.Forward(with, input, 0.5);
            var errorWith = with.Backpropagate(error).ConvertToArray();
            var outputWithout = TestHelpers.Forward(without, input, 0.5);
            var errorWithout = without.Backpropagate(error).ConvertToArray();

            Assert.NotNull(with.DropoutMask);
            Assert.Equal(outputWithout.ConvertToArray(), outputWith.ConvertToArray());
            Assert.Equal(errorWithout, errorWith);
        }

        [Fact]
        public void InputGradientThroughFlattenMatchesFiniteDifference()
        {
            RandomGen.SetSeed(71);
            var random = new Random(2);
            var layer = new Conv2DLayer(new ImageShape(2, 4, 4), 3, 3, ActivationType.TANH, padding: 1)
                .AddLayer(new AvgPool2DLayer(new ImageShape(3, 4, 4), 2))
                .AddLayer(new FlattenLayer(new ImageShape(3, 2, 2)))
                .AddLayer(ActivationType.TANH, 6)
                .AddLayer(ActivationType.LINEAR, 2);
            var input = Enumerable.Range(0, layer.NumberOfInputs).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();

            var error = TestHelpers.MaxGradientError(layer, LossType.MSE, input, new double[] { 0.5, -1.0 }, dropout: 0.5);

            Assert.True(error < 1e-6, $"max relative error {error:E2}");
        }

        // The masks are drawn per sample (column), and batch normalization in training mode
        // couples the samples: the gradient must still follow the masked network
        [Fact]
        public void InputGradientThroughBatchNormMatchesFiniteDifference()
        {
            RandomGen.SetSeed(72);
            var random = new Random(3);
            var layer = new DenseLayer(3, ActivationType.TANH, 5)
                .AddLayer(new BatchNormLayer(5, ActivationType.TANH))
                .AddLayer(ActivationType.TANH, 4)
                .AddLayer(ActivationType.LINEAR, 2);
            double[][] Batch(int size) => Enumerable.Range(0, 6).Select(_ => Enumerable.Range(0, size).Select(__ => random.NextDouble() * 2.0 - 1.0).ToArray()).ToArray();

            var error = TestHelpers.MaxBatchGradientError(layer, LossType.MSE, Batch(3), Batch(2), training: true, dropout: 0.4);

            Assert.True(error < 1e-6, $"max relative error {error:E2}");
        }

        // The parameter gradients of a step with dropout, against the finite difference of
        // the cost of the masked network
        [Fact]
        public void DenseParametersFollowTheMaskedCostGradient()
        {
            const double learningRate = 0.1;
            RandomGen.SetSeed(73);
            var random = new Random(4);
            var layer = new DenseLayer(4, ActivationType.TANH, 8).AddLayer(ActivationType.TANH, 6).AddLayer(ActivationType.LINEAR, 2);
            var network = new NN(layer, LossType.MSE, OptimizerType.SGD, learningRate);
            var samples = Enumerable.Range(0, 5)
                .Select(_ => (Enumerable.Range(0, 4).Select(__ => random.NextDouble() * 2.0 - 1.0).ToArray(), new double[] { random.NextDouble(), random.NextDouble() }))
                .ToList();

            TestHelpers.AssertTrainStepFollowsTheCostGradient(network, LossType.MSE, samples, learningRate, dropout: 0.4);
        }

        [Fact]
        public void ImageNetworkParametersFollowTheMaskedCostGradient()
        {
            const double learningRate = 0.1;
            RandomGen.SetSeed(74);
            var random = new Random(5);
            var layer = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.LINEAR)
                .AddLayer(new BatchNormLayer(new ImageShape(2, 2, 2), ActivationType.TANH))
                .AddLayer(new AvgPool2DLayer(new ImageShape(2, 2, 2), 1))
                .AddLayer(new FlattenLayer(new ImageShape(2, 2, 2)))
                .AddLayer(ActivationType.TANH, 6)
                .AddLayer(ActivationType.LINEAR, 2);
            var network = new NN(layer, LossType.MSE, OptimizerType.SGD, learningRate);
            var samples = Enumerable.Range(0, 4)
                .Select(_ => (Enumerable.Range(0, 16).Select(__ => random.NextDouble() * 2.0 - 1.0).ToArray(), new double[] { random.NextDouble(), random.NextDouble() }))
                .ToList();

            TestHelpers.AssertTrainStepFollowsTheCostGradient(network, LossType.MSE, samples, learningRate, 1e-4, batchStatistics: true, dropout: 0.3);
        }
    }
}
