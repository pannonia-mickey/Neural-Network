using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class FlattenTests
    {
        [Fact]
        public void HasTheSizeOfTheImageAndNoParameters()
        {
            var layer = new FlattenLayer(new ImageShape(3, 4, 5));

            Assert.Equal(60, layer.NumberOfInputs);
            Assert.Equal(60, layer.NumberOfOutputs);
            Assert.Equal(0, layer.ParameterCount);
            Assert.Empty(layer.GetWeightsFlattened());
        }

        [Fact]
        public void ForwardAndBackwardKeepTheValues()
        {
            var layer = new FlattenLayer(new ImageShape(2, 2, 2));
            var images = new[] { new double[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new double[] { 8, 7, 6, 5, 4, 3, 2, 1 } };
            var errors = new[] { new double[] { 1, 0, 1, 0, 1, 0, 1, 0 }, new double[] { 0, 2, 0, 2, 0, 2, 0, 2 } };

            var outputs = layer.Forward(Matrix.FromColumns(8, 2, j => images[j]));
            var inputError = layer.Backpropagate(Matrix.FromColumns(8, 2, j => errors[j]));

            Assert.Equal(images[0], outputs.Column(0));
            Assert.Equal(images[1], outputs.Column(1));
            Assert.Equal(errors[0], inputError.Column(0));
            Assert.Equal(errors[1], inputError.Column(1));
        }

        [Fact]
        public void InvalidArgumentsThrow()
        {
            Assert.ThrowsAny<ArgumentException>(() => new FlattenLayer(new ImageShape(0, 2, 2)));

            var layer = new FlattenLayer(new ImageShape(1, 2, 2));
            Assert.Throws<ArgumentException>(() => layer.Forward(Matrix.Create(3, 1)));
            layer.Forward(Matrix.Create(4, 1));
            Assert.Throws<ArgumentException>(() => layer.Backpropagate(Matrix.Create(3, 1)));
        }

        // Same size is not enough, the shape in front of a flatten layer must match too
        [Fact]
        public void ChainChecksTheImageShape()
        {
            var conv = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.RELU); // 2 x 2 x 2 = 8 outputs

            Assert.Throws<ArgumentException>(() => conv.AddLayer(new FlattenLayer(new ImageShape(1, 2, 4))));
            Assert.Throws<ArgumentException>(() => conv.AddLayer(new FlattenLayer(new ImageShape(1, 3, 3))));

            var chain = conv.AddLayer(new FlattenLayer(new ImageShape(2, 2, 2)));
            Assert.Same(conv, chain);
        }

        // The output has no shape, so a layer after it only has to fit the size: it can
        // be a dense layer, or an image layer of any shape with that many values
        [Fact]
        public void TheOutputIsAPlainVector()
        {
            var chain = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.RELU)
                .AddLayer(new FlattenLayer(new ImageShape(2, 2, 2)))
                .AddLayer(new MaxPool2DLayer(new ImageShape(1, 4, 2), 2));

            Assert.Equal(1 * 2 * 1, chain.NetworkOutputs);
        }

        // The layer before it has dropped the nodes already, flatten must not drop again
        [Fact]
        public void DropoutIsNotAppliedTwice()
        {
            RandomGen.SetSeed(43);
            var layer = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.RELU)
                .AddLayer(new FlattenLayer(new ImageShape(2, 2, 2)))
                .AddLayer(ActivationType.LINEAR, 2);
            var input = Matrix.ConvertToMatrix(Enumerable.Range(0, 16).Select(i => i * 0.1).ToArray());

            layer.Forward(input, 0.5);

            Assert.NotNull(layer.DropoutMask);
            Assert.Null(layer.Next.DropoutMask);
        }

        [Fact]
        public void ConvolutionFlattenDenseMatchesFiniteDifference()
        {
            RandomGen.SetSeed(44);
            var random = new Random(5);
            var layer = new Conv2DLayer(new ImageShape(2, 4, 4), 3, 3, ActivationType.TANH, padding: 1)
                .AddLayer(new FlattenLayer(new ImageShape(3, 4, 4)))
                .AddLayer(ActivationType.LINEAR, 2);
            var input = Enumerable.Range(0, layer.NumberOfInputs).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();

            var error = TestHelpers.MaxGradientError(layer, LossType.MSE, input, new double[] { 0.5, -1.0 });

            Assert.True(error < 1e-6, $"max relative error {error:E2}");
        }

        // A network with the flatten layer gives the same outputs as without it, after
        // its parameters are copied (the layer only marks the boundary)
        [Fact]
        public void ChangesNothingInTheOutputs()
        {
            RandomGen.SetSeed(45);
            var random = new Random(6);
            var withFlatten = new NN(
                new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.TANH)
                    .AddLayer(new FlattenLayer(new ImageShape(2, 2, 2)))
                    .AddLayer(ActivationType.LINEAR, 2),
                LossType.MSE, OptimizerType.SGD);
            var without = new NN(
                new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.TANH).AddLayer(ActivationType.LINEAR, 2),
                LossType.MSE, OptimizerType.SGD);
            int offset = 0;
            without.SetWeightsFlattened(withFlatten.GetWeightsFlattened(), ref offset);
            var image = Enumerable.Range(0, 16).Select(_ => random.NextDouble()).ToArray();

            Assert.Equal(withFlatten.Forward(image), without.Forward(image));
        }

        [Fact]
        public void TrainsInsideANetworkAndSurvivesCloneAndJson()
        {
            RandomGen.SetSeed(46);
            var random = new Random(7);
            var network = new NN(
                new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.TANH)
                    .AddLayer(new FlattenLayer(new ImageShape(2, 2, 2)))
                    .AddLayer(ActivationType.LINEAR, 2),
                LossType.MSE, OptimizerType.SGD, 0.05);
            var data = Enumerable.Range(0, 6)
                .Select(_ => (Enumerable.Range(0, 16).Select(__ => random.NextDouble()).ToArray(), new double[] { 1, -1 }))
                .ToList();

            network.Train(data, 10, dropout: 0.2, batchSize: 3);

            var clone = network.Clone();
            var loaded = NN.FromJson(network.ToJson());
            Assert.IsType<FlattenLayer>(clone.FirstLayer.Next);
            Assert.IsType<FlattenLayer>(loaded.FirstLayer.Next);
            Assert.Equal(network.Forward(data[0].Item1), clone.Forward(data[0].Item1));
            Assert.Equal(network.Forward(data[0].Item1), loaded.Forward(data[0].Item1));
        }
    }
}
