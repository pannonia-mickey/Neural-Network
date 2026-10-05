using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class AvgPoolingTests
    {
        static double[] NaiveAvgPool(double[] image, ImageShape input, AvgPool2DLayer layer)
        {
            var output = layer.OutputShape;
            var result = new double[output.Size];
            for (int c = 0; c < output.Channels; c++)
            {
                for (int oy = 0; oy < output.Height; oy++)
                {
                    for (int ox = 0; ox < output.Width; ox++)
                    {
                        double sum = 0.0;
                        for (int py = 0; py < layer.PoolSize; py++)
                        {
                            for (int px = 0; px < layer.PoolSize; px++)
                            {
                                int y = oy * layer.Stride + py;
                                int x = ox * layer.Stride + px;
                                sum += image[(c * input.Height + y) * input.Width + x];
                            }
                        }
                        result[(c * output.Height + oy) * output.Width + ox] = sum / (layer.PoolSize * layer.PoolSize);
                    }
                }
            }
            return result;
        }

        static double[] RandomImage(Random random, int size)
        {
            return Enumerable.Range(0, size).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();
        }

        [Theory]
        [InlineData(2, null)]
        [InlineData(2, 1)]
        [InlineData(3, 1)]
        [InlineData(3, 2)]
        [InlineData(1, null)]
        // The stride is larger than the window, some pixels are never read
        [InlineData(2, 3)]
        public void ForwardMatchesTheNaiveAverage(int poolSize, int? stride)
        {
            var random = new Random(3);
            var shape = new ImageShape(3, 6, 5);
            var layer = new AvgPool2DLayer(shape, poolSize, stride);
            var images = Enumerable.Range(0, 4).Select(_ => RandomImage(random, shape.Size)).ToArray();

            var outputs = layer.Forward(Matrix.FromColumns(shape.Size, images.Length, j => images[j]));

            Assert.Equal(layer.OutputShape.Size, outputs.Rows);
            for (int j = 0; j < images.Length; j++)
            {
                var expected = NaiveAvgPool(images[j], shape, layer);
                var actual = outputs.Column(j);
                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.Equal(expected[i], actual[i], 1e-12);
                }
            }
        }

        [Fact]
        public void OutputShapeAndDefaultStride()
        {
            var layer = new AvgPool2DLayer(new ImageShape(4, 7, 6), 2);

            Assert.Equal(2, layer.Stride);
            Assert.Equal(new ImageShape(4, 3, 3), layer.OutputShape);
            Assert.Equal(4 * 7 * 6, layer.NumberOfInputs);
            Assert.Equal(4 * 3 * 3, layer.NumberOfOutputs);
        }

        [Fact]
        public void HasNoParameters()
        {
            var layer = new AvgPool2DLayer(new ImageShape(1, 4, 4), 2);

            Assert.Equal(0, layer.ParameterCount);
            Assert.Empty(layer.GetWeightsFlattened());
        }

        [Fact]
        public void InvalidArgumentsThrow()
        {
            var shape = new ImageShape(1, 4, 5);
            Assert.ThrowsAny<ArgumentException>(() => new AvgPool2DLayer(new ImageShape(1, 0, 5), 2));
            Assert.ThrowsAny<ArgumentException>(() => new AvgPool2DLayer(shape, 0));
            Assert.ThrowsAny<ArgumentException>(() => new AvgPool2DLayer(shape, 2, 0));
            Assert.ThrowsAny<ArgumentException>(() => new AvgPool2DLayer(shape, 5));
        }

        // Every element of the window contributed equally, so each gets an equal share
        [Fact]
        public void BackwardSharesTheErrorEqually()
        {
            var layer = new AvgPool2DLayer(new ImageShape(1, 2, 2), 2);
            layer.Forward(Matrix.ConvertToMatrix(new double[] { 1, 5, 3, 2 }));

            var inputError = layer.Backpropagate(Matrix.ConvertToMatrix(new double[] { 8 }));

            Assert.Equal(new double[] { 2, 2, 2, 2 }, inputError.ConvertToArray());
        }

        // A pixel in two overlapping windows receives the shares of both
        [Fact]
        public void BackwardSumsTheSharesOfOverlappingWindows()
        {
            // 2x2 windows, stride 1 on a 2x3 image: the middle column is in both windows
            var layer = new AvgPool2DLayer(new ImageShape(1, 2, 3), 2, 1);
            layer.Forward(Matrix.ConvertToMatrix(new double[] { 1, 9, 2, 3, 4, 5 }));

            var inputError = layer.Backpropagate(Matrix.ConvertToMatrix(new double[] { 4, 40 }));

            Assert.Equal(new double[] { 1, 11, 10, 1, 11, 10 }, inputError.ConvertToArray());
        }

        [Fact]
        public void BackwardRejectsAnErrorOfTheWrongSize()
        {
            var layer = new AvgPool2DLayer(new ImageShape(1, 2, 2), 2);
            layer.Forward(Matrix.ConvertToMatrix(new double[] { 1, 2, 3, 4 }));

            Assert.Throws<ArgumentException>(() => layer.Backpropagate(Matrix.Create(3, 1)));
        }

        [Fact]
        public void ForwardRejectsAnInputOfTheWrongSize()
        {
            var layer = new AvgPool2DLayer(new ImageShape(1, 2, 2), 2);

            Assert.Throws<ArgumentException>(() => layer.Forward(Matrix.Create(3, 1)));
        }

        // Every sample (column) and every channel is pooled separately
        [Fact]
        public void SamplesAndChannelsAreKeptApart()
        {
            var layer = new AvgPool2DLayer(new ImageShape(2, 2, 2), 2);
            var first = new double[] { 1, 2, 3, 4, /* channel 1 */ 8, 8, 8, 8 };
            var second = new double[] { 0, 0, 0, 4, /* channel 1 */ 1, 1, 1, 1 };

            var outputs = layer.Forward(Matrix.FromColumns(8, 2, j => j == 0 ? first : second));
            var inputError = layer.Backpropagate(Matrix.FromColumns(2, 2, j => j == 0 ? new double[] { 4, 8 } : new double[] { 0, 4 }));

            Assert.Equal(new double[] { 2.5, 8 }, outputs.Column(0));
            Assert.Equal(new double[] { 1, 1 }, outputs.Column(1));
            Assert.Equal(new double[] { 1, 1, 1, 1, /* channel 1 */ 2, 2, 2, 2 }, inputError.Column(0));
            Assert.Equal(new double[] { 0, 0, 0, 0, /* channel 1 */ 1, 1, 1, 1 }, inputError.Column(1));
        }

        // A large batch is pooled in parallel over the channels (see ParallelWork), a single
        // image is not: both must give the same outputs and the same input errors
        [Fact]
        public void ParallelBatchGivesTheSameResultAsSingleImages()
        {
            var random = new Random(9);
            var shape = new ImageShape(16, 64, 64);
            var layer = new AvgPool2DLayer(shape, 2, 1);
            const int samples = 16;
            var images = Enumerable.Range(0, samples).Select(_ => RandomImage(random, shape.Size)).ToArray();
            var errors = Enumerable.Range(0, samples).Select(_ => RandomImage(random, layer.NumberOfOutputs)).ToArray();

            var outputs = layer.Forward(Matrix.FromColumns(shape.Size, samples, j => images[j]));
            var inputErrors = layer.Backpropagate(Matrix.FromColumns(layer.NumberOfOutputs, samples, j => errors[j]));

            for (int j = 0; j < samples; j++)
            {
                var singleOutput = layer.Forward(Matrix.ConvertToMatrix(images[j])).ConvertToArray();
                var singleError = layer.Backpropagate(Matrix.ConvertToMatrix(errors[j])).ConvertToArray();
                Assert.Equal(singleOutput, outputs.Column(j));
                Assert.Equal(singleError, inputErrors.Column(j));
            }
        }

        [Fact]
        public void InputGradientMatchesFiniteDifference()
        {
            RandomGen.SetSeed(41);
            var random = new Random(4);
            var layer = new AvgPool2DLayer(new ImageShape(2, 4, 5), 2, 1).AddLayer(ActivationType.LINEAR, 2);
            var input = RandomImage(random, layer.NumberOfInputs);

            var error = TestHelpers.MaxGradientError(layer, LossType.MSE, input, new double[] { 0.5, -1.0 });

            Assert.True(error < 1e-6, $"max relative error {error:E2}");
        }

        // The layers in front of the pooling layer learn through it: the parameter gradients
        // of a convolution -> average pooling -> dense network
        [Fact]
        public void LayersBeforeThePoolFollowTheCostGradient()
        {
            const double learningRate = 0.1;
            RandomGen.SetSeed(42);
            var random = new Random(13);
            var layer = new Conv2DLayer(new ImageShape(2, 4, 4), 3, 3, ActivationType.TANH, padding: 1)
                .AddLayer(new AvgPool2DLayer(new ImageShape(3, 4, 4), 2))
                .AddLayer(ActivationType.LINEAR, 2);
            var network = new NN(layer, LossType.MSE, OptimizerType.SGD, learningRate);
            var samples = Enumerable.Range(0, 3)
                .Select(_ => (RandomImage(random, layer.NumberOfInputs), new double[] { random.NextDouble(), random.NextDouble() }))
                .ToList();

            TestHelpers.AssertTrainStepFollowsTheCostGradient(network, LossType.MSE, samples, learningRate);
        }

        [Fact]
        public void ChainRejectsAShapeThatOnlyHasTheSameSize()
        {
            var first = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.RELU); // 2 x 2 x 2

            Assert.Throws<ArgumentException>(() => first.AddLayer(new AvgPool2DLayer(new ImageShape(1, 4, 2), 2)));
        }

        // Both pooling layers have the same shapes, but they are different layers
        [Fact]
        public void SoftUpdateRejectsAnotherPoolingType()
        {
            var shape = new ImageShape(1, 4, 4);
            var avg = new NN(new AvgPool2DLayer(shape, 2).AddLayer(ActivationType.LINEAR, 1), LossType.MSE, OptimizerType.SGD);
            var max = new NN(new MaxPool2DLayer(shape, 2).AddLayer(ActivationType.LINEAR, 1), LossType.MSE, OptimizerType.SGD);

            Assert.Throws<ArgumentException>(() => avg.SoftUpdateFrom(max, 0.5));
            avg.SoftUpdateFrom(avg.Clone(), 0.5);
        }
    }
}
