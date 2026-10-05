namespace NeuralNetwork.Tests
{
    public class PoolingTests
    {
        static double[] NaiveMaxPool(double[] image, ImageShape input, MaxPool2DLayer layer)
        {
            var output = layer.OutputShape;
            var result = new double[output.Size];
            for (int c = 0; c < output.Channels; c++)
            {
                for (int oy = 0; oy < output.Height; oy++)
                {
                    for (int ox = 0; ox < output.Width; ox++)
                    {
                        double max = double.NegativeInfinity;
                        for (int py = 0; py < layer.PoolSize; py++)
                        {
                            for (int px = 0; px < layer.PoolSize; px++)
                            {
                                int y = oy * layer.Stride + py;
                                int x = ox * layer.Stride + px;
                                max = Math.Max(max, image[(c * input.Height + y) * input.Width + x]);
                            }
                        }
                        result[(c * output.Height + oy) * output.Width + ox] = max;
                    }
                }
            }
            return result;
        }

        [Theory]
        [InlineData(2, null)]
        [InlineData(2, 1)]
        [InlineData(3, 1)]
        [InlineData(3, 2)]
        [InlineData(1, null)]
        // The stride is larger than the window, some pixels are never read
        [InlineData(2, 3)]
        public void ForwardMatchesTheNaiveMaximum(int poolSize, int? stride)
        {
            var random = new Random(3);
            var shape = new ImageShape(3, 6, 5);
            var layer = new MaxPool2DLayer(shape, poolSize, stride);
            var images = Enumerable.Range(0, 4)
                .Select(_ => Enumerable.Range(0, shape.Size).Select(__ => random.NextDouble() * 2.0 - 1.0).ToArray())
                .ToArray();

            var outputs = layer.Forward(Matrix.FromColumns(shape.Size, images.Length, j => images[j]));

            Assert.Equal(layer.OutputShape.Size, outputs.Rows);
            for (int j = 0; j < images.Length; j++)
            {
                Assert.Equal(NaiveMaxPool(images[j], shape, layer), outputs.Column(j));
            }
        }

        [Fact]
        public void OutputShapeAndDefaultStride()
        {
            var layer = new MaxPool2DLayer(new ImageShape(4, 7, 6), 2);

            Assert.Equal(2, layer.Stride);
            // The last row of an odd image is dropped: (7 - 2) / 2 + 1 = 3
            Assert.Equal(new ImageShape(4, 3, 3), layer.OutputShape);
            Assert.Equal(4 * 7 * 6, layer.NumberOfInputs);
            Assert.Equal(4 * 3 * 3, layer.NumberOfOutputs);
        }

        [Fact]
        public void HasNoParameters()
        {
            var layer = new MaxPool2DLayer(new ImageShape(1, 4, 4), 2);

            Assert.Equal(0, layer.ParameterCount);
            Assert.Empty(layer.GetWeightsFlattened());
        }

        [Fact]
        public void InvalidArgumentsThrow()
        {
            var shape = new ImageShape(1, 4, 5);
            Assert.ThrowsAny<ArgumentException>(() => new MaxPool2DLayer(new ImageShape(1, 0, 5), 2));
            Assert.ThrowsAny<ArgumentException>(() => new MaxPool2DLayer(shape, 0));
            Assert.ThrowsAny<ArgumentException>(() => new MaxPool2DLayer(shape, 2, 0));
            Assert.ThrowsAny<ArgumentException>(() => new MaxPool2DLayer(shape, 5));
        }

        // Only the maximum of a window influenced the output, it gets the whole error
        [Fact]
        public void BackwardRoutesTheErrorToTheMaximum()
        {
            // One 2x2 window with the maximum at (0, 1)
            var layer = new MaxPool2DLayer(new ImageShape(1, 2, 2), 2);
            layer.Forward(Matrix.ConvertToMatrix(new double[] { 1, 5, 3, 2 }));

            var inputError = layer.Backpropagate(Matrix.ConvertToMatrix(new double[] { 7 }));

            Assert.Equal(new double[] { 0, 7, 0, 0 }, inputError.ConvertToArray());
        }

        // A pixel that is the maximum of two overlapping windows receives both errors
        [Fact]
        public void BackwardSumsTheErrorsOfOverlappingWindows()
        {
            // Rows:  1 9 2
            //        3 4 5   2x2 windows, stride 1: both top windows have the maximum 9
            var layer = new MaxPool2DLayer(new ImageShape(1, 2, 3), 2, 1);
            var output = layer.Forward(Matrix.ConvertToMatrix(new double[] { 1, 9, 2, 3, 4, 5 }));
            Assert.Equal(new double[] { 9, 9 }, output.ConvertToArray());

            var inputError = layer.Backpropagate(Matrix.ConvertToMatrix(new double[] { 1, 10 }));

            Assert.Equal(new double[] { 0, 11, 0, 0, 0, 0 }, inputError.ConvertToArray());
        }

        // A NaN makes the output NaN wherever it sits in the window
        [Theory]
        [InlineData(0)]
        [InlineData(1)]
        [InlineData(3)]
        public void ANanInTheWindowGivesNan(int nanPosition)
        {
            var layer = new MaxPool2DLayer(new ImageShape(1, 2, 2), 2);
            var image = new double[] { 1, 2, 3, 4 };
            image[nanPosition] = double.NaN;

            var output = layer.Forward(Matrix.ConvertToMatrix(image));

            Assert.True(double.IsNaN(output[0, 0]));
        }

        [Fact]
        public void BackwardRejectsAnErrorOfTheWrongSize()
        {
            var layer = new MaxPool2DLayer(new ImageShape(1, 2, 2), 2);
            layer.Forward(Matrix.ConvertToMatrix(new double[] { 1, 2, 3, 4 }));

            Assert.Throws<ArgumentException>(() => layer.Backpropagate(Matrix.Create(3, 1)));
        }

        [Fact]
        public void TheFirstOfEqualValuesWins()
        {
            var layer = new MaxPool2DLayer(new ImageShape(1, 2, 2), 2);
            layer.Forward(Matrix.ConvertToMatrix(new double[] { 4, 4, 4, 4 }));

            var inputError = layer.Backpropagate(Matrix.ConvertToMatrix(new double[] { 1 }));

            Assert.Equal(new double[] { 1, 0, 0, 0 }, inputError.ConvertToArray());
        }

        // Every sample (column) and every channel is pooled separately
        [Fact]
        public void BackwardKeepsSamplesAndChannelsApart()
        {
            var layer = new MaxPool2DLayer(new ImageShape(2, 2, 2), 2);
            var first = new double[] { 1, 2, 3, 4, /* channel 1 */ 8, 7, 6, 5 };
            var second = new double[] { 9, 1, 1, 1, /* channel 1 */ 1, 1, 1, 9 };
            layer.Forward(Matrix.FromColumns(8, 2, j => j == 0 ? first : second));

            var inputError = layer.Backpropagate(Matrix.FromColumns(2, 2, j => j == 0 ? new double[] { 1, 2 } : new double[] { 3, 4 }));

            Assert.Equal(new double[] { 0, 0, 0, 1, /* channel 1 */ 2, 0, 0, 0 }, inputError.Column(0));
            Assert.Equal(new double[] { 3, 0, 0, 0, /* channel 1 */ 0, 0, 0, 4 }, inputError.Column(1));
        }

        // A large batch is pooled in parallel over the channels (see ParallelWork), a single
        // image is not: both must give the same outputs and the same input errors
        [Fact]
        public void ParallelBatchGivesTheSameResultAsSingleImages()
        {
            var random = new Random(9);
            var shape = new ImageShape(16, 64, 64);
            var layer = new MaxPool2DLayer(shape, 2, 1);
            const int samples = 16;
            double[] Random(int size) => Enumerable.Range(0, size).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();
            var images = Enumerable.Range(0, samples).Select(_ => Random(shape.Size)).ToArray();
            var errors = Enumerable.Range(0, samples).Select(_ => Random(layer.NumberOfOutputs)).ToArray();

            var outputs = layer.Forward(Matrix.FromColumns(shape.Size, samples, j => images[j]));
            var inputErrors = layer.Backpropagate(Matrix.FromColumns(layer.NumberOfOutputs, samples, j => errors[j]));

            for (int j = 0; j < samples; j++)
            {
                var singleOutput = layer.Forward(Matrix.ConvertToMatrix(images[j])).ConvertToArray();
                var singleError = layer.Backpropagate(Matrix.ConvertToMatrix(errors[j])).ConvertToArray();
                Assert.Equal(singleOutput, outputs.Column(j));
                // Overlapping windows add errors up in the same order in both cases
                Assert.Equal(singleError, inputErrors.Column(j));
            }
        }

        [Fact]
        public void InputGradientMatchesFiniteDifference()
        {
            RandomGen.SetSeed(16);
            var random = new Random(4);
            var layer = new MaxPool2DLayer(new ImageShape(2, 4, 5), 2, 1).AddLayer(ActivationType.LINEAR, 2);
            var input = Enumerable.Range(0, layer.NumberOfInputs).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();

            var error = TestHelpers.MaxGradientError(layer, LossType.MSE, input, new double[] { 0.5, -1.0 });

            Assert.True(error < 1e-6, $"max relative error {error:E2}");
        }
    }
}
