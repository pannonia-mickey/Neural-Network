using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class ConvolutionTests
    {
        const double MaxRelativeError = 1e-6;

        static double[] RandomImage(Random random, int size)
        {
            return Enumerable.Range(0, size).Select(_ => random.NextDouble() * 2.0 - 1.0).ToArray();
        }

        // The textbook definition with four nested loops, independent of the im2col product:
        // the output at (oc, oy, ox) is the bias plus the sum of the kernel times the patch
        static double[] NaiveConvolution(double[] image, ImageShape input, Conv2DLayer layer)
        {
            var output = layer.OutputShape;
            var result = new double[output.Size];
            int k = layer.KernelSize;
            for (int oc = 0; oc < output.Channels; oc++)
            {
                for (int oy = 0; oy < output.Height; oy++)
                {
                    for (int ox = 0; ox < output.Width; ox++)
                    {
                        double sum = layer.Bias[oc, 0];
                        for (int c = 0; c < input.Channels; c++)
                        {
                            for (int ky = 0; ky < k; ky++)
                            {
                                for (int kx = 0; kx < k; kx++)
                                {
                                    int y = oy * layer.Stride - layer.Padding + ky;
                                    int x = ox * layer.Stride - layer.Padding + kx;
                                    if (y < 0 || y >= input.Height || x < 0 || x >= input.Width)
                                    {
                                        continue; // zero padding
                                    }
                                    sum += layer.Weights[oc, (c * k + ky) * k + kx] * image[(c * input.Height + y) * input.Width + x];
                                }
                            }
                        }
                        result[(oc * output.Height + oy) * output.Width + ox] = sum;
                    }
                }
            }
            return result;
        }

        [Theory]
        [InlineData(3, 1, 0)]
        [InlineData(3, 1, 1)]
        [InlineData(3, 2, 1)]
        [InlineData(2, 2, 0)]
        [InlineData(1, 1, 0)]
        [InlineData(5, 1, 2)]
        [InlineData(3, 3, 0)]
        // The stride is larger than the kernel, some pixels are never read
        [InlineData(2, 3, 0)]
        public void ForwardMatchesTheNaiveConvolution(int kernelSize, int stride, int padding)
        {
            RandomGen.SetSeed(11);
            var random = new Random(5);
            // A non-square image with several channels catches a mixed up row or channel order
            var shape = new ImageShape(2, 5, 6);
            var layer = new Conv2DLayer(shape, 3, kernelSize, ActivationType.LINEAR, stride, padding);
            layer.Bias.Initialize(() => random.NextDouble() - 0.5);
            var images = Enumerable.Range(0, 3).Select(_ => RandomImage(random, shape.Size)).ToArray();

            var outputs = layer.Forward(Matrix.FromColumns(shape.Size, images.Length, j => images[j]));

            Assert.Equal(layer.OutputShape.Size, outputs.Rows);
            for (int j = 0; j < images.Length; j++)
            {
                var expected = NaiveConvolution(images[j], shape, layer);
                var actual = outputs.Column(j);
                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.Equal(expected[i], actual[i], 1e-12);
                }
            }
        }

        [Fact]
        public void OutputShapeFollowsTheConvolutionFormula()
        {
            var valid = new Conv2DLayer(new ImageShape(1, 28, 28), 8, 5, ActivationType.RELU);
            Assert.Equal(new ImageShape(8, 24, 24), valid.OutputShape);
            Assert.Equal(784, valid.NumberOfInputs);
            Assert.Equal(8 * 24 * 24, valid.NumberOfOutputs);

            var strided = new Conv2DLayer(new ImageShape(1, 28, 28), 8, 5, ActivationType.RELU, stride: 2, padding: 2);
            Assert.Equal(new ImageShape(8, 14, 14), strided.OutputShape);

            // The last window that does not fit is dropped: (6 - 3) / 2 + 1 = 2
            var rounded = new Conv2DLayer(new ImageShape(1, 6, 6), 1, 3, ActivationType.RELU, stride: 2);
            Assert.Equal(new ImageShape(1, 2, 2), rounded.OutputShape);
        }

        [Fact]
        public void ParametersAreSharedAcrossPositions()
        {
            // 3 input channels, 3x3 kernels, 8 output channels: 8 * 27 weights + 8 biases,
            // however large the image is
            var layer = new Conv2DLayer(new ImageShape(3, 32, 32), 8, 3, ActivationType.RELU);

            Assert.Equal(8 * 27 + 8, layer.ParameterCount);
            Assert.Equal(8, layer.Weights.Rows);
            Assert.Equal(27, layer.Weights.Columns);
        }

        [Fact]
        public void InvalidArgumentsThrow()
        {
            var shape = new ImageShape(2, 5, 6);
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(new ImageShape(0, 5, 6), 3, 3, ActivationType.RELU));
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(new ImageShape(2, 5, -1), 3, 3, ActivationType.RELU));
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(shape, 0, 3, ActivationType.RELU));
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(shape, 3, 0, ActivationType.RELU));
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(shape, 3, 3, ActivationType.RELU, stride: 0));
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(shape, 3, 3, ActivationType.RELU, padding: -1));
            // A kernel that only covers padding would see nothing but zeros
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(shape, 3, 3, ActivationType.RELU, padding: 3));
            // The kernel does not fit into the image, even padded
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(shape, 3, 7, ActivationType.RELU));
            Assert.ThrowsAny<ArgumentException>(() => new Conv2DLayer(new ImageShape(int.MaxValue, 2, 2), 3, 1, ActivationType.RELU));
        }

        [Fact]
        public void ForwardRejectsAnInputOfTheWrongSize()
        {
            var layer = new Conv2DLayer(new ImageShape(2, 5, 6), 3, 3, ActivationType.RELU);

            Assert.Throws<ArgumentException>(() => layer.Forward(Matrix.Create(59, 1)));
        }

        // Every column of a batch is a separate image, whatever the other columns hold
        [Fact]
        public void BatchColumnsAreIndependent()
        {
            RandomGen.SetSeed(12);
            var random = new Random(6);
            var shape = new ImageShape(2, 5, 5);
            var layer = new Conv2DLayer(shape, 3, 3, ActivationType.TANH, padding: 1);
            var images = Enumerable.Range(0, 4).Select(_ => RandomImage(random, shape.Size)).ToArray();

            var batch = layer.Forward(Matrix.FromColumns(shape.Size, images.Length, j => images[j]));

            for (int j = 0; j < images.Length; j++)
            {
                var single = layer.Forward(Matrix.ConvertToMatrix(images[j])).ConvertToArray();
                var column = batch.Column(j);
                for (int i = 0; i < single.Length; i++)
                {
                    Assert.Equal(single[i], column[i], 1e-12);
                }
            }
        }

        // A large batch runs the patch copies in parallel (see ParallelWork), a single image
        // does not: both must give the same outputs and the same input errors
        [Fact]
        public void ParallelBatchGivesTheSameResultAsSingleImages()
        {
            RandomGen.SetSeed(17);
            var random = new Random(11);
            var shape = new ImageShape(3, 32, 32);
            var layer = new Conv2DLayer(shape, 4, 3, ActivationType.TANH, padding: 1);
            const int samples = 16;
            var images = Enumerable.Range(0, samples).Select(_ => RandomImage(random, shape.Size)).ToArray();
            var errors = Enumerable.Range(0, samples).Select(_ => RandomImage(random, layer.NumberOfOutputs)).ToArray();

            var outputs = layer.Forward(Matrix.FromColumns(shape.Size, samples, j => images[j]));
            var inputErrors = layer.Backpropagate(Matrix.FromColumns(layer.NumberOfOutputs, samples, j => errors[j]));

            for (int j = 0; j < samples; j++)
            {
                var singleOutput = layer.Forward(Matrix.ConvertToMatrix(images[j])).ConvertToArray();
                var singleError = layer.Backpropagate(Matrix.ConvertToMatrix(errors[j])).ConvertToArray();
                var outputColumn = outputs.Column(j);
                var errorColumn = inputErrors.Column(j);
                for (int i = 0; i < singleOutput.Length; i++)
                {
                    Assert.Equal(singleOutput[i], outputColumn[i], 1e-10);
                }
                for (int i = 0; i < singleError.Length; i++)
                {
                    Assert.Equal(singleError[i], errorColumn[i], 1e-10);
                }
            }
        }

        // dL/dx through convolution, pooling and a dense layer against the finite difference
        [Theory]
        [InlineData(0.0)]
        [InlineData(0.3)]
        public void InputGradientMatchesFiniteDifference(double dropout)
        {
            RandomGen.SetSeed(13);
            var random = new Random(7);
            var layer = ConvNetworkTests.ConvStack();
            var input = RandomImage(random, layer.NumberOfInputs);

            var error = TestHelpers.MaxGradientError(layer, LossType.MSE, input, new double[] { 0.5, -1.0 }, dropout: dropout);

            Assert.True(error < MaxRelativeError, $"max relative error {error:E2}");
        }

        [Theory]
        [InlineData(1, 0)]
        [InlineData(2, 1)]
        public void InputGradientWithStrideAndPaddingMatchesFiniteDifference(int stride, int padding)
        {
            RandomGen.SetSeed(14);
            var random = new Random(8);
            var layer = new Conv2DLayer(new ImageShape(2, 6, 5), 2, 3, ActivationType.TANH, stride, padding);
            layer.AddLayer(ActivationType.LINEAR, 2);
            var input = RandomImage(random, layer.NumberOfInputs);

            var error = TestHelpers.MaxGradientError(layer, LossType.MSE, input, new double[] { 0.5, -1.0 });

            Assert.True(error < MaxRelativeError, $"max relative error {error:E2}");
        }

        // A convolution as the output layer (a fully convolutional classifier) gets the fused
        // output gradient dL/dz = a - y, which skips its activation derivative
        [Theory]
        [InlineData(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY)]
        [InlineData(ActivationType.SIGMOID, LossType.BINARY_CROSS_ENTROPY)]
        [InlineData(ActivationType.LINEAR, LossType.MSE)]
        public void ConvolutionAsTheOutputLayerFollowsTheCostGradient(ActivationType activation, LossType lossType)
        {
            const double learningRate = 0.1;
            RandomGen.SetSeed(18);
            var random = new Random(12);
            // (1x3x3) -> two 3x3 kernels -> (2x1x1): one value per class
            var network = new NN(new Conv2DLayer(new ImageShape(1, 3, 3), 2, 3, activation), lossType, OptimizerType.SGD, learningRate);
            var samples = Enumerable.Range(0, 3)
                .Select(i => (RandomImage(random, 9), i % 2 == 0 ? new double[] { 1, 0 } : new double[] { 0, 1 }))
                .ToList();

            TestHelpers.AssertTrainStepFollowsTheCostGradient(network, lossType, samples, learningRate);
        }

        // The weight and bias gradients, summed over a batch of three images, against the
        // finite difference of the mean cost
        [Theory]
        [InlineData(ActivationType.TANH)]
        [InlineData(ActivationType.LEAKY_RELU)]
        [InlineData(ActivationType.GELU)]
        public void TrainStepFollowsTheCostGradient(ActivationType activation)
        {
            const double learningRate = 0.1;
            RandomGen.SetSeed(15);
            var random = new Random(9);
            var layer = new Conv2DLayer(new ImageShape(2, 4, 4), 3, 3, activation, padding: 1)
                .AddLayer(new MaxPool2DLayer(new ImageShape(3, 4, 4), 2))
                .AddLayer(ActivationType.LINEAR, 2);
            var network = new NN(layer, LossType.MSE, OptimizerType.SGD, learningRate);
            var samples = Enumerable.Range(0, 3)
                .Select(_ => (RandomImage(random, layer.NumberOfInputs), new double[] { random.NextDouble(), random.NextDouble() }))
                .ToList();

            TestHelpers.AssertTrainStepFollowsTheCostGradient(network, LossType.MSE, samples, learningRate);
        }
    }
}
