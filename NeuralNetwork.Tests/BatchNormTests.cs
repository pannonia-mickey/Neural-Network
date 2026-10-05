using System.Text.Json.Nodes;
using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class BatchNormTests
    {
        const double EPSILON = 1e-5;

        static double[][] RandomBatch(Random random, int count, int size, double scale = 2.0, double offset = 0.5)
        {
            return Enumerable.Range(0, count)
                .Select(_ => Enumerable.Range(0, size).Select(__ => offset + scale * (random.NextDouble() * 2.0 - 1.0)).ToArray())
                .ToArray();
        }

        static Matrix Batch(double[][] columns)
        {
            return Matrix.FromColumns(columns[0].Length, columns.Length, j => columns[j]);
        }

        // A non-trivial scale and shift, so that the test notices a mixed-up feature or a
        // missing gamma / beta
        static BatchNormLayer WithRandomScaleAndShift(BatchNormLayer layer, int seed)
        {
            var random = new Random(seed);
            for (int c = 0; c < layer.Weights.Rows; c++)
            {
                layer.Weights[c, 0] = 0.5 + random.NextDouble();
                layer.Bias[c, 0] = random.NextDouble() - 0.5;
            }
            return layer;
        }

        static double[] ScaleOf(BatchNormLayer layer) => layer.Weights.ConvertToArray();
        static double[] ShiftOf(BatchNormLayer layer) => layer.Bias.ConvertToArray();

        static (double mean, double variance) Statistics(double[][] inputs, int channel, int positions)
        {
            var values = inputs.SelectMany(sample => sample.Skip(channel * positions).Take(positions)).ToList();
            double mean = values.Average();
            return (mean, values.Average(v => (v - mean) * (v - mean)));
        }

        // Reference implementation: a feature (channel) is normalized over the samples and
        // the positions, with the batch statistics or the given running ones
        static double[][] NaiveNormalize(double[][] inputs, int channels, int positions, double[] gamma, double[] beta,
                                         double[] runningMean = null, double[] runningVariance = null)
        {
            var outputs = inputs.Select(_ => new double[channels * positions]).ToArray();
            for (int c = 0; c < channels; c++)
            {
                var (mean, variance) = runningMean != null ? (runningMean[c], runningVariance[c]) : Statistics(inputs, c, positions);
                for (int j = 0; j < inputs.Length; j++)
                {
                    for (int p = 0; p < positions; p++)
                    {
                        int i = c * positions + p;
                        outputs[j][i] = gamma[c] * (inputs[j][i] - mean) / Math.Sqrt(variance + EPSILON) + beta[c];
                    }
                }
            }
            return outputs;
        }

        // Reference backward pass with the batch statistics for a linear activation, written
        // with the means of the formula in the class comment
        static double[][] NaiveBackward(double[][] inputs, double[][] dy, int channels, int positions, double[] gamma)
        {
            var dx = inputs.Select(_ => new double[channels * positions]).ToArray();
            for (int c = 0; c < channels; c++)
            {
                var (mean, variance) = Statistics(inputs, c, positions);
                double inverse = 1.0 / Math.Sqrt(variance + EPSILON);
                double n = inputs.Length * positions;
                double sumD = 0.0, sumDX = 0.0;
                for (int j = 0; j < inputs.Length; j++)
                {
                    for (int p = 0; p < positions; p++)
                    {
                        int i = c * positions + p;
                        sumD += dy[j][i];
                        sumDX += dy[j][i] * (inputs[j][i] - mean) * inverse;
                    }
                }
                for (int j = 0; j < inputs.Length; j++)
                {
                    for (int p = 0; p < positions; p++)
                    {
                        int i = c * positions + p;
                        double xhat = (inputs[j][i] - mean) * inverse;
                        dx[j][i] = gamma[c] * inverse * (dy[j][i] - sumD / n - xhat * sumDX / n);
                    }
                }
            }
            return dx;
        }

        static void AssertClose(double[][] expected, Matrix actual, double tolerance)
        {
            for (int j = 0; j < expected.Length; j++)
            {
                var column = actual.Column(j);
                for (int i = 0; i < expected[j].Length; i++)
                {
                    Assert.True(Math.Abs(expected[j][i] - column[i]) <= tolerance,
                        $"sample {j}, value {i}: expected {expected[j][i]}, got {column[i]}");
                }
            }
        }

        // Construction

        [Fact]
        public void StartsAsTheIdentity()
        {
            var layer = new BatchNormLayer(3, ActivationType.LINEAR);

            Assert.Equal(new double[] { 1, 1, 1 }, ScaleOf(layer));
            Assert.Equal(new double[] { 0, 0, 0 }, ShiftOf(layer));
            Assert.Equal(new double[] { 0, 0, 0 }, layer.RunningMean);
            Assert.Equal(new double[] { 1, 1, 1 }, layer.RunningVariance);
            Assert.Equal(3, layer.NumberOfInputs);
            Assert.Equal(3, layer.NumberOfOutputs);
            Assert.False(layer.IsImage);
        }

        [Fact]
        public void ImageFormKeepsTheShape()
        {
            var layer = new BatchNormLayer(new ImageShape(2, 3, 4), ActivationType.RELU);

            Assert.True(layer.IsImage);
            Assert.Equal(24, layer.NumberOfInputs);
            Assert.Equal(24, layer.NumberOfOutputs);
            // One scale and shift per channel
            Assert.Equal(2, layer.Weights.Rows);
            Assert.Equal(2 + 2, layer.ParameterCount);
        }

        [Fact]
        public void InvalidArgumentsThrow()
        {
            Assert.ThrowsAny<ArgumentException>(() => new BatchNormLayer(0, ActivationType.RELU));
            Assert.ThrowsAny<ArgumentException>(() => new BatchNormLayer(-2, ActivationType.RELU));
            Assert.ThrowsAny<ArgumentException>(() => new BatchNormLayer(new ImageShape(2, 0, 3), ActivationType.RELU));

            var layer = new BatchNormLayer(3, ActivationType.LINEAR);
            Assert.Throws<ArgumentException>(() => layer.Forward(Matrix.Create(4, 2)));
            Assert.Throws<InvalidOperationException>(() => layer.Backpropagate(Matrix.Create(3, 2)));
        }

        [Fact]
        public void ChainChecksTheImageShapeOfTheImageForm()
        {
            var conv = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.LINEAR); // 2 x 2 x 2 = 8

            Assert.Throws<ArgumentException>(() => conv.AddLayer(new BatchNormLayer(new ImageShape(1, 4, 2), ActivationType.RELU)));
            Assert.Throws<ArgumentException>(() => conv.AddLayer(new BatchNormLayer(9, ActivationType.RELU)));

            var chain = conv.AddLayer(new BatchNormLayer(new ImageShape(2, 2, 2), ActivationType.RELU));
            Assert.Same(conv, chain);
            // The vector form fits anything of its size, and so does an image form after it
            var vector = new DenseLayer(4, ActivationType.RELU, 8).AddLayer(new BatchNormLayer(new ImageShape(2, 2, 2), ActivationType.RELU));
            Assert.Equal(8, vector.NetworkOutputs);
        }

        // Training mode

        [Fact]
        public void TrainingForwardMatchesTheNaiveVectorNormalization()
        {
            var random = new Random(1);
            var layer = WithRandomScaleAndShift(new BatchNormLayer(4, ActivationType.LINEAR), 2);
            var inputs = RandomBatch(random, 7, 4);

            var outputs = layer.Forward(Batch(inputs), 0.0, training: true);

            AssertClose(NaiveNormalize(inputs, 4, 1, ScaleOf(layer), ShiftOf(layer)), outputs, 1e-12);
        }

        [Fact]
        public void TrainingForwardMatchesTheNaiveImageNormalization()
        {
            var random = new Random(3);
            var shape = new ImageShape(3, 2, 4);
            var layer = WithRandomScaleAndShift(new BatchNormLayer(shape, ActivationType.LINEAR), 4);
            var inputs = RandomBatch(random, 5, shape.Size);

            var outputs = layer.Forward(Batch(inputs), 0.0, training: true);

            AssertClose(NaiveNormalize(inputs, 3, 8, ScaleOf(layer), ShiftOf(layer)), outputs, 1e-12);
        }

        // With gamma = 1 and beta = 0 every feature has mean 0 and variance 1 over the batch
        [Fact]
        public void TrainingOutputHasZeroMeanAndUnitVariancePerFeature()
        {
            var random = new Random(5);
            var layer = new BatchNormLayer(3, ActivationType.LINEAR);
            var inputs = RandomBatch(random, 20, 3, scale: 5.0, offset: 10.0);

            var outputs = layer.Forward(Batch(inputs), 0.0, training: true);

            var columns = Enumerable.Range(0, 20).Select(outputs.Column).ToArray();
            for (int f = 0; f < 3; f++)
            {
                var (mean, variance) = Statistics(columns, f, 1);
                Assert.Equal(0.0, mean, 1e-9);
                Assert.Equal(1.0, variance, 1e-4);
            }
        }

        // The statistics of an image channel include all of its pixels, not only the samples
        [Fact]
        public void ImageChannelsAreNormalizedOverAllPixels()
        {
            var random = new Random(6);
            var shape = new ImageShape(2, 3, 3);
            var layer = new BatchNormLayer(shape, ActivationType.LINEAR);
            // Channel 1 is far from channel 0, and a single sample has all the spread
            var inputs = RandomBatch(random, 1, shape.Size, scale: 3.0, offset: 0.0);
            for (int i = 9; i < 18; i++)
            {
                inputs[0][i] += 100.0;
            }

            var outputs = layer.Forward(Batch(inputs), 0.0, training: true).Column(0);

            foreach (var channel in new[] { outputs.Take(9), outputs.Skip(9) })
            {
                Assert.Equal(0.0, channel.Average(), 1e-9);
                Assert.Equal(1.0, channel.Average(v => v * v), 1e-4);
            }
        }

        // One value per feature has no batch statistics (variance 0): the pass must behave
        // like inference, and must not drag the running statistics towards the single sample
        [Fact]
        public void TrainingPassOfOneSampleUsesTheRunningStatistics()
        {
            var layer = WithRandomScaleAndShift(new BatchNormLayer(3, ActivationType.LINEAR), 7);
            layer.RunningMean[0] = 1.0; layer.RunningMean[1] = -2.0; layer.RunningMean[2] = 0.5;
            layer.RunningVariance[0] = 4.0; layer.RunningVariance[1] = 0.25; layer.RunningVariance[2] = 9.0;
            var input = new double[] { 5, -2, 9 };
            var error = new double[] { 1, 2, 3 };
            var meanBefore = (double[])layer.RunningMean.Clone();
            var varianceBefore = (double[])layer.RunningVariance.Clone();

            var outputs = layer.Forward(Matrix.ConvertToMatrix(input), 0.0, training: true);
            var inputError = layer.Backpropagate(Matrix.ConvertToMatrix(error));

            var expected = NaiveNormalize(new[] { input }, 3, 1, ScaleOf(layer), ShiftOf(layer), meanBefore, varianceBefore)[0];
            Assert.Equal(expected, outputs.ConvertToArray());
            Assert.Equal(meanBefore, layer.RunningMean);
            Assert.Equal(varianceBefore, layer.RunningVariance);
            // The statistics are constants, so dL/dx = gamma * inv * d
            for (int f = 0; f < 3; f++)
            {
                Assert.Equal(ScaleOf(layer)[f] * error[f] / Math.Sqrt(varianceBefore[f] + EPSILON), inputError.Column(0)[f], 1e-12);
            }
        }

        // An image has many values per feature even for one sample: batch statistics apply
        [Fact]
        public void TrainingPassOfOneImageUsesItsOwnStatistics()
        {
            var random = new Random(37);
            var shape = new ImageShape(2, 3, 3);
            var layer = new BatchNormLayer(shape, ActivationType.LINEAR);
            var inputs = RandomBatch(random, 1, shape.Size);

            var outputs = layer.Forward(Batch(inputs), 0.0, training: true);

            AssertClose(NaiveNormalize(inputs, 2, 9, new double[] { 1, 1 }, new double[] { 0, 0 }), outputs, 1e-12);
            Assert.NotEqual(new double[] { 0, 0 }, layer.RunningMean);
        }

        // The last mini-batch of an epoch has one sample when the batch size leaves a remainder
        // of one. It must not touch the running statistics (the first layer sees the raw data,
        // so the expected statistics are those of the other ten samples, whichever was left over).
        [Fact]
        public void OneSampleTailMiniBatchDoesNotChangeTheRunningStatistics()
        {
            RandomGen.SetSeed(63);
            var random = new Random(38);
            var data = RandomBatch(random, 11, 1, scale: 10.0).Select(x => (x, new double[] { 1.0 })).ToList();
            var network = new NN(new BatchNormLayer(1, ActivationType.LINEAR).AddLayer(ActivationType.LINEAR, 1),
                                 LossType.MSE, OptimizerType.SGD);
            var norm = (BatchNormLayer)network.FirstLayer;

            network.Train(data, 1, batchSize: 10);

            var candidates = Enumerable.Range(0, 11).Select(tail =>
            {
                var (mean, variance) = Statistics(data.Where((_, i) => i != tail).Select(d => d.x).ToArray(), 0, 1);
                return (mean: 0.1 * mean, variance: 0.9 + 0.1 * variance);
            });
            Assert.Contains(candidates, c => Math.Abs(c.mean - norm.RunningMean[0]) < 1e-9 && Math.Abs(c.variance - norm.RunningVariance[0]) < 1e-9);
        }

        // The same holds for the low-level API with a single sample
        [Fact]
        public void ForwardTrainingOfOneSampleKeepsTheRunningStatistics()
        {
            var network = new NN(new BatchNormLayer(2, ActivationType.LINEAR).AddLayer(ActivationType.LINEAR, 1),
                                 LossType.MSE, OptimizerType.SGD);
            var norm = (BatchNormLayer)network.FirstLayer;

            network.ForwardTraining(new List<double[]> { new double[] { 7, -3 } });

            Assert.Equal(new double[] { 0, 0 }, norm.RunningMean);
            Assert.Equal(new double[] { 1, 1 }, norm.RunningVariance);
        }

        // Running statistics

        [Fact]
        public void TrainingUpdatesTheRunningStatistics()
        {
            var random = new Random(8);
            var layer = new BatchNormLayer(2, ActivationType.LINEAR);
            var first = RandomBatch(random, 6, 2);
            var second = RandomBatch(random, 6, 2, offset: -3.0);

            layer.Forward(Batch(first), 0.0, training: true);
            layer.Forward(Batch(second), 0.0, training: true);

            for (int f = 0; f < 2; f++)
            {
                var (m1, v1) = Statistics(first, f, 1);
                var (m2, v2) = Statistics(second, f, 1);
                Assert.Equal(0.9 * (0.9 * 0.0 + 0.1 * m1) + 0.1 * m2, layer.RunningMean[f], 1e-12);
                Assert.Equal(0.9 * (0.9 * 1.0 + 0.1 * v1) + 0.1 * v2, layer.RunningVariance[f], 1e-12);
            }
        }

        [Fact]
        public void ImageStatisticsAreRunningAveragesPerChannel()
        {
            var random = new Random(9);
            var shape = new ImageShape(2, 2, 3);
            var layer = new BatchNormLayer(shape, ActivationType.LINEAR);
            var inputs = RandomBatch(random, 4, shape.Size);

            layer.Forward(Batch(inputs), 0.0, training: true);

            for (int c = 0; c < 2; c++)
            {
                var (mean, variance) = Statistics(inputs, c, 6);
                Assert.Equal(0.1 * mean, layer.RunningMean[c], 1e-12);
                Assert.Equal(0.9 + 0.1 * variance, layer.RunningVariance[c], 1e-12);
            }
        }

        // Inference

        [Fact]
        public void InferenceUsesTheRunningStatistics()
        {
            var random = new Random(10);
            var layer = WithRandomScaleAndShift(new BatchNormLayer(3, ActivationType.LINEAR), 11);
            layer.RunningMean[0] = 1.5; layer.RunningMean[1] = -2.0; layer.RunningMean[2] = 0.25;
            layer.RunningVariance[0] = 4.0; layer.RunningVariance[1] = 0.5; layer.RunningVariance[2] = 9.0;
            var inputs = RandomBatch(random, 5, 3);
            var meanBefore = (double[])layer.RunningMean.Clone();

            var outputs = layer.Forward(Batch(inputs));

            AssertClose(NaiveNormalize(inputs, 3, 1, ScaleOf(layer), ShiftOf(layer), layer.RunningMean, layer.RunningVariance), outputs, 1e-12);
            // Inference leaves the statistics alone
            Assert.Equal(meanBefore, layer.RunningMean);
        }

        // A sample's inference output must not depend on the others in the batch
        [Fact]
        public void InferenceOutputOfASampleIsIndependentOfTheBatch()
        {
            var random = new Random(12);
            var layer = WithRandomScaleAndShift(new BatchNormLayer(new ImageShape(2, 2, 2), ActivationType.TANH), 13);
            layer.Forward(Batch(RandomBatch(random, 8, 8)), 0.0, training: true); // some statistics
            var inputs = RandomBatch(random, 4, 8);

            var together = layer.Forward(Batch(inputs));

            for (int j = 0; j < inputs.Length; j++)
            {
                Assert.Equal(layer.Forward(Matrix.ConvertToMatrix(inputs[j])).ConvertToArray(), together.Column(j));
            }
        }

        // A layer that has not been trained passes its input through in inference (up to epsilon)
        [Fact]
        public void UntrainedInferenceIsAlmostTheIdentity()
        {
            var layer = new BatchNormLayer(2, ActivationType.LINEAR);

            var outputs = layer.Forward(Matrix.ConvertToMatrix(new double[] { 3.0, -4.0 })).ConvertToArray();

            Assert.Equal(3.0, outputs[0], 1e-4);
            Assert.Equal(-4.0, outputs[1], 1e-4);
        }

        // Gradients

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void InputGradientOfTheVectorFormMatchesFiniteDifference(bool training)
        {
            RandomGen.SetSeed(51);
            var random = new Random(14);
            var layer = WithRandomScaleAndShift(new BatchNormLayer(4, ActivationType.TANH), 15);
            layer.RunningMean[1] = 0.3; layer.RunningVariance[2] = 2.5;
            var inputs = RandomBatch(random, 5, 4);
            var targets = RandomBatch(random, 5, 4, scale: 0.5, offset: 0.0);

            var error = TestHelpers.MaxBatchGradientError(layer, LossType.MSE, inputs, targets, training);

            Assert.True(error < 1e-6, $"max relative error {error:E2}");
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void InputGradientOfTheImageFormMatchesFiniteDifference(bool training)
        {
            RandomGen.SetSeed(52);
            var random = new Random(16);
            var shape = new ImageShape(2, 2, 3);
            var layer = WithRandomScaleAndShift(new BatchNormLayer(shape, ActivationType.TANH), 17);
            layer.RunningMean[0] = -0.4; layer.RunningVariance[1] = 3.0;
            var inputs = RandomBatch(random, 3, shape.Size);
            var targets = RandomBatch(random, 3, shape.Size, scale: 0.5, offset: 0.0);

            var error = TestHelpers.MaxBatchGradientError(layer, LossType.MSE, inputs, targets, training);

            Assert.True(error < 1e-6, $"max relative error {error:E2}");
        }

        // The fused softmax + cross-entropy gradient arrives as dL/dz, the activation derivative is skipped
        [Fact]
        public void FusedSoftmaxOutputMatchesFiniteDifference()
        {
            RandomGen.SetSeed(53);
            var random = new Random(18);
            var layer = WithRandomScaleAndShift(new BatchNormLayer(3, ActivationType.SOFTMAX), 19);
            var inputs = RandomBatch(random, 6, 3);
            var targets = Enumerable.Range(0, 6).Select(j => Enumerable.Range(0, 3).Select(i => i == j % 3 ? 1.0 : 0.0).ToArray()).ToArray();

            var error = TestHelpers.MaxBatchGradientError(layer, LossType.MULTICLASS_CROSS_ENTROPY, inputs, targets, training: true, fused: true);

            Assert.True(error < 1e-6, $"max relative error {error:E2}");
        }

        [Fact]
        public void DenseNetworkParametersFollowTheCostGradient()
        {
            const double learningRate = 0.1;
            RandomGen.SetSeed(54);
            var random = new Random(20);
            var layer = new DenseLayer(3, ActivationType.TANH, 4)
                .AddLayer(WithRandomScaleAndShift(new BatchNormLayer(4, ActivationType.TANH), 21))
                .AddLayer(ActivationType.LINEAR, 2);
            var network = new NN(layer, LossType.MSE, OptimizerType.SGD, learningRate);
            var samples = RandomBatch(random, 6, 3).Select(x => (x, new double[] { random.NextDouble(), random.NextDouble() })).ToList();

            TestHelpers.AssertTrainStepFollowsTheCostGradient(network, LossType.MSE, samples, learningRate, 1e-4, batchStatistics: true);
        }

        [Fact]
        public void ConvolutionNetworkParametersFollowTheCostGradient()
        {
            const double learningRate = 0.1;
            RandomGen.SetSeed(55);
            var random = new Random(22);
            var layer = new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.LINEAR)
                .AddLayer(WithRandomScaleAndShift(new BatchNormLayer(new ImageShape(2, 2, 2), ActivationType.TANH), 23))
                .AddLayer(new AvgPool2DLayer(new ImageShape(2, 2, 2), 2))
                .AddLayer(new FlattenLayer(new ImageShape(2, 1, 1)))
                .AddLayer(ActivationType.LINEAR, 2);
            var network = new NN(layer, LossType.MSE, OptimizerType.SGD, learningRate);
            var samples = RandomBatch(random, 4, 16).Select(x => (x, new double[] { random.NextDouble(), random.NextDouble() })).ToList();

            TestHelpers.AssertTrainStepFollowsTheCostGradient(network, LossType.MSE, samples, learningRate, 1e-4, batchStatistics: true);
        }

        // Large enough to run in parallel over the channels (see ParallelWork)
        [Fact]
        public void ParallelBatchMatchesTheNaiveImplementation()
        {
            var random = new Random(24);
            var shape = new ImageShape(32, 16, 16);
            const int samples = 64; // 32 * 16 * 16 * 64 = 2^19 values, twice the ParallelWork threshold
            var layer = WithRandomScaleAndShift(new BatchNormLayer(shape, ActivationType.LINEAR), 25);
            var inputs = RandomBatch(random, samples, shape.Size);
            var errors = RandomBatch(random, samples, shape.Size, scale: 1.0, offset: 0.0);

            var outputs = layer.Forward(Batch(inputs), 0.0, training: true);
            var inputErrors = layer.Backpropagate(Batch(errors));

            AssertClose(NaiveNormalize(inputs, 32, 256, ScaleOf(layer), ShiftOf(layer)), outputs, 1e-9);
            AssertClose(NaiveBackward(inputs, errors, 32, 256, ScaleOf(layer)), inputErrors, 1e-9);
        }

        // The cache of an earlier pass stays valid when later passes change the running statistics
        [Fact]
        public void BackwardUsesTheCacheOfItsOwnForwardPass()
        {
            var random = new Random(26);
            var layer = WithRandomScaleAndShift(new BatchNormLayer(3, ActivationType.LINEAR), 27);
            var inputs = RandomBatch(random, 5, 3);
            var errors = RandomBatch(random, 5, 3, scale: 1.0, offset: 0.0);

            layer.Forward(Batch(inputs), 0.0, training: true);
            var expected = layer.Backpropagate(Batch(errors));
            layer.Forward(Batch(inputs), 0.0, training: true);
            var cache = layer.CaptureForwardCache();
            layer.Forward(Batch(RandomBatch(random, 5, 3, scale: 9.0, offset: 7.0)), 0.0, training: true);
            layer.RestoreForwardCache(cache);
            var restored = layer.Backpropagate(Batch(errors));

            AssertClose(Enumerable.Range(0, 5).Select(expected.Column).ToArray(), restored, 1e-12);
        }

        // Network level

        static NN CreateNetwork(OptimizerType optimizer = OptimizerType.SGD, double? learningRate = null)
        {
            return new NN(
                new DenseLayer(3, ActivationType.TANH, 4)
                    .AddLayer(new BatchNormLayer(4, ActivationType.RELU))
                    .AddLayer(ActivationType.LINEAR, 2),
                LossType.MSE, optimizer, learningRate);
        }

        [Fact]
        public void TrainingUpdatesTheRunningStatisticsAndPredictionsUseThem()
        {
            RandomGen.SetSeed(56);
            var random = new Random(28);
            var network = CreateNetwork(OptimizerType.ADAM, 0.01);
            var data = RandomBatch(random, 30, 3).Select(x => (x, new double[] { 1, -1 })).ToList();
            var norm = (BatchNormLayer)network.FirstLayer.Next;

            network.Train(data, 20, batchSize: 10);

            Assert.NotEqual(new double[] { 0, 0, 0, 0 }, norm.RunningMean);
            Assert.All(norm.RunningMean.Concat(norm.RunningVariance), v => Assert.True(double.IsFinite(v)));
            // Forward is inference: the same input gives the same output, whatever else ran
            var input = data[0].x;
            Assert.Equal(network.Forward(input), network.Forward(input));
        }

        // The statistics of a mini-batch are those of its chunks of about equal size:
        // 65 samples are 33 + 32, not 64 + 1 (a chunk of one sample has no statistics)
        [Fact]
        public void LargeBatchesAreSplitIntoEqualChunks()
        {
            var random = new Random(29);
            var network = new NN(new BatchNormLayer(1, ActivationType.LINEAR).AddLayer(ActivationType.LINEAR, 1),
                                 LossType.MSE, OptimizerType.SGD);
            var inputs = RandomBatch(random, 65, 1, scale: 3.0);
            var norm = (BatchNormLayer)network.FirstLayer;

            network.ForwardTraining(inputs);

            var (m1, v1) = Statistics(inputs.Take(33).ToArray(), 0, 1);
            var (m2, v2) = Statistics(inputs.Skip(33).ToArray(), 0, 1);
            Assert.Equal(0.9 * 0.1 * m1 + 0.1 * m2, norm.RunningMean[0], 1e-12);
            Assert.Equal(0.9 * (0.9 + 0.1 * v1) + 0.1 * v2, norm.RunningVariance[0], 1e-12);
        }

        // More samples than one chunk: the chunks' caches are restored for the backward pass
        [Fact]
        public void LowLevelApiMatchesTrainOnGradientsAcrossChunks()
        {
            RandomGen.SetSeed(57);
            var random = new Random(30);
            var stepwise = CreateNetwork();
            var combined = stepwise.Clone();
            var inputs = RandomBatch(random, 150, 3).ToList();
            var gradients = inputs.Select(_ => new double[] { random.NextDouble() - 0.5, random.NextDouble() - 0.5 }).ToList();

            stepwise.ForwardTraining(inputs);
            stepwise.Backpropagate(gradients);
            stepwise.ApplyGradients();
            combined.TrainOnGradients(inputs.Zip(gradients, (i, g) => (i, g)).ToList());

            var a = stepwise.GetWeightsFlattened();
            var b = combined.GetWeightsFlattened();
            for (int i = 0; i < a.Length; i++)
            {
                Assert.Equal(a[i], b[i], 1e-12);
            }
            var normA = (BatchNormLayer)stepwise.FirstLayer.Next;
            var normB = (BatchNormLayer)combined.FirstLayer.Next;
            Assert.Equal(normA.RunningMean, normB.RunningMean);
            Assert.Equal(normA.RunningVariance, normB.RunningVariance);
        }

        [Fact]
        public void FlattenedWeightsHoldOnlyTheScaleAndTheShift()
        {
            var network = CreateNetwork();

            // dense 4 * 3 + 4, batch norm 4 + 4, dense 2 * 4 + 2; the statistics are not parameters
            Assert.Equal(16 + 8 + 10, network.GetWeightsFlattened().Length);
        }

        [Fact]
        public void CloneCarriesTheStatisticsAndIsIndependent()
        {
            RandomGen.SetSeed(58);
            var random = new Random(31);
            var network = CreateNetwork();
            var data = RandomBatch(random, 12, 3).Select(x => (x, new double[] { 1, -1 })).ToList();
            network.Train(data, 5);

            var clone = network.Clone();

            Assert.Equal(network.Forward(data[0].x), clone.Forward(data[0].x));
            var original = (BatchNormLayer)network.FirstLayer.Next;
            var copy = (BatchNormLayer)clone.FirstLayer.Next;
            Assert.Equal(original.RunningMean, copy.RunningMean);
            Assert.NotSame(original.RunningMean, copy.RunningMean);

            clone.Train(data, 5);

            Assert.NotEqual(original.RunningMean, copy.RunningMean);
        }

        // The target network must infer like the source, so the statistics are averaged too
        [Fact]
        public void SoftUpdateAveragesTheStatistics()
        {
            RandomGen.SetSeed(59);
            var random = new Random(32);
            var source = CreateNetwork();
            var target = CreateNetwork();
            var data = RandomBatch(random, 12, 3).Select(x => (x, new double[] { 1, -1 })).ToList();
            source.Train(data, 5);
            var sourceNorm = (BatchNormLayer)source.FirstLayer.Next;
            var targetNorm = (BatchNormLayer)target.FirstLayer.Next;
            var meanBefore = (double[])targetNorm.RunningMean.Clone();
            var varianceBefore = (double[])targetNorm.RunningVariance.Clone();

            target.SoftUpdateFrom(source, 0.25);

            for (int f = 0; f < 4; f++)
            {
                Assert.Equal(0.25 * sourceNorm.RunningMean[f] + 0.75 * meanBefore[f], targetNorm.RunningMean[f], 1e-12);
                Assert.Equal(0.25 * sourceNorm.RunningVariance[f] + 0.75 * varianceBefore[f], targetNorm.RunningVariance[f], 1e-12);
            }

            target.SoftUpdateFrom(source, 1.0);

            Assert.Equal(source.Forward(data[0].x), target.Forward(data[0].x));
        }

        [Fact]
        public void SoftUpdateRejectsADifferentBatchNormLayer()
        {
            var target = CreateNetwork();
            var otherActivation = new NN(
                new DenseLayer(3, ActivationType.TANH, 4).AddLayer(new BatchNormLayer(4, ActivationType.TANH)).AddLayer(ActivationType.LINEAR, 2),
                LossType.MSE, OptimizerType.SGD);
            var imageForm = new NN(
                new DenseLayer(3, ActivationType.TANH, 4).AddLayer(new BatchNormLayer(new ImageShape(4, 1, 1), ActivationType.RELU)).AddLayer(ActivationType.LINEAR, 2),
                LossType.MSE, OptimizerType.SGD);

            Assert.Throws<ArgumentException>(() => target.SoftUpdateFrom(otherActivation, 0.5));
            Assert.Throws<ArgumentException>(() => target.SoftUpdateFrom(imageForm, 0.5));
        }

        [Fact]
        public void TrainsWithDropoutAndGradientClipping()
        {
            RandomGen.SetSeed(60);
            var random = new Random(33);
            var network = CreateNetwork(OptimizerType.ADAM, 0.01);
            var data = RandomBatch(random, 20, 3).Select(x => (x, new double[] { 1, -1 })).ToList();

            double cost = network.Train(data, 5, dropout: 0.3, batchSize: 8, gradientClipValue: 1.0);

            Assert.True(double.IsFinite(cost));
            Assert.All(network.GetWeightsFlattened(), w => Assert.True(double.IsFinite(w)));
        }

        [Fact]
        public void LearnsToTellBarsApart()
        {
            RandomGen.SetSeed(61);
            var network = new NN(
                new Conv2DLayer(new ImageShape(1, 6, 6), 4, 3, ActivationType.LINEAR)
                    .AddLayer(new BatchNormLayer(new ImageShape(4, 4, 4), ActivationType.RELU))
                    .AddLayer(new AvgPool2DLayer(new ImageShape(4, 4, 4), 2))
                    .AddLayer(new FlattenLayer(new ImageShape(4, 2, 2)))
                    .AddLayer(ActivationType.SOFTMAX, 2),
                LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.ADAM, 0.01);
            var training = ConvNetworkTests.BarImages(80, 1);
            var test = ConvNetworkTests.BarImages(40, 2);

            network.Train(training, 60, batchSize: 16);

            // Evaluated with the running statistics, like any prediction
            int correct = test.Count(d =>
            {
                var output = network.Forward(d.input);
                return Array.IndexOf(output, output.Max()) == Array.IndexOf(d.target, d.target.Max());
            });
            Assert.True(correct >= 36, $"{correct} of {test.Count} correct");
        }

        // Serialization

        // (1x4x4) -> convolution -> (2x2x2) -> batch norm -> pooling -> (2x1x1) -> flatten -> dense,
        // with a batch norm of a vector in front of the output layer
        static NN CreateImageNetwork()
        {
            return new NN(
                new Conv2DLayer(new ImageShape(1, 4, 4), 2, 3, ActivationType.LINEAR)
                    .AddLayer(new BatchNormLayer(new ImageShape(2, 2, 2), ActivationType.RELU))
                    .AddLayer(new AvgPool2DLayer(new ImageShape(2, 2, 2), 2))
                    .AddLayer(new FlattenLayer(new ImageShape(2, 1, 1)))
                    .AddLayer(ActivationType.TANH, 3)
                    .AddLayer(new BatchNormLayer(3, ActivationType.LINEAR))
                    .AddLayer(ActivationType.LINEAR, 2),
                LossType.MSE, OptimizerType.ADAM, 0.02);
        }

        static NN TrainedImageNetwork()
        {
            RandomGen.SetSeed(62);
            var random = new Random(34);
            var network = CreateImageNetwork();
            network.Train(RandomBatch(random, 16, 16).Select(x => (x, new double[] { 1, -1 })).ToList(), 4, batchSize: 8);
            return network;
        }

        [Fact]
        public void JsonRoundTripKeepsTheLayersAndTheOutputs()
        {
            var original = TrainedImageNetwork();
            var random = new Random(35);
            var inputs = RandomBatch(random, 4, 16);

            var json = original.ToJson();
            var loaded = NN.FromJson(json);

            Assert.Contains("\"FormatVersion\": 1", json);
            foreach (var type in new[] { "BATCHNORM", "AVGPOOL2D", "FLATTEN" })
            {
                Assert.Contains($"\"{type}\"", json);
            }
            Assert.True(TestHelpers.SameOutputs(inputs.Select(original.Forward).ToArray(), inputs.Select(loaded.Forward).ToArray()));

            var imageNorm = Assert.IsType<BatchNormLayer>(loaded.FirstLayer.Next);
            var originalNorm = (BatchNormLayer)original.FirstLayer.Next;
            Assert.True(imageNorm.IsImage);
            Assert.Equal(new ImageShape(2, 2, 2), imageNorm.InputShape);
            Assert.Equal(originalNorm.RunningMean, imageNorm.RunningMean);
            Assert.Equal(originalNorm.RunningVariance, imageNorm.RunningVariance);
            Assert.NotEqual(new double[] { 0, 0 }, imageNorm.RunningMean);
            var avg = Assert.IsType<AvgPool2DLayer>(imageNorm.Next);
            var flatten = Assert.IsType<FlattenLayer>(avg.Next);
            Assert.Equal(new ImageShape(2, 1, 1), flatten.InputShape);
            var vectorNorm = Assert.IsType<BatchNormLayer>(flatten.Next.Next);
            Assert.False(vectorNorm.IsImage);
            Assert.Equal(3, vectorNorm.NumberOfInputs);
        }

        [Fact]
        public void LoadedNetworkContinuesTraining()
        {
            var original = TrainedImageNetwork();
            var loaded = NN.FromJson(original.ToJson());
            var random = new Random(36);
            var data = RandomBatch(random, 8, 16).Select(x => (x, new double[] { 1, -1 })).ToList();

            original.ResetOptimizer(); // the optimizer state is not saved
            original.Train(data, 5);
            loaded.Train(data, 5);

            Assert.True(TestHelpers.SameOutputs(data.Select(d => original.Forward(d.x)).ToArray(), data.Select(d => loaded.Forward(d.x)).ToArray()));
        }

        [Fact]
        public void BatchNormOfAVectorHasNoImageShapeInTheJson()
        {
            var model = JsonNode.Parse(CreateNetwork().ToJson()).AsObject();

            var layer = model["Layers"][1].AsObject();
            Assert.Equal("BATCHNORM", layer["Type"].GetValue<string>());
            Assert.False(layer.ContainsKey("Channels"));
            Assert.Equal(4, layer["RunningMean"].AsArray().Count);
            Assert.Equal(4, model["Layers"][1]["Weights"].AsArray().Count);
        }

        public static IEnumerable<object[]> InvalidModels()
        {
            static object[] Case(string name, Action<JsonObject> change) => new object[] { name, change };

            // Layers: 0 convolution, 1 batch norm (image), 2 average pooling, 3 flatten, 4 dense, 5 batch norm (vector), 6 dense
            yield return Case("missing running mean", m => m["Layers"][1].AsObject().Remove("RunningMean"));
            yield return Case("missing running variance", m => m["Layers"][5].AsObject().Remove("RunningVariance"));
            yield return Case("running mean of the wrong length", m => m["Layers"][1]["RunningMean"].AsArray().RemoveAt(0));
            yield return Case("running variance of the wrong length", m => m["Layers"][5]["RunningVariance"].AsArray().Add(1.0));
            yield return Case("negative running variance", m => m["Layers"][1]["RunningVariance"][0] = -0.5);
            // The JSON allows named floating point literals, as strings
            yield return Case("NaN running variance", m => m["Layers"][1]["RunningVariance"][0] = "NaN");
            yield return Case("infinite running variance", m => m["Layers"][5]["RunningVariance"][0] = "Infinity");
            yield return Case("NaN running mean", m => m["Layers"][1]["RunningMean"][0] = "NaN");
            yield return Case("infinite running mean", m => m["Layers"][5]["RunningMean"][0] = "-Infinity");
            yield return Case("missing batch norm activation", m => m["Layers"][1].AsObject().Remove("Activation"));
            yield return Case("partial image shape", m => m["Layers"][1].AsObject().Remove("Height"));
            yield return Case("channels do not fit the scale", m => m["Layers"][1]["Channels"] = 4);
            yield return Case("batch norm shape does not fit the convolution", m => m["Layers"][1]["Height"] = 1);
            yield return Case("two scale values per feature", m =>
            {
                foreach (var row in m["Layers"][5]["Weights"].AsArray())
                {
                    row.AsArray().Add(1.0);
                }
            });
            yield return Case("missing pool size", m => m["Layers"][2].AsObject().Remove("PoolSize"));
            yield return Case("pool window larger than the image", m => m["Layers"][2]["PoolSize"] = 5);
            yield return Case("missing flatten height", m => m["Layers"][3].AsObject().Remove("Height"));
            yield return Case("flatten shape does not fit the pooling", m => m["Layers"][3]["Channels"] = 1);
        }

        [Theory]
        [MemberData(nameof(InvalidModels))]
        public void InvalidModelThrows(string name, Action<JsonObject> change)
        {
            var model = JsonNode.Parse(TrainedImageNetwork().ToJson()).AsObject();
            change(model);

            var exception = Assert.Throws<InvalidDataException>(() => NN.FromJson(model.ToJsonString()));
            Assert.False(string.IsNullOrEmpty(exception.Message), name);
        }
    }
}
