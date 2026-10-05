using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class ValidationTests
    {
        static readonly List<(double[] input, double[] target)> OneSample = new() { (new double[] { 0, 1 }, new double[] { 1, 0 }) };

        [Fact]
        public void UnknownEnumValuesThrow()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => ActivationFactory.Get((ActivationType)99));
            Assert.Throws<ArgumentOutOfRangeException>(() => LossFunctionFactory.Get((LossType)99));
            Assert.Throws<ArgumentOutOfRangeException>(() => OptimizerFactory.Get((OptimizerType)99, 2, 2));
        }

        [Fact]
        public void NonPositiveLayerSizesThrow()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new DenseLayer(0, ActivationType.RELU, 2));
            Assert.Throws<ArgumentOutOfRangeException>(() => new DenseLayer(2, ActivationType.RELU, -1));
            Assert.Throws<ArgumentOutOfRangeException>(() => new DenseLayer(2, ActivationType.RELU, 2).AddLayer(ActivationType.RELU, 0));
        }

        [Fact]
        public void MatrixSizeMismatchThrows()
        {
            Assert.Throws<ArgumentException>(() => Matrix.Create(2, 1) + Matrix.Create(3, 1));
            Assert.Throws<ArgumentException>(() => Matrix.Create(2, 1) - Matrix.Create(2, 2));
            Assert.Throws<ArgumentException>(() => Matrix.Create(2, 1) * Matrix.Create(1, 2));
            Assert.Throws<ArgumentException>(() => Matrix.Create(2, 1) / Matrix.Create(1, 1));
            Assert.Throws<ArgumentException>(() => Matrix.Dot(Matrix.Create(2, 3), Matrix.Create(2, 1)));
        }

        [Fact]
        public void ForwardChecksTheInput()
        {
            var network = TestHelpers.CreateXorNetwork();

            Assert.Throws<ArgumentException>(() => network.Forward(new double[] { 1, 2, 3 }));
            Assert.Throws<ArgumentNullException>(() => network.Forward(null));
        }

        [Fact]
        public void TrainChecksTheArguments()
        {
            var network = TestHelpers.CreateXorNetwork();

            Assert.Throws<ArgumentNullException>(() => network.Train(null, 1));
            Assert.Throws<ArgumentException>(() => network.Train(new List<(double[], double[])>(), 1));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.Train(OneSample, -1));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.Train(OneSample, 1, batchSize: -1));
        }

        [Fact]
        public void TrainChecksTheSamples()
        {
            var network = TestHelpers.CreateXorNetwork();

            var wrongInput = new List<(double[], double[])> { (new double[] { 1 }, new double[] { 1, 0 }) };
            var wrongTarget = new List<(double[], double[])> { (new double[] { 0, 1 }, new double[] { 1, 0, 0 }) };
            var nullTarget = new List<(double[], double[])> { (new double[] { 0, 1 }, null) };

            Assert.Contains("trainingData[0].input", Assert.Throws<ArgumentException>(() => network.Train(wrongInput, 1)).ParamName);
            Assert.Contains("trainingData[0].target", Assert.Throws<ArgumentException>(() => network.Train(wrongTarget, 1)).ParamName);
            Assert.Throws<ArgumentNullException>(() => network.Train(nullTarget, 1));
        }

        [Fact]
        public void TrainWithZeroEpochsDoesNothing()
        {
            var network = TestHelpers.CreateXorNetwork();
            var before = network.Forward(new double[] { 0, 1 });

            Assert.Equal(0.0, network.Train(OneSample, 0));
            Assert.Equal(before, network.Forward(new double[] { 0, 1 }));
        }

        // A diverged training run returns NaN to the caller instead of failing (a Debug.Assert
        // on the cost used to terminate the test host in Debug builds)
        [Fact]
        public void DivergedTrainingReturnsNaN()
        {
            RandomGen.SetSeed(5);
            var network = new NN(new DenseLayer(1, ActivationType.LINEAR, 1), LossType.MSE, OptimizerType.SGD, 1.0);
            var data = new List<(double[], double[])> { (new double[] { 1e300 }, new double[] { 0 }) };

            Assert.True(double.IsNaN(network.Train(data, 5)));
        }

        // An invalid call must not change the parameters or drop the accumulated gradients
        [Theory]
        [InlineData(0.0, 0.0)]
        [InlineData(-1.0, 0.0)]
        [InlineData(double.NaN, 0.0)]
        [InlineData(double.PositiveInfinity, 0.0)]
        [InlineData(1.0, -1.0)]
        [InlineData(1.0, double.NaN)]
        public void LayerOptimizeRejectsInvalidArguments(double batchSize, double gradientClipValue)
        {
            RandomGen.SetSeed(6);
            var layer = new DenseLayer(2, ActivationType.TANH, 3).AddLayer(ActivationType.LINEAR, 1);
            layer.SetOptimizer(OptimizerType.SGD, 0.1);
            var reference = layer.Clone();
            foreach (var l in new[] { layer, reference })
            {
                l.Forward(Matrix.ConvertToMatrix(new double[] { 0.5, -0.5 }));
                l.Backpropagate(Matrix.ConvertToMatrix(new double[] { 1.0 }));
            }

            Assert.Throws<ArgumentOutOfRangeException>(() => layer.Optimize(batchSize, gradientClipValue));

            // A valid step afterwards gives the same result as on the untouched clone
            layer.Optimize(1.0);
            reference.Optimize(1.0);
            var weights = new List<double>();
            var expected = new List<double>();
            layer.GetWeightsFlattened(weights);
            reference.GetWeightsFlattened(expected);
            Assert.Equal(expected, weights);
        }

        [Fact]
        public void TrainOnGradientsChecksTheWholeBatchFirst()
        {
            var network = TestHelpers.CreateXorNetwork(OptimizerType.SGD);
            var reference = network.Clone();
            var before = network.GetWeightsFlattened();
            var bad = new List<(double[] input, double[] outputGradient)>
            {
                (new double[] { 0, 1 }, new double[] { 0.5, -0.5 }),
                (new double[] { 1, 0 }, new double[] { 0.5, -0.5, 0.1 }),
            };
            var good = new List<(double[] input, double[] outputGradient)> { (new double[] { 1, 1 }, new double[] { -0.3, 0.3 }) };

            Assert.Throws<ArgumentException>(() => network.TrainOnGradients(bad));
            Assert.Equal(before, network.GetWeightsFlattened());

            // No gradients of the first sample may leak into the next update
            network.TrainOnGradients(good);
            reference.TrainOnGradients(good);
            Assert.Equal(reference.GetWeightsFlattened(), network.GetWeightsFlattened());
        }

        [Fact]
        public void InvalidGradientClipValuesThrow()
        {
            var network = TestHelpers.CreateXorNetwork();
            var weighted = new List<(double[] input, double[] target, double weight)> { (new double[] { 0, 1 }, new double[] { 1, 0 }, 1.0) };
            var gradients = new List<(double[] input, double[] outputGradient)> { (new double[] { 0, 1 }, new double[] { 1, 0 }) };

            foreach (var clip in new[] { -1.0, double.NaN })
            {
                Assert.Throws<ArgumentOutOfRangeException>(() => network.Train(OneSample, 1, gradientClipValue: clip));
                Assert.Throws<ArgumentOutOfRangeException>(() => network.TrainWeighted(weighted, 1, gradientClipValue: clip));
                Assert.Throws<ArgumentOutOfRangeException>(() => network.TrainOnGradients(gradients, clip));
            }
        }

        [Theory]
        [InlineData(-1.0)]
        [InlineData(double.NaN)]
        [InlineData(double.PositiveInfinity)]
        public void InvalidSampleWeightsThrow(double weight)
        {
            var network = TestHelpers.CreateXorNetwork();
            var data = new List<(double[] input, double[] target, double weight)> { (new double[] { 0, 1 }, new double[] { 1, 0 }, weight) };

            Assert.Throws<ArgumentException>(() => network.TrainWeighted(data, 1));
        }

        [Fact]
        public void AllZeroSampleWeightsThrow()
        {
            var network = TestHelpers.CreateXorNetwork();
            var data = new List<(double[] input, double[] target, double weight)> { (new double[] { 0, 1 }, new double[] { 1, 0 }, 0.0) };

            Assert.Throws<ArgumentException>(() => network.TrainWeighted(data, 1));
        }

        [Fact]
        public void TrainWeightedDependsOnlyOnTheRelativeWeights()
        {
            var a = TestHelpers.CreateXorNetwork(OptimizerType.SGD);
            var b = a.Clone();
            var c = a.Clone();
            double[] relative = { 1, 2, 3, 4 };

            double costA = a.TrainWeighted(TestHelpers.XorOneHot.Select((s, i) => (s.input, s.target, relative[i])).ToList(), 1);
            double costB = b.TrainWeighted(TestHelpers.XorOneHot.Select((s, i) => (s.input, s.target, relative[i] / 1000.0)).ToList(), 1);
            AssertClose(a.GetWeightsFlattened(), b.GetWeightsFlattened());
            Assert.Equal(costA, costB, 12);

            // Equal weights are plain full-batch training
            a = c.Clone();
            a.TrainWeighted(TestHelpers.XorOneHot.Select(s => (s.input, s.target, 1.0)).ToList(), 1);
            c.Train(TestHelpers.XorOneHot, 1);
            AssertClose(c.GetWeightsFlattened(), a.GetWeightsFlattened());
        }

        [Theory]
        [InlineData(0.0)]
        [InlineData(-0.5)]
        [InlineData(1.5)]
        [InlineData(double.NaN)]
        public void SoftUpdateRejectsTauOutsideTheUnitInterval(double tau)
        {
            var network = TestHelpers.CreateXorNetwork();

            Assert.Throws<ArgumentOutOfRangeException>(() => network.SoftUpdateFrom(network.Clone(), tau));
        }

        [Fact]
        public void SoftUpdateChecksTheWholeArchitectureBeforeChangingAnything()
        {
            var target = new NN(new DenseLayer(2, ActivationType.RELU, 4).AddLayer(ActivationType.TANH, 2), LossType.MSE, OptimizerType.SGD);
            var before = target.GetWeightsFlattened();
            var differentShape = new NN(new DenseLayer(2, ActivationType.RELU, 4).AddLayer(ActivationType.TANH, 3), LossType.MSE, OptimizerType.SGD);
            var differentActivation = new NN(new DenseLayer(2, ActivationType.RELU, 4).AddLayer(ActivationType.SIGMOID, 2), LossType.MSE, OptimizerType.SGD);
            var moreLayers = new NN(new DenseLayer(2, ActivationType.RELU, 4).AddLayer(ActivationType.TANH, 2).AddLayer(ActivationType.TANH, 2), LossType.MSE, OptimizerType.SGD);

            Assert.Throws<ArgumentException>(() => target.SoftUpdateFrom(differentShape, 0.5));
            Assert.Throws<ArgumentException>(() => target.SoftUpdateFrom(differentActivation, 0.5));
            Assert.Throws<ArgumentException>(() => target.SoftUpdateFrom(moreLayers, 0.5));
            Assert.Equal(before, target.GetWeightsFlattened());
        }

        [Fact]
        public void SetWeightsFlattenedChecksTheLengthBeforeCopying()
        {
            var network = TestHelpers.CreateXorNetwork();
            var before = network.GetWeightsFlattened();
            var tooShort = new double[before.Length - 1];
            int offset = 0;

            Assert.Throws<ArgumentException>(() => network.SetWeightsFlattened(tooShort, ref offset));
            Assert.Equal(0, offset);
            Assert.Equal(before, network.GetWeightsFlattened());

            offset = -1;
            Assert.Throws<ArgumentOutOfRangeException>(() => network.SetWeightsFlattened(before, ref offset));

            // Values after the network's parameters are allowed, e.g. a second network
            var longer = before.Concat(new double[] { 1, 2, 3 }).ToArray();
            offset = 0;
            network.SetWeightsFlattened(longer, ref offset);
            Assert.Equal(before.Length, offset);
        }

        // A weighted mini-batch whose weights are all 0 has no weighted mean: it must not
        // step (Optimize(0) would turn every parameter into NaN), the other batches still do
        [Fact]
        public void ZeroWeightMiniBatchIsSkipped()
        {
            var network = new NN(new DenseLayer(2, ActivationType.TANH, 3).AddLayer(ActivationType.LINEAR, 1), LossType.MSE, OptimizerType.SGD, 0.1);
            var reference = network.Clone();
            var zeroWeight = (input: new double[] { 1, -1 }, target: new double[] { 5 });
            var positive = (input: new double[] { 0.5, 0.2 }, target: new double[] { -1 });

            // Batches of one sample: one batch has only the zero weight, whichever order the shuffle gives
            var data = new List<(double[], double[])> { zeroWeight, positive };
            network.TrainCore(data, new double[] { 0, 2 }, 2, 1, 0.0, 1, 0.0);
            reference.Train(new List<(double[], double[])> { positive }, 1);

            Assert.All(network.GetWeightsFlattened(), w => Assert.True(double.IsFinite(w)));
            AssertClose(reference.GetWeightsFlattened(), network.GetWeightsFlattened());
        }

        [Fact]
        public void LayerGetWeightsFlattenedAppendsToTheBuffer()
        {
            var network = TestHelpers.CreateXorNetwork();
            var buffer = new List<double> { 1, 2 };

            network.FirstLayer.GetWeightsFlattened(buffer);

            Assert.Equal(new double[] { 1, 2 }.Concat(network.GetWeightsFlattened()), buffer);
            Assert.Throws<ArgumentNullException>(() => network.FirstLayer.GetWeightsFlattened(null));
        }

        [Fact]
        public void SetWeightsFlattenedRejectsNull()
        {
            var network = TestHelpers.CreateXorNetwork();
            int offset = 0;

            Assert.Equal("weights", Assert.Throws<ArgumentNullException>(() => network.SetWeightsFlattened(null, ref offset)).ParamName);
        }

        [Fact]
        public void LayerBackpropagateNeedsCurrentActivations()
        {
            var layer = new DenseLayer(2, ActivationType.TANH, 3).AddLayer(ActivationType.LINEAR, 1);
            var input = Matrix.ConvertToMatrix(new double[] { 0.5, -0.5 });
            var error = Matrix.ConvertToMatrix(new double[] { 1.0 });

            Assert.Throws<InvalidOperationException>(() => layer.Backpropagate(error));
            Assert.Throws<ArgumentNullException>(() => layer.Backpropagate(null));

            layer.Forward(input);
            Assert.Throws<ArgumentException>(() => layer.Backpropagate(Matrix.Create(1, 2)));

            // The parameters changed since the forward pass. The check comes before any
            // layer accumulates, so the gradients stay empty and the step is a no-op for SGD.
            layer.Backpropagate(error);
            layer.Optimize(1.0);
            var weights = layer.GetWeightsFlattened();
            Assert.Throws<InvalidOperationException>(() => layer.Backpropagate(error));
            layer.Optimize(1.0);
            AssertClose(weights, layer.GetWeightsFlattened());

            var offset = 0;
            layer.Forward(input);
            layer.SetWeightsFlattened(weights, ref offset);
            Assert.Throws<InvalidOperationException>(() => layer.Backpropagate(error));

            layer.Forward(input);
            layer.SoftUpdateFrom(layer.Clone(), 1.0);
            Assert.Throws<InvalidOperationException>(() => layer.Backpropagate(error));

            layer.Forward(input);
            layer.Backpropagate(error);
        }

        private static void AssertClose(double[] expected, double[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.Equal(expected[i], actual[i], 1e-12);
            }
        }
    }
}
