using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class OptimizerTests
    {
        static double LearningRateOf(NN network)
        {
            return ((OptimizerBase)network.FirstLayer.AsDense().Optimizer).LearningRate;
        }

        [Fact]
        public void AdaGradMatchesReferenceImplementation()
        {
            const double learningRate = 0.05, epsilon = 1e-8;
            var optimizer = OptimizerFactory.Get(OptimizerType.ADAGRAD, 1, 1, learningRate);
            var weights = Matrix.ConvertToMatrix(new[] { 1.0 });
            var bias = Matrix.ConvertToMatrix(new[] { -1.0 });

            // Duchi et al. (2011): the step is divided by the root of the summed squared gradients
            double w = 1.0, sum = 0.0;

            for (int t = 1; t <= 500; t++)
            {
                var g = Math.Sin(t) + 0.3;
                optimizer.OneStep(ref weights, ref bias,
                                  Matrix.ConvertToMatrix(new[] { g }), Matrix.ConvertToMatrix(new[] { -g }));

                sum += g * g;
                w -= learningRate * g / (Math.Sqrt(sum) + epsilon);

                Assert.Equal(w, weights[0, 0], 1e-12);
                Assert.Equal(-w, bias[0, 0], 1e-12);
            }
        }

        [Fact]
        public void AdamMatchesReferenceImplementation()
        {
            const double learningRate = 0.01, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;
            var optimizer = OptimizerFactory.Get(OptimizerType.ADAM, 1, 1, learningRate);
            var weights = Matrix.ConvertToMatrix(new[] { 1.0 });
            var bias = Matrix.ConvertToMatrix(new[] { -1.0 });

            // Algorithm 1 of Kingma & Ba (2014), with the efficient form of the bias correction
            double w = 1.0, m = 0.0, v = 0.0;

            for (int t = 1; t <= 500; t++)
            {
                var g = Math.Sin(t) + 0.3;
                optimizer.OneStep(ref weights, ref bias,
                                  Matrix.ConvertToMatrix(new[] { g }), Matrix.ConvertToMatrix(new[] { -g }));

                m = beta1 * m + (1 - beta1) * g;
                v = beta2 * v + (1 - beta2) * g * g;
                var alpha = learningRate * Math.Sqrt(1 - Math.Pow(beta2, t)) / (1 - Math.Pow(beta1, t));
                w -= alpha * m / (Math.Sqrt(v) + epsilon);

                Assert.Equal(w, weights[0, 0], 1e-12);
                Assert.Equal(-w, bias[0, 0], 1e-12);
            }
        }

        // Full-batch training draws no random numbers, so these runs are deterministic
        [Theory]
        [InlineData(OptimizerType.MOMENTUM)]
        [InlineData(OptimizerType.ADAGRAD)]
        [InlineData(OptimizerType.ADAM)]
        public void TrainContinuesWithTheOptimizerState(OptimizerType optimizerType)
        {
            var data = TestHelpers.XorOneHot;
            RandomGen.SetSeed(3);
            var once = TestHelpers.CreateXorNetwork(optimizerType);
            RandomGen.SetSeed(3);
            var inSteps = TestHelpers.CreateXorNetwork(optimizerType);
            RandomGen.SetSeed(3);
            var withReset = TestHelpers.CreateXorNetwork(optimizerType);

            once.Train(data, 50);
            for (int i = 0; i < 5; i++)
            {
                inSteps.Train(data, 10);
                withReset.ResetOptimizer();
                withReset.Train(data, 10);
            }

            Assert.True(TestHelpers.SameOutputs(TestHelpers.Outputs(once, data), TestHelpers.Outputs(inSteps, data)));
            Assert.False(TestHelpers.SameOutputs(TestHelpers.Outputs(once, data), TestHelpers.Outputs(withReset, data)));
        }

        [Theory]
        [InlineData(OptimizerType.SGD)]
        [InlineData(OptimizerType.MOMENTUM)]
        [InlineData(OptimizerType.ADAGRAD)]
        [InlineData(OptimizerType.ADAM)]
        public void CloneCopiesTheOptimizerState(OptimizerType optimizerType)
        {
            var data = TestHelpers.XorOneHot;
            var original = TestHelpers.CreateXorNetwork(optimizerType);
            original.Train(data, 20);

            var clone = original.Clone();
            var before = TestHelpers.Outputs(original, data);
            Assert.True(TestHelpers.SameOutputs(before, TestHelpers.Outputs(clone, data)));

            // Training the clone must not affect the original ...
            clone.Train(data, 20);
            Assert.True(TestHelpers.SameOutputs(before, TestHelpers.Outputs(original, data)));

            // ... and both continue identically from the same optimizer state
            original.Train(data, 20);
            Assert.True(TestHelpers.SameOutputs(TestHelpers.Outputs(original, data), TestHelpers.Outputs(clone, data)));
        }

        [Theory]
        [InlineData(OptimizerType.SGD, 0.075)]
        [InlineData(OptimizerType.MOMENTUM, 0.075)]
        [InlineData(OptimizerType.ADAGRAD, 0.075)]
        [InlineData(OptimizerType.ADAM, 0.001)]
        public void DefaultLearningRate(OptimizerType optimizerType, double expected)
        {
            Assert.Equal(expected, LearningRateOf(TestHelpers.CreateXorNetwork(optimizerType, learningRate: null)));
        }

        [Fact]
        public void ExplicitLearningRateReachesEveryLayer()
        {
            var network = TestHelpers.CreateXorNetwork(OptimizerType.ADAM, learningRate: 0.02);

            Assert.Equal(0.02, LearningRateOf(network));
            Assert.Equal(0.02, ((OptimizerBase)network.FirstLayer.Clone().AsDense().Optimizer).LearningRate);
        }

        // Regression: a literal learning rate must select the public constructor, which sets the optimizer
        [Fact]
        public void ConstructorSetsTheOptimizerOnEveryLayer()
        {
            var network = new NN(new DenseLayer(2, ActivationType.TANH, 3).AddLayer(ActivationType.SIGMOID, 1),
                                 LossType.BINARY_CROSS_ENTROPY, OptimizerType.ADAM, 0.02);

            for (var layer = network.FirstLayer; layer != null; layer = layer.Next)
            {
                Assert.IsType<Adam>(layer.AsDense().Optimizer);
                Assert.Equal(0.02, ((OptimizerBase)layer.AsDense().Optimizer).LearningRate);
            }
        }

        [Theory]
        [InlineData(0.0)]
        [InlineData(-0.1)]
        [InlineData(double.NaN)]
        [InlineData(double.PositiveInfinity)]
        public void InvalidLearningRateThrows(double learningRate)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => TestHelpers.CreateXorNetwork(OptimizerType.SGD, learningRate));
        }
    }
}
