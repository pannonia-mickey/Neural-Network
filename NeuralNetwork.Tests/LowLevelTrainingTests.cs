using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    // ForwardTraining / Backpropagate / ApplyGradients / DiscardGradients
    public class LowLevelTrainingTests
    {
        static readonly double[][] Inputs = TestHelpers.XorOneHot.Select(d => d.input).ToArray();
        static readonly double[][] OutputGradients = { new[] { 0.5, -0.5 }, new[] { -0.2, 0.3 }, new[] { 0.1, 0.4 }, new[] { -0.7, 0.2 } };

        static List<(double[] input, double[] outputGradient)> Batch()
        {
            return Inputs.Zip(OutputGradients, (x, g) => (x, g)).ToList();
        }

        // More samples than one chunk (CHUNK_SIZE = 64), the last chunk partially filled
        static (double[][] inputs, double[][] gradients) LargeBatch(int count)
        {
            RandomGen.SetSeed(3);
            var inputs = new double[count][];
            var gradients = new double[count][];
            for (var i = 0; i < count; i++)
            {
                inputs[i] = new[] { RandomGen.NextDouble(), RandomGen.NextDouble() };
                gradients[i] = new[] { RandomGen.NextDouble() - 0.5, RandomGen.NextDouble() - 0.5 };
            }
            return (inputs, gradients);
        }

        static void AssertSameValues(double[] expected, double[] actual, int precision = 12)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (var i = 0; i < expected.Length; i++)
            {
                Assert.Equal(expected[i], actual[i], precision);
            }
        }

        [Fact]
        public void ApplyGradientsDefaultsToTheBackpropagatedSampleCount()
        {
            var network = TestHelpers.CreateXorNetwork();
            var reference = network.Clone();

            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            network.ApplyGradients();
            reference.TrainOnGradients(Batch());

            AssertSameValues(reference.GetWeightsFlattened(), network.GetWeightsFlattened());
        }

        [Fact]
        public void LargeBatchesGoThroughInChunks()
        {
            var (inputs, gradients) = LargeBatch(150);
            var network = TestHelpers.CreateXorNetwork();
            var reference = network.Clone();

            var outputs = network.ForwardTraining(inputs);
            for (var i = 0; i < inputs.Length; i++)
            {
                AssertSameValues(reference.Forward(inputs[i]), outputs[i]);
            }

            network.Backpropagate(gradients);
            network.ApplyGradients();
            reference.TrainOnGradients(inputs.Zip(gradients, (x, g) => (x, g)).ToList());

            AssertSameValues(reference.GetWeightsFlattened(), network.GetWeightsFlattened());
        }

        [Fact]
        public void BackpropagateReturnsTheInputGradient()
        {
            // L = sum over the samples and outputs of g * a, so dL/da = g, and the numerical
            // dL/dx needs nothing but Forward
            var network = new NN(
                new DenseLayer(2, ActivationType.TANH, 5).AddLayer(ActivationType.SIGMOID, 4).AddLayer(ActivationType.SOFTMAX, 2),
                LossType.MSE, OptimizerType.SGD);
            var (inputs, gradients) = LargeBatch(70);

            network.ForwardTraining(inputs);
            var analytic = network.Backpropagate(gradients);

            double Loss(int sample, double[] input)
            {
                return network.Forward(input).Zip(gradients[sample], (a, g) => a * g).Sum();
            }

            const double h = 1e-6;
            for (var s = 0; s < inputs.Length; s++)
            {
                for (var i = 0; i < inputs[s].Length; i++)
                {
                    var plus = (double[])inputs[s].Clone();
                    var minus = (double[])inputs[s].Clone();
                    plus[i] += h;
                    minus[i] -= h;
                    var numeric = (Loss(s, plus) - Loss(s, minus)) / (2 * h);
                    Assert.Equal(numeric, analytic[s][i], 6);
                }
            }
        }

        [Fact]
        public void TrunkAndHeadTrainLikeOneNetwork()
        {
            var combined = TestHelpers.CreateXorNetwork();
            var trunk = new NN(new DenseLayer(2, ActivationType.LEAKY_RELU, 4).AddLayer(ActivationType.LEAKY_RELU, 8),
                               LossType.MSE, OptimizerType.ADAM, 0.01);
            var head = new NN(new DenseLayer(8, ActivationType.SOFTMAX, 2), LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.ADAM, 0.01);
            var weights = combined.GetWeightsFlattened();
            var offset = 0;
            trunk.SetWeightsFlattened(weights, ref offset);
            head.SetWeightsFlattened(weights, ref offset);

            for (var step = 0; step < 3; step++)
            {
                var outputs = head.ForwardTraining(trunk.ForwardTraining(Inputs));
                trunk.Backpropagate(head.Backpropagate(OutputGradients));
                trunk.ApplyGradients();
                head.ApplyGradients();
                combined.TrainOnGradients(Batch());

                Assert.Equal(Inputs.Length, outputs.Length);
            }

            AssertSameValues(combined.GetWeightsFlattened(), trunk.GetWeightsFlattened().Concat(head.GetWeightsFlattened()).ToArray());
        }

        [Fact]
        public void PreActivationGradientsSkipTheOutputActivation()
        {
            // The derivative of LINEAR is 1, so dL/da given to a LINEAR output layer is dL/dz.
            // A SOFTMAX output layer given the same values as dL/dz must do exactly the same.
            var softmax = new NN(new DenseLayer(2, ActivationType.TANH, 5).AddLayer(ActivationType.SOFTMAX, 2), LossType.MSE, OptimizerType.SGD);
            var linear = new NN(new DenseLayer(2, ActivationType.TANH, 5).AddLayer(ActivationType.LINEAR, 2), LossType.MSE, OptimizerType.SGD);
            var offset = 0;
            linear.SetWeightsFlattened(softmax.GetWeightsFlattened(), ref offset);
            var (inputs, gradients) = LargeBatch(70);

            softmax.ForwardTraining(inputs);
            linear.ForwardTraining(inputs);
            var expected = linear.Backpropagate(gradients);
            var actual = softmax.Backpropagate(gradients, outputGradientsArePreActivation: true);
            linear.ApplyGradients();
            softmax.ApplyGradients();

            for (var i = 0; i < expected.Length; i++)
            {
                AssertSameValues(expected[i], actual[i]);
            }
            AssertSameValues(linear.GetWeightsFlattened(), softmax.GetWeightsFlattened());

            var batch = inputs.Zip(gradients, (x, g) => (x, g)).ToList();
            linear.TrainOnGradients(batch);
            softmax.TrainOnGradients(batch, outputGradientsArePreActivation: true);
            AssertSameValues(linear.GetWeightsFlattened(), softmax.GetWeightsFlattened());
        }

        [Fact]
        public void ActorAndCriticHeadsSumTheirGradientsOnTheTrunk()
        {
            // L = mean over the samples of (gA . pi + gC . v), so dL/dpi = gA and dL/dv = gC.
            // With SGD and a learning rate of 1, a step changes every parameter by minus its
            // mean gradient, which is compared with central finite differences of L.
            RandomGen.SetSeed(11);
            var trunk = new NN(new DenseLayer(2, ActivationType.TANH, 5).AddLayer(ActivationType.TANH, 4), LossType.MSE, OptimizerType.SGD, 1.0);
            var actor = new NN(new DenseLayer(4, ActivationType.SOFTMAX, 2), LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.SGD, 1.0);
            var critic = new NN(new DenseLayer(4, ActivationType.LINEAR, 1), LossType.MSE, OptimizerType.SGD, 1.0);
            var (inputs, actorGradients) = LargeBatch(20);
            var criticGradients = inputs.Select(_ => new[] { RandomGen.NextDouble() - 0.5 }).ToArray();
            var networks = new[] { trunk, actor, critic };

            double Loss()
            {
                var sum = 0.0;
                for (var s = 0; s < inputs.Length; s++)
                {
                    var hidden = trunk.Forward(inputs[s]);
                    sum += actor.Forward(hidden).Zip(actorGradients[s], (a, g) => a * g).Sum()
                         + critic.Forward(hidden)[0] * criticGradients[s][0];
                }
                return sum / inputs.Length;
            }

            const double h = 1e-6;
            var numeric = networks.Select(network =>
            {
                var weights = network.GetWeightsFlattened();
                var gradient = new double[weights.Length];
                for (var i = 0; i < weights.Length; i++)
                {
                    var original = weights[i];
                    var offset = 0;
                    weights[i] = original + h;
                    network.SetWeightsFlattened(weights, ref offset);
                    var plus = Loss();
                    offset = 0;
                    weights[i] = original - h;
                    network.SetWeightsFlattened(weights, ref offset);
                    var minus = Loss();
                    weights[i] = original;
                    offset = 0;
                    network.SetWeightsFlattened(weights, ref offset);
                    gradient[i] = (plus - minus) / (2 * h);
                }
                return gradient;
            }).ToArray();
            var before = networks.Select(n => n.GetWeightsFlattened()).ToArray();

            var hiddenOutputs = trunk.ForwardTraining(inputs);
            actor.ForwardTraining(hiddenOutputs);
            critic.ForwardTraining(hiddenOutputs);
            var fromActor = actor.Backpropagate(actorGradients);
            var fromCritic = critic.Backpropagate(criticGradients);
            trunk.Backpropagate(fromActor.Zip(fromCritic, (a, c) => a.Zip(c, (x, y) => x + y).ToArray()).ToList());
            foreach (var network in networks)
            {
                network.ApplyGradients();
            }

            for (var n = 0; n < networks.Length; n++)
            {
                var after = networks[n].GetWeightsFlattened();
                for (var i = 0; i < after.Length; i++)
                {
                    Assert.Equal(numeric[n][i], before[n][i] - after[i], 6);
                }
            }
        }

        [Fact]
        public void BackpropagateNeedsAFreshForwardTraining()
        {
            var network = TestHelpers.CreateXorNetwork();

            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(OutputGradients));

            // Each ForwardTraining allows one Backpropagate
            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(OutputGradients));

            // A step changes the weights the activations were computed with
            network.ForwardTraining(Inputs);
            network.ApplyGradients();
            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(OutputGradients));
        }

        [Fact]
        public void WeightChangesInvalidateTheActivations()
        {
            var network = TestHelpers.CreateXorNetwork();

            network.ForwardTraining(Inputs);
            network.SoftUpdateFrom(TestHelpers.CreateXorNetwork(), 0.5);
            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(OutputGradients));

            network.ForwardTraining(Inputs);
            var offset = 0;
            network.SetWeightsFlattened(network.GetWeightsFlattened(), ref offset);
            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(OutputGradients));

            network.ForwardTraining(Inputs);
            network.Train(TestHelpers.XorOneHot, 1);
            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(OutputGradients));

            network.ForwardTraining(Inputs);
            network.TrainOnGradients(Batch());
            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(OutputGradients));
        }

        [Fact]
        public void WeightChangesThroughTheSharedLayersInvalidateTheActivations()
        {
            var layer = new DenseLayer(2, ActivationType.TANH, 3).AddLayer(ActivationType.SOFTMAX, 2);
            var network = new NN(layer, LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.SGD);
            var other = new NN(layer, LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.SGD);

            network.ForwardTraining(Inputs);
            other.TrainOnGradients(Batch());
            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(OutputGradients));
        }

        [Fact]
        public void TheSharedLayersKeepTheAccumulatedSampleCount()
        {
            var layer = new DenseLayer(2, ActivationType.TANH, 3).AddLayer(ActivationType.SOFTMAX, 2);
            var network = new NN(layer, LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.ADAM, 0.01);
            var other = new NN(layer, LossType.MULTICLASS_CROSS_ENTROPY, OptimizerType.ADAM, 0.01);
            var reference = other.Clone();

            // Gradients backpropagated through one network can be applied through the other
            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            other.ApplyGradients();
            reference.TrainOnGradients(Batch());
            AssertSameValues(reference.GetWeightsFlattened(), other.GetWeightsFlattened());

            // A step through the other network consumes the gradients, so a second step would
            // move Adam's weights on zero gradients
            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            other.TrainOnGradients(Batch());
            var weights = other.GetWeightsFlattened();
            Assert.Throws<InvalidOperationException>(() => network.ApplyGradients());
            AssertSameValues(weights, network.GetWeightsFlattened());
        }

        [Fact]
        public void OtherForwardPassesDoNotChangeTheBackpropagation()
        {
            RandomGen.SetSeed(5);
            var network = TestHelpers.CreateXorNetwork();
            var reference = network.Clone();
            var (inputs, gradients) = LargeBatch(100);

            RandomGen.SetSeed(7);
            reference.ForwardTraining(inputs, dropout: 0.3);
            var expected = reference.Backpropagate(gradients);
            reference.ApplyGradients();

            // Same dropout masks, but other passes overwrite the layers' caches in between
            RandomGen.SetSeed(7);
            network.ForwardTraining(inputs, dropout: 0.3);
            network.Forward(Inputs[1]);
            var actual = network.Backpropagate(gradients);
            network.ApplyGradients();

            for (var i = 0; i < expected.Length; i++)
            {
                AssertSameValues(expected[i], actual[i]);
            }
            AssertSameValues(reference.GetWeightsFlattened(), network.GetWeightsFlattened());
        }

        [Fact]
        public void ForwardTrainingAppliesDropout()
        {
            var network = TestHelpers.CreateXorNetwork();
            var (inputs, _) = LargeBatch(100);

            RandomGen.SetSeed(7);
            var dropped = network.ForwardTraining(inputs, dropout: 0.5);
            var plain = network.ForwardTraining(inputs);

            Assert.Contains(Enumerable.Range(0, inputs.Length), i => Math.Abs(dropped[i][0] - plain[i][0]) > 1e-9);
            Assert.Throws<ArgumentOutOfRangeException>(() => network.ForwardTraining(inputs, dropout: 1.0));
        }

        [Fact]
        public void ApplyGradientsNeedsAccumulatedGradients()
        {
            var network = TestHelpers.CreateXorNetwork();

            Assert.Throws<InvalidOperationException>(() => network.ApplyGradients());
            Assert.Throws<InvalidOperationException>(() => network.ApplyGradients(4));

            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            network.ApplyGradients();
            var weights = network.GetWeightsFlattened();

            // A second step without new gradients would still move Adam's weights
            Assert.Throws<InvalidOperationException>(() => network.ApplyGradients());
            AssertSameValues(weights, network.GetWeightsFlattened());
        }

        [Fact]
        public void InvalidApplyGradientsKeepsTheAccumulatedGradients()
        {
            var network = TestHelpers.CreateXorNetwork();
            var reference = network.Clone();

            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            Assert.Throws<ArgumentOutOfRangeException>(() => network.ApplyGradients(0.0));
            network.ApplyGradients();
            reference.TrainOnGradients(Batch());

            AssertSameValues(reference.GetWeightsFlattened(), network.GetWeightsFlattened());
        }

        [Fact]
        public void DiscardGradientsDropsTheAccumulatedGradients()
        {
            var network = TestHelpers.CreateXorNetwork();
            var weights = network.GetWeightsFlattened();

            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            network.DiscardGradients();

            Assert.Throws<InvalidOperationException>(() => network.ApplyGradients());
            AssertSameValues(weights, network.GetWeightsFlattened());
        }

        [Fact]
        public void TrainingDiscardsLeftoverGradients()
        {
            var network = TestHelpers.CreateXorNetwork();
            var reference = network.Clone();

            // An abandoned combined step: backpropagated, but never applied
            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            network.TrainOnGradients(Batch());
            reference.TrainOnGradients(Batch());
            AssertSameValues(reference.GetWeightsFlattened(), network.GetWeightsFlattened());

            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            network.Train(TestHelpers.XorOneHot, 1);
            reference.Train(TestHelpers.XorOneHot, 1);
            AssertSameValues(reference.GetWeightsFlattened(), network.GetWeightsFlattened());

            // Even an empty batch drops them
            network.ForwardTraining(Inputs);
            network.Backpropagate(OutputGradients);
            network.TrainOnGradients(new List<(double[] input, double[] outputGradient)>());
            Assert.Throws<InvalidOperationException>(() => network.ApplyGradients());
            AssertSameValues(reference.GetWeightsFlattened(), network.GetWeightsFlattened());
        }

        [Fact]
        public void LowLevelCallsCheckTheArguments()
        {
            var network = TestHelpers.CreateXorNetwork();

            Assert.Throws<ArgumentNullException>(() => network.ForwardTraining(null));
            Assert.Throws<ArgumentException>(() => network.ForwardTraining(new double[0][]));
            var wrong = Assert.Throws<ArgumentException>(() => network.ForwardTraining(new[] { new double[] { 1, 2 }, new double[] { 1 } }));
            Assert.Equal("inputs[1]", wrong.ParamName);

            network.ForwardTraining(Inputs);
            Assert.Throws<ArgumentNullException>(() => network.Backpropagate(null));
            Assert.Throws<ArgumentException>(() => network.Backpropagate(OutputGradients.Take(3).ToList()));
            Assert.Throws<ArgumentException>(() => network.Backpropagate(new[] { new double[] { 1 }, OutputGradients[1], OutputGradients[2], OutputGradients[3] }));

            // The invalid calls left the activations usable
            network.Backpropagate(OutputGradients);
        }
    }
}
