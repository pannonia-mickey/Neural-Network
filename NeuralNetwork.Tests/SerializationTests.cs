using System.Text.Json.Nodes;
using NN = NeuralNetwork.NeuralNetwork;

namespace NeuralNetwork.Tests
{
    public class SerializationTests
    {
        static NN TrainedXorNetwork()
        {
            RandomGen.SetSeed(1);
            var network = TestHelpers.CreateXorNetwork(OptimizerType.ADAM, 0.02);
            network.Train(TestHelpers.XorOneHot, 200);
            return network;
        }

        [Fact]
        public void RoundTripKeepsOutputsAndSettings()
        {
            var original = TrainedXorNetwork();

            var json = original.ToJson();
            var loaded = NN.FromJson(json);

            Assert.True(TestHelpers.SameOutputs(TestHelpers.Outputs(original, TestHelpers.XorOneHot),
                                                TestHelpers.Outputs(loaded, TestHelpers.XorOneHot)));
            Assert.Equal(LossType.MULTICLASS_CROSS_ENTROPY, loaded.LossType);
            Assert.Equal(OptimizerType.ADAM, loaded.OptimizerType);
            Assert.Equal(0.02, loaded.LearningRate);
            Assert.Equal(0.02, ((OptimizerBase)loaded.FirstLayer.AsDense().Optimizer).LearningRate);
            Assert.Equal(json, loaded.ToJson());
        }

        [Fact]
        public void RoundTripKeepsEveryActivationType()
        {
            RandomGen.SetSeed(2);
            var layer = new DenseLayer(3, ActivationType.LINEAR, 4);
            foreach (var activation in Enum.GetValues<ActivationType>().Skip(1))
            {
                layer.AddLayer(activation, 4);
            }
            var original = new NN(layer, LossType.MSE, OptimizerType.SGD);

            var loaded = NN.FromJson(original.ToJson());

            var types = new List<ActivationType>();
            for (var l = loaded.FirstLayer; l != null; l = l.Next)
            {
                types.Add(l.AsDense().ActivationType);
            }
            Assert.Equal(Enum.GetValues<ActivationType>(), types);
            var input = new[] { 0.3, -1.2, 2.5 };
            Assert.Equal(original.Forward(input), loaded.Forward(input));
        }

        // The optimizer state is not saved: a loaded network continues like the original
        // network after ResetOptimizer
        [Fact]
        public void LoadedNetworkContinuesTrainingWithResetOptimizer()
        {
            var original = TrainedXorNetwork();
            var loaded = NN.FromJson(original.ToJson());

            original.ResetOptimizer();
            original.Train(TestHelpers.XorOneHot, 50);
            loaded.Train(TestHelpers.XorOneHot, 50);

            Assert.True(TestHelpers.SameOutputs(TestHelpers.Outputs(original, TestHelpers.XorOneHot),
                                                TestHelpers.Outputs(loaded, TestHelpers.XorOneHot)));
        }

        [Fact]
        public void SaveAndLoadFile()
        {
            var original = TrainedXorNetwork();
            var path = Path.Combine(Path.GetTempPath(), $"nn-test-{Guid.NewGuid()}.json");
            try
            {
                original.Save(path);
                var loaded = NN.Load(path);

                Assert.True(TestHelpers.SameOutputs(TestHelpers.Outputs(original, TestHelpers.XorOneHot),
                                                    TestHelpers.Outputs(loaded, TestHelpers.XorOneHot)));
            }
            finally
            {
                File.Delete(path);
            }
        }

        [Fact]
        public void SaveReplacesTheFileAndLeavesNoTemporaryFile()
        {
            var directory = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), $"nn-test-{Guid.NewGuid()}"));
            try
            {
                var path = Path.Combine(directory.FullName, "model.json");
                var userTemp = path + ".tmp";
                File.WriteAllText(userTemp, "not ours");

                TestHelpers.CreateXorNetwork().Save(path);
                var original = TrainedXorNetwork();
                original.Save(path);

                Assert.True(TestHelpers.SameOutputs(TestHelpers.Outputs(original, TestHelpers.XorOneHot),
                                                    TestHelpers.Outputs(NN.Load(path), TestHelpers.XorOneHot)));
                Assert.Equal("not ours", File.ReadAllText(userTemp));
                Assert.Equal(new[] { "model.json", "model.json.tmp" }, directory.GetFiles().Select(f => f.Name).OrderBy(n => n, StringComparer.Ordinal));
            }
            finally
            {
                directory.Delete(recursive: true);
            }
        }

        [Fact]
        public void FailedSaveLeavesTheFileAndNoTemporaryFile()
        {
            var directory = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), $"nn-test-{Guid.NewGuid()}"));
            try
            {
                var path = Path.Combine(directory.FullName, "model.json");
                var original = TrainedXorNetwork();
                original.Save(path);

                // The target is locked, so the swap fails after the temporary file is written
                using (new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None))
                {
                    Assert.ThrowsAny<IOException>(() => TestHelpers.CreateXorNetwork().Save(path));
                }

                Assert.True(TestHelpers.SameOutputs(TestHelpers.Outputs(original, TestHelpers.XorOneHot),
                                                    TestHelpers.Outputs(NN.Load(path), TestHelpers.XorOneHot)));
                Assert.Equal(new[] { "model.json" }, directory.GetFiles().Select(f => f.Name));
            }
            finally
            {
                directory.Delete(recursive: true);
            }
        }

        [Fact]
        public void JsonIsReadable()
        {
            var json = TrainedXorNetwork().ToJson();

            Assert.Contains("\"FormatVersion\": 1", json);
            Assert.Contains("\"MULTICLASS_CROSS_ENTROPY\"", json);
            Assert.Contains("\"ADAM\"", json);
            Assert.Contains("\"LEAKY_RELU\"", json);
            Assert.Contains("\"SOFTMAX\"", json);
        }

        // Networks without the version 2 features stay readable by builds that only know
        // version 1 (see JsonIsReadable), the Huber loss needs version 2
        [Fact]
        public void HuberNetworkUsesFormatVersion2AndRoundTrips()
        {
            var original = new NN(new DenseLayer(2, ActivationType.RELU, 3).AddLayer(ActivationType.LINEAR, 1), LossType.HUBER, OptimizerType.SGD);

            var json = original.ToJson();
            var loaded = NN.FromJson(json);

            Assert.Contains("\"FormatVersion\": 2", json);
            Assert.Contains("\"HUBER\"", json);
            Assert.Equal(LossType.HUBER, loaded.LossType);
            Assert.Equal(original.GetWeightsFlattened(), loaded.GetWeightsFlattened());
        }

        [Fact]
        public void NonFiniteWeightsRoundTrip()
        {
            var original = TestHelpers.CreateXorNetwork();
            original.FirstLayer.AsDense().Weights[0, 0] = double.NaN;
            original.FirstLayer.AsDense().Weights[0, 1] = double.PositiveInfinity;

            var loaded = NN.FromJson(original.ToJson());

            Assert.True(double.IsNaN(loaded.FirstLayer.AsDense().Weights[0, 0]));
            Assert.Equal(double.PositiveInfinity, loaded.FirstLayer.AsDense().Weights[0, 1]);
        }

        [Fact]
        public void NullJsonThrows()
        {
            Assert.Throws<ArgumentNullException>(() => NN.FromJson(null));
        }

        public static IEnumerable<object[]> InvalidModels()
        {
            static object[] Case(string name, Action<JsonObject> change) => new object[] { name, change };

            yield return Case("unsupported version", m => m["FormatVersion"] = 4);
            yield return Case("version too old", m => m["FormatVersion"] = 0);
            yield return Case("Huber in version 1", m => m["Loss"] = "HUBER");
            yield return Case("missing loss", m => m.Remove("Loss"));
            yield return Case("unknown loss", m => m["Loss"] = "HINGE");
            yield return Case("numeric enum", m => m["Optimizer"] = 3);
            yield return Case("invalid learning rate", m => m["LearningRate"] = -0.1);
            yield return Case("no layers", m => m["Layers"] = new JsonArray());
            yield return Case("null layers", m => m["Layers"] = null);
            yield return Case("unknown activation", m => m["Layers"][0]["Activation"] = "SWISH");
            yield return Case("missing bias", m => m["Layers"][0].AsObject().Remove("Bias"));
            yield return Case("wrong bias length", m => m["Layers"][0]["Bias"].AsArray().RemoveAt(0));
            // A missing enum would silently fall back to its first value (SGD, LINEAR)
            yield return Case("missing optimizer", m => m.Remove("Optimizer"));
            yield return Case("missing activation", m => m["Layers"][0].AsObject().Remove("Activation"));
            // The bias matches, so only the weight check can reject these
            yield return Case("empty weights", m =>
            {
                m["Layers"][2]["Weights"] = new JsonArray();
                m["Layers"][2]["Bias"] = new JsonArray();
            });
            yield return Case("empty weight rows", m =>
            {
                foreach (var row in m["Layers"][0]["Weights"].AsArray())
                {
                    row.AsArray().Clear();
                }
            });
            yield return Case("non-rectangular weights", m => m["Layers"][0]["Weights"][1].AsArray().RemoveAt(0));
            yield return Case("layer size mismatch", m => m["Layers"].AsArray().RemoveAt(1));
        }

        [Theory]
        [MemberData(nameof(InvalidModels))]
        public void InvalidModelThrows(string name, Action<JsonObject> change)
        {
            var model = JsonNode.Parse(TestHelpers.CreateXorNetwork().ToJson()).AsObject();
            change(model);

            var exception = Assert.Throws<InvalidDataException>(() => NN.FromJson(model.ToJsonString()));
            Assert.False(string.IsNullOrEmpty(exception.Message), name);
        }

        [Theory]
        [InlineData("")]
        [InlineData("not json")]
        [InlineData("null")]
        [InlineData("[]")]
        [InlineData("{\"FormatVersion\": 1")]
        public void MalformedJsonThrows(string json)
        {
            Assert.Throws<InvalidDataException>(() => NN.FromJson(json));
        }
    }
}
