namespace NeuralNetwork.Tests
{
    public class LossFunctionTests
    {
        // The loss functions return the mean over the outputs
        [Fact]
        public void BinaryCrossEntropyIsPositive()
        {
            var loss = LossFunctionFactory.Get(LossType.BINARY_CROSS_ENTROPY);

            Assert.Equal(-(Math.Log(0.8) + Math.Log(0.7)) / 2, loss.Function(new[] { 0.8, 0.3 }, new[] { 1.0, 0.0 }), 1e-12);
            Assert.Equal(Math.Log(2), loss.Function(new[] { 0.5 }, new[] { 1.0 }), 1e-12);
        }

        [Fact]
        public void MulticlassCrossEntropyMatchesReference()
        {
            var loss = LossFunctionFactory.Get(LossType.MULTICLASS_CROSS_ENTROPY);

            Assert.Equal(-Math.Log(0.7) / 3, loss.Function(new[] { 0.2, 0.7, 0.1 }, new[] { 0.0, 1.0, 0.0 }), 1e-12);
        }

        [Theory]
        [InlineData(LossType.BINARY_CROSS_ENTROPY, 1.0, 1.0)]
        [InlineData(LossType.BINARY_CROSS_ENTROPY, 0.0, 1.0)]
        [InlineData(LossType.BINARY_CROSS_ENTROPY, 1.0, 0.0)]
        [InlineData(LossType.BINARY_CROSS_ENTROPY, 0.0, 0.0)]
        [InlineData(LossType.MULTICLASS_CROSS_ENTROPY, 0.0, 0.0)]
        [InlineData(LossType.MULTICLASS_CROSS_ENTROPY, 0.0, 1.0)]
        [InlineData(LossType.MULTICLASS_CROSS_ENTROPY, 1.0, 1.0)]
        public void SaturatedOutputsGiveFiniteLossAndGradient(LossType lossType, double output, double target)
        {
            var loss = LossFunctionFactory.Get(lossType);
            var outputs = new[] { output };
            var targets = new[] { target };

            var value = loss.Function(outputs, targets);
            var gradient = loss.Gradient(Matrix.ConvertToMatrix(outputs), Matrix.ConvertToMatrix(targets)).ConvertToArray();

            Assert.True(double.IsFinite(value));
            Assert.True(value >= 0.0);
            Assert.All(gradient, g => Assert.True(double.IsFinite(g)));
        }
    }
}
