namespace NeuralNetwork.Tests
{
    public class GradientTests
    {
        const double MaxRelativeError = 1e-6;

        static readonly double[] Input = { 0.3, -0.7, 1.1 };

        [Theory]
        [InlineData(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY, true)]
        [InlineData(ActivationType.SOFTMAX, LossType.MULTICLASS_CROSS_ENTROPY, false)]
        [InlineData(ActivationType.SOFTMAX, LossType.MSE, false)]
        [InlineData(ActivationType.SIGMOID, LossType.BINARY_CROSS_ENTROPY, true)]
        [InlineData(ActivationType.SIGMOID, LossType.BINARY_CROSS_ENTROPY, false)]
        [InlineData(ActivationType.SIGMOID, LossType.MSE, false)]
        [InlineData(ActivationType.LINEAR, LossType.MSE, false)]
        public void OutputLayerGradientMatchesFiniteDifference(ActivationType outputActivation, LossType lossType, bool fused)
        {
            RandomGen.SetSeed(1);
            var target = outputActivation == ActivationType.SOFTMAX ? new double[] { 0, 1, 0 } : new double[] { 1, 0 };
            var layer = new Layer(3, ActivationType.TANH, 5).AddLayer(outputActivation, target.Length);

            Assert.True(TestHelpers.MaxGradientError(layer, lossType, Input, target, fused) < MaxRelativeError);
        }

        [Theory]
        [InlineData(ActivationType.SIGMOID, 0.0)]
        [InlineData(ActivationType.SIGMOID, 0.3)]
        [InlineData(ActivationType.TANH, 0.0)]
        [InlineData(ActivationType.TANH, 0.6)]
        [InlineData(ActivationType.RELU, 0.0)]
        [InlineData(ActivationType.LEAKY_RELU, 0.0)]
        [InlineData(ActivationType.LEAKY_RELU, 0.3)]
        [InlineData(ActivationType.ELU, 0.0)]
        [InlineData(ActivationType.GELU, 0.0)]
        [InlineData(ActivationType.GELU, 0.4)]
        public void HiddenLayerGradientMatchesFiniteDifference(ActivationType hiddenActivation, double dropout)
        {
            RandomGen.SetSeed(3);
            var layer = new Layer(3, hiddenActivation, 6)
                .AddLayer(hiddenActivation, 5)
                .AddLayer(ActivationType.LINEAR, 2);

            var error = TestHelpers.MaxGradientError(layer, LossType.MSE, Input, new double[] { 0.5, -1.0 }, dropout: dropout);

            Assert.True(error < MaxRelativeError, $"max relative error {error:E2}");
        }
    }
}
