namespace NeuralNetwork.Tests
{
    public class DropoutTests
    {
        [Theory]
        [InlineData(0.2)]
        [InlineData(0.5)]
        public void MaskDropsTheGivenFractionAndKeepsTheExpectedValue(double dropout)
        {
            RandomGen.SetSeed(7);
            var layer = new DenseLayer(1, ActivationType.LINEAR, 10000).AddLayer(ActivationType.LINEAR, 1);

            layer.Forward(Matrix.ConvertToMatrix(new[] { 1.0 }), dropout);
            var mask = layer.DropoutMask.ConvertToArray();

            Assert.Equal(dropout, mask.Count(v => v == 0.0) / (double)mask.Length, 0.02);
            Assert.Equal(1.0, mask.Average(), 0.03);
            Assert.All(mask, v => Assert.True(v == 0.0 || Math.Abs(v - 1.0 / (1.0 - dropout)) < 1e-12));
        }

        [Fact]
        public void NoMaskWithoutDropout()
        {
            var layer = new DenseLayer(1, ActivationType.LINEAR, 4).AddLayer(ActivationType.LINEAR, 1);

            layer.Forward(Matrix.ConvertToMatrix(new[] { 1.0 }));

            Assert.Null(layer.DropoutMask);
        }

        [Theory]
        [InlineData(-0.1)]
        [InlineData(1.0)]
        public void DropoutOutsideRangeThrows(double dropout)
        {
            var layer = new DenseLayer(1, ActivationType.LINEAR, 1);

            Assert.Throws<ArgumentOutOfRangeException>(() => layer.Forward(Matrix.ConvertToMatrix(new[] { 1.0 }), dropout));
        }
    }
}
