using System;

namespace NeuralNetwork
{
    public class Initializer
    {
        public static Func<double> Zero                    = () => 0.0; 
        public static Func<double> Gaussian                = () => RandomGen.NextGaussian();

        // LeCun uniform distribution
        public static Func<int, double> LeCunUniform       = (fadIn) => RandomGen.NextUniform(Math.Sqrt(3.0 / fadIn));
        // Glorot & Bengio (or Xavier) normal distribution
        public static Func<int, int, double> GrolotNormal  = (fadIn, fadOut) => RandomGen.NextGaussian(Math.Sqrt(2.0 / (fadIn + fadOut)));
        // Glorot & Bengio (or Xavier) uniform distribution
        public static Func<int, int, double> GrolotUniform = (fadIn, fadOut) => RandomGen.NextUniform(Math.Sqrt(6.0 / (fadIn + fadOut)));
        // He et al. normal distribution
        public static Func<int, double> HeEtAlNormal       = (fadIn) => RandomGen.NextGaussian(Math.Sqrt(2.0 / fadIn));
        // He et al. normal distribution
        public static Func<int, double> HeEtAlUniform      = (fadIn) => RandomGen.NextUniform(Math.Sqrt(6.0 / fadIn));
    }
}
