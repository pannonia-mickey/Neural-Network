using System;

namespace NeuralNetwork
{
    public class Initializer
    {
        public static Func<double> Zero                    = () => 0.0;
        public static Func<double> Gaussian                = () => RandomGen.NextGaussian();

        // LeCun uniform distribution
        public static Func<int, double> LeCunUniform       = (fanIn) => RandomGen.NextUniform(Math.Sqrt(3.0 / fanIn));
        // Glorot & Bengio (or Xavier) normal distribution
        public static Func<int, int, double> GlorotNormal  = (fanIn, fanOut) => RandomGen.NextGaussian(Math.Sqrt(2.0 / (fanIn + fanOut)));
        // Glorot & Bengio (or Xavier) uniform distribution
        public static Func<int, int, double> GlorotUniform = (fanIn, fanOut) => RandomGen.NextUniform(Math.Sqrt(6.0 / (fanIn + fanOut)));
        // He et al. normal distribution
        public static Func<int, double> HeEtAlNormal       = (fanIn) => RandomGen.NextGaussian(Math.Sqrt(2.0 / fanIn));
        // He et al. uniform distribution
        public static Func<int, double> HeEtAlUniform      = (fanIn) => RandomGen.NextUniform(Math.Sqrt(6.0 / fanIn));
    }
}
