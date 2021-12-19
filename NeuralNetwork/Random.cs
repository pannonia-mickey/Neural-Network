using System;
using System.Threading;

namespace NeuralNetwork
{
    public class RandomGen
    {
        private static int _seed = Environment.TickCount;

        // Random instance that provides the pseudo-random numbers
        private static readonly ThreadLocal<Random> RandomInstance = new ThreadLocal<Random>(() => new Random(Interlocked.Increment(ref _seed)));

        public static double NextDouble()
        {
            return RandomInstance.Value.NextDouble();
        }

        public static double NextGaussian(double deviation)
        {
            double u1 = 1.0 - RandomInstance.Value.NextDouble();
            double u2 = 1.0 - RandomInstance.Value.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2) * deviation;
        }
    }
}
