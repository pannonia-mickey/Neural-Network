using System;
using System.Runtime.CompilerServices;
using System.Threading;

namespace NeuralNetwork
{
    public class RandomGen
    {
        private static int _seed = Environment.TickCount;

        // Random instance that provides the pseudo-random numbers. System.Random is not
        // thread-safe, so every thread gets its own instance, each with a different seed
        // (the shared seed is incremented atomically for every new thread).
        private static ThreadLocal<Random> RandomInstance = CreateRandomInstance();

        private static ThreadLocal<Random> CreateRandomInstance()
        {
            return new ThreadLocal<Random>(() => new Random(Interlocked.Increment(ref _seed)));
        }

        // Makes the random sequence reproducible. Each thread gets its own generator seeded
        // from this value in the order the threads first use it, so the results are only
        // reproducible if the random numbers are drawn on a single thread (as the
        // initialization, dropout and shuffling do).
        public static void SetSeed(int seed)
        {
            _seed = seed;
            RandomInstance = CreateRandomInstance();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double NextDouble()
        {
            return RandomInstance.Value.NextDouble();
        }

        // Uniform in (-scale, scale): a uniform magnitude in [0, scale) with a random sign
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double NextUniform(double scale = 1.0)
        {
            return RandomInstance.Value.NextDouble() * scale * (RandomInstance.Value.NextDouble() >= 0.5 ? 1.0 : -1.0);
        }

        // Normal distribution with zero mean and the given standard deviation (Box-Muller
        // transform). NextDouble is in [0, 1), so 1 - NextDouble is in (0, 1] and Log(u1) is finite.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static double NextGaussian(double deviation = 1.0)
        {
            double u1 = 1.0 - RandomInstance.Value.NextDouble();
            double u2 = 1.0 - RandomInstance.Value.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2) * deviation;
        }
    }
}
