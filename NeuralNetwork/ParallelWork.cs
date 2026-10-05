using System;
using System.Threading.Tasks;

namespace NeuralNetwork
{
    internal static class ParallelWork
    {
        // Below this much work (copied or compared values) the overhead of Parallel.For
        // outweighs its benefit
        const long THRESHOLD = 1 << 18;

        // Calls body(0) ... body(count - 1), in parallel if the total work reaches the
        // threshold. The calls must be independent: each writes only its own part of the
        // result, so the result does not depend on how the work is split.
        internal static void For(int count, long work, Action<int> body)
        {
            if (work >= THRESHOLD && count > 1)
            {
                Parallel.For(0, count, body);
                return;
            }

            for (int i = 0; i < count; i++)
            {
                body(i);
            }
        }
    }
}
