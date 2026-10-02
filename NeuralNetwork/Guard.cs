using System;

namespace NeuralNetwork
{
    // Argument checks shared by several public methods. The conditions are written as
    // negated checks (!(value > 0.0) instead of value <= 0.0) so that NaN is rejected too:
    // every comparison with NaN is false.
    internal static class Guard
    {
        public static bool IsPositiveFinite(double value)
        {
            return value > 0.0 && !double.IsPositiveInfinity(value);
        }

        public static void PositiveFinite(double value, string paramName, string message)
        {
            if (!IsPositiveFinite(value))
            {
                throw new ArgumentOutOfRangeException(paramName, value, message);
            }
        }

        public static void NonNegative(double value, string paramName, string message)
        {
            if (!(value >= 0.0))
            {
                throw new ArgumentOutOfRangeException(paramName, value, message);
            }
        }
    }
}
