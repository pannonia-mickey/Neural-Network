using System;

namespace NeuralNetwork
{
    // Background: the initial weights decide whether a network can be trained at all.
    // - They must be RANDOM: if every weight of a layer started with the same value, every
    //   node would compute the same output and get the same gradient, so the nodes would
    //   stay identical forever ("symmetry breaking"). The biases can start at zero, the
    //   random weights already break the symmetry.
    // - Their SCALE must fit the layer size: z = sum_i w_i * x_i is a sum of fanIn terms
    //   (fanIn = number of inputs, fanOut = number of outputs), so its variance grows with
    //   fanIn. Too large weights saturate sigmoid/tanh or make the activations explode
    //   through the layers, too small ones make them (and the gradients) vanish.
    //   The schemes below pick the variance so the signal keeps roughly the same variance
    //   from layer to layer. A uniform distribution on (-r, r) has variance r^2 / 3, so e.g.
    //   Sqrt(6 / fanIn) for the uniform and Sqrt(2 / fanIn) for the normal He variant give
    //   the same variance 2 / fanIn.
    public class Initializer
    {
        public static readonly Func<double> Zero                    = () => 0.0;
        public static readonly Func<double> Gaussian                = () => RandomGen.NextGaussian();

        // LeCun uniform distribution, variance 1 / fanIn
        public static readonly Func<int, double> LeCunUniform       = (fanIn) => RandomGen.NextUniform(Math.Sqrt(3.0 / fanIn));
        // Glorot & Bengio (or Xavier) normal distribution, variance 2 / (fanIn + fanOut): a
        // compromise between keeping the variance in the forward pass (depends on fanIn) and
        // in the backward pass (depends on fanOut). Derived for tanh/sigmoid-like activations.
        public static readonly Func<int, int, double> GlorotNormal  = (fanIn, fanOut) => RandomGen.NextGaussian(Math.Sqrt(2.0 / (fanIn + fanOut)));
        // Glorot & Bengio (or Xavier) uniform distribution
        public static readonly Func<int, int, double> GlorotUniform = (fanIn, fanOut) => RandomGen.NextUniform(Math.Sqrt(6.0 / (fanIn + fanOut)));
        // He et al. normal distribution, variance 2 / fanIn: ReLU zeroes about half of its
        // inputs, which halves the variance, the factor 2 compensates for it
        public static readonly Func<int, double> HeEtAlNormal       = (fanIn) => RandomGen.NextGaussian(Math.Sqrt(2.0 / fanIn));
        // He et al. uniform distribution
        public static readonly Func<int, double> HeEtAlUniform      = (fanIn) => RandomGen.NextUniform(Math.Sqrt(6.0 / fanIn));
    }
}
