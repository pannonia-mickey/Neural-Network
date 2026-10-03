using System;
using System.Collections.Generic;
using System.IO;

namespace NeuralNetwork
{
    /// <summary>
    /// Notes:
    /// 1. ReLU activation function is the most trainable.
    /// 2. Use an output layer with Linear activation function only if the loss function is MSE, because
    ///    the Linear activation function can return negative values and Log(x) is undefined for them.
    /// 3. Typical combinations: regression = LINEAR + MSE, binary classification = SIGMOID +
    ///    BINARY_CROSS_ENTROPY, multiclass classification = SOFTMAX + MULTICLASS_CROSS_ENTROPY.
    /// 4. The learning rate is the most important hyperparameter: too large and the cost
    ///    oscillates or diverges (NaN), too small and the training is very slow.
    /// </summary>
    
    public class NeuralNetwork
    {
        // Training stops early if the epoch cost changes less than this
        const double TOLERANCE = 1e-8;

        // Maximum number of samples that go through the layers at once, as the columns of
        // one matrix (see Layer). A mini-batch is processed in chunks of this size, so a
        // large batch (e.g. the whole training set) does not allocate huge matrices; the
        // gradients are summed over the chunks, so the update is the same.
        const int CHUNK_SIZE = 64;

        private readonly Layer _layer; // First layer of the linked layer chain
        // Non-null if the output layer receives the fused dL/dz instead of dL/da (see HasFusedOutputGradient)
        private readonly IFusedOutputLoss _fusedOutputLoss;
        private readonly LossType _lossType;
        private readonly ILossFunction _lossFunction;
        private readonly OptimizerType _optimizerType;
        private readonly double _learningRate;

        // learningRate: null means the default learning rate of the optimizer
        // (see OptimizerFactory.GetDefaultLearningRate)
        public NeuralNetwork(Layer layer, LossType lossType, OptimizerType optimizerType, double? learningRate = null)
            : this(layer, lossType, optimizerType, learningRate ?? OptimizerFactory.GetDefaultLearningRate(optimizerType), true)
        {
        }

        // The layers must already have their optimizers (used by Clone and the deserialization)
        internal static NeuralNetwork WithLayerOptimizers(Layer layer, LossType lossType, OptimizerType optimizerType, double learningRate)
        {
            return new NeuralNetwork(layer, lossType, optimizerType, learningRate, false);
        }

        private NeuralNetwork(Layer layer, LossType lossType, OptimizerType optimizerType, double learningRate, bool setOptimizer)
        {
            if (setOptimizer)
            {
                layer.SetOptimizer(optimizerType, learningRate);
            }

            _layer = layer;
            _lossType = lossType;
            _lossFunction = LossFunctionFactory.Get(lossType);
            _optimizerType = optimizerType;
            _learningRate = learningRate;
            _fusedOutputLoss = HasFusedOutputGradient(_layer, _lossFunction) ? (IFusedOutputLoss)_lossFunction : null;
        }

        // For softmax + multiclass cross-entropy and sigmoid + binary cross-entropy the
        // gradient with respect to the pre-activation simplifies to aL - y (for softmax with
        // a target that sums to 1, see MulticlassCrossEntropy.FusedOutputGradient for the
        // general form), which is exact and numerically stable even when the output saturates.
        // E.g. sigmoid + BCE: dL/da = (a - y) / (a * (1 - a)) and da/dz = a * (1 - a), the
        // two factors cancel. Computed separately, a saturated output (a ~ 0 or 1) would give
        // a huge dL/da times a tiny da/dz, which loses precision or underflows to zero, and
        // the network would stop learning exactly when it is confidently wrong.
        // The loss decides which output activations it fuses with (IFusedOutputLoss).
        private static bool HasFusedOutputGradient(Layer layer, ILossFunction lossFunction)
        {
            return lossFunction is IFusedOutputLoss fusedLoss && fusedLoss.CanFuseWith(layer.OutputActivation);
        }

        // dL/dz of the output layer for a loss that HasFusedOutputGradient accepted (for the tests)
        internal static Matrix FusedOutputGradient(ILossFunction lossFunction, Matrix outputs, Matrix targets)
        {
            return ((IFusedOutputLoss)lossFunction).FusedOutputGradient(outputs, targets);
        }

        // For the serialization and tests
        internal Layer FirstLayer { get { return _layer; } }
        internal LossType LossType { get { return _lossType; } }
        internal OptimizerType OptimizerType { get { return _optimizerType; } }
        internal double LearningRate { get { return _learningRate; } }

        public NeuralNetwork Clone()
        {
            return WithLayerOptimizers(_layer.Clone(), _lossType, _optimizerType, _learningRate);
        }

        // Saves the architecture, the weights, the loss function and the optimizer settings
        // as JSON. The optimizer state (e.g. Adam moments) is not saved, a loaded network
        // continues training with a reset optimizer.
        public string ToJson()
        {
            return NetworkSerializer.ToJson(this);
        }

        // Throws InvalidDataException if the JSON is malformed or describes an invalid network
        public static NeuralNetwork FromJson(string json)
        {
            return NetworkSerializer.FromJson(json);
        }

        public void Save(string path)
        {
            File.WriteAllText(path, ToJson());
        }

        public static NeuralNetwork Load(string path)
        {
            return FromJson(File.ReadAllText(path));
        }

        public double[] Forward(double[] inputArray)
        {
            CheckLength(inputArray, _layer.NumberOfInputs, nameof(inputArray));

            var inputs = Matrix.ConvertToMatrix(inputArray);
            var outputs = _layer.Forward(inputs);
            return outputs.ConvertToArray();
        }

        // Number of epochs run by the last Train() call, less than the requested
        // epochs if the training stopped early because the cost converged
        public int LastTrainingEpochs { get; private set; }

        // Clears the optimizer state (e.g. Adam moments). Train() keeps the state between
        // calls, so training can be continued with further Train() calls.
        public void ResetOptimizer()
        {
            _layer.ResetOptimizer();
        }

        // Trains the network and returns the mean cost per sample of the last epoch.
        // dropout: probability of dropping a hidden node during training (Forward never drops).
        // batchSize: number of samples per parameter update; 0 means the whole training set
        // (full-batch gradient descent). Mini-batches are drawn from a reshuffled order every epoch.
        // gradientClipValue: if positive, the mean gradients are clipped element-wise to this value;
        // 0 turns clipping off, negative or NaN values throw.
        //
        // Background: training is gradient descent on the mean loss. One EPOCH is one pass
        // over the whole training set. For every sample: forward pass -> loss -> gradient of
        // the loss -> backpropagation, which accumulates the parameter gradients. After every
        // mini-batch the optimizer moves the parameters a small step against the mean
        // gradient (the direction in which the loss decreases fastest).
        // The batch size is a trade-off: the full batch gives the exact gradient but only one
        // update per epoch; small batches give a noisy estimate but many more updates, and
        // the noise can even help escape poor local minima. batchSize = 1 is the classic
        // stochastic gradient descent. Reshuffling every epoch makes the batches different,
        // so the network does not learn the order of the samples.
        public double Train(List<(double[] input, double[] target)> trainingData, int epochs, double dropout = 0.0, int batchSize = 0, double gradientClipValue = 0.0)
        {
            CheckTrainingData(trainingData, epochs, gradientClipValue);
            if (batchSize < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Batch size must not be negative.");
            }

            return TrainCore(trainingData, null, trainingData.Count, epochs, dropout, batchSize, gradientClipValue);
        }

        // Like Train with full-batch updates, but every sample's loss and gradient is scaled
        // by its weight (e.g. the importance-sampling weights of a prioritized replay buffer).
        // Returns the weighted mean cost of the last epoch, sum(w_i * L_i) / sum(w_i).
        // The parameter update follows the gradient of that same weighted mean, so only the
        // relative size of the weights matters. Weights must be finite and non-negative, and
        // at least one of them must be positive.
        public double TrainWeighted(List<(double[] input, double[] target, double weight)> trainingData, int epochs, double dropout = 0.0, double gradientClipValue = 0.0)
        {
            // Split into samples and weights, so both methods share TrainCore and its checks
            var samples = trainingData?.ConvertAll(s => (s.input, s.target));
            CheckTrainingData(samples, epochs, gradientClipValue);

            var weights = new double[trainingData.Count];
            double totalWeight = 0.0;
            for (var i = 0; i < weights.Length; i++)
            {
                double weight = trainingData[i].weight;
                if (!double.IsFinite(weight) || weight < 0.0)
                {
                    throw new ArgumentException($"Sample weights must be finite and non-negative, got {weight}.", $"{nameof(trainingData)}[{i}].weight");
                }
                weights[i] = weight;
                totalWeight += weight;
            }
            if (!Guard.IsPositiveFinite(totalWeight))
            {
                throw new ArgumentException("The sum of the sample weights must be positive and finite.", nameof(trainingData));
            }

            return TrainCore(samples, weights, totalWeight, epochs, dropout, 0, gradientClipValue);
        }

        // Checks the arguments shared by Train and TrainWeighted. Everything is checked before
        // training starts, so an invalid sample never leaves a half-trained network.
        private void CheckTrainingData(List<(double[] input, double[] target)> trainingData, int epochs, double gradientClipValue)
        {
            if (trainingData == null)
            {
                throw new ArgumentNullException(nameof(trainingData));
            }
            if (trainingData.Count == 0)
            {
                throw new ArgumentException("Training data must not be empty.", nameof(trainingData));
            }
            if (epochs < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(epochs), epochs, "Number of epochs must not be negative.");
            }
            Layer.CheckClipValue(gradientClipValue);
            CheckSamples(trainingData, nameof(trainingData), "target");
        }

        // Checks that every sample has one input per network input and one output-sized
        // vector (a target or an output gradient) per network output.
        // The parameter names identify the bad sample, e.g. "trainingData[3].target".
        private void CheckSamples(IList<(double[] input, double[] output)> samples, string name, string outputName)
        {
            for (var i = 0; i < samples.Count; i++)
            {
                CheckLength(samples[i].input, _layer.NumberOfInputs, $"{name}[{i}].input");
                CheckLength(samples[i].output, _layer.NetworkOutputs, $"{name}[{i}].{outputName}");
            }
        }

        // The training loop of Train and TrainWeighted, with already checked arguments.
        // weights: null for unweighted training (every weight is 1), otherwise one finite,
        // non-negative weight per sample with a positive sum. Every mean below, the cost and
        // the gradient of each mini-batch, is weighted the same way: sum(w_i * x_i) / sum(w_i).
        // Without weights that is the plain mean over the samples.
        // totalWeight: the sum of the weights (already checked), or the sample count without weights.
        // Internal for the tests: only they combine weights with mini-batches.
        internal double TrainCore(List<(double[] input, double[] target)> trainingData, double[] weights, double totalWeight, int epochs, double dropout, int batchSize, double gradientClipValue)
        {
            if (batchSize == 0 || batchSize > trainingData.Count)
            {
                batchSize = trainingData.Count;
            }

            double cost = 0.0;
            double? prevCost = null;
            LastTrainingEpochs = 0;

            // Indices into trainingData; shuffling these keeps the caller's list unchanged
            var order = new int[trainingData.Count];
            for (var i = 0; i < order.Length; i++)
            {
                order[i] = i;
            }

            for (var epoch = 0; epoch < epochs; epoch++)
            {
                cost = 0.0;

                if (batchSize < trainingData.Count)
                {
                    Shuffle(order);
                }

                for (var batchStart = 0; batchStart < order.Length; batchStart += batchSize)
                {
                    var batchEnd = Math.Min(batchStart + batchSize, order.Length);
                    double batchWeight = 0.0;

                    // Every sample adds its gradient to the layers' accumulators,
                    // the parameters are updated only once per mini-batch
                    for (var chunkStart = batchStart; chunkStart < batchEnd; chunkStart += CHUNK_SIZE)
                    {
                        var count = Math.Min(CHUNK_SIZE, batchEnd - chunkStart);
                        var start = chunkStart;
                        var inputs = Matrix.FromColumns(_layer.NumberOfInputs, count, j => trainingData[order[start + j]].input);
                        var targets = Matrix.FromColumns(_layer.NetworkOutputs, count, j => trainingData[order[start + j]].target);
                        var outputs = _layer.Forward(inputs, dropout);

                        for (var j = 0; j < count; j++)
                        {
                            double weight = weights != null ? weights[order[start + j]] : 1.0;

                            // A diverged network gives a NaN or infinite cost, which is returned
                            // to the caller (see note 4), not treated as an internal error
                            cost += _lossFunction.Function(outputs.Column(j), trainingData[order[start + j]].target) * weight;
                            batchWeight += weight;
                        }

                        // The partial derivative of the error with respect to actual output,
                        // or with respect to the output pre-activation if the gradient is fused
                        Matrix dError = _fusedOutputLoss != null
                            ? _fusedOutputLoss.FusedOutputGradient(outputs, targets)
                            : _lossFunction.Gradient(outputs, targets);
                        if (weights != null)
                        {
                            dError.ScaleColumns(j => weights[order[start + j]]);
                        }
                        _layer.Backpropagate(dError, _fusedOutputLoss != null);
                    }

                    // Optimize divides the accumulated sum by its "batch size". Without weights
                    // that is the sample count (the last mini-batch can be smaller than
                    // batchSize); with weights the total weight turns the sum into the weighted
                    // mean. A weighted mini-batch can have only zero weights (TrainWeighted
                    // checks the total, not every batch): its weighted mean is undefined, so
                    // there is no step, and its accumulated gradients are dropped.
                    if (batchWeight > 0.0)
                    {
                        _layer.Optimize(batchWeight, gradientClipValue);
                    }
                    else
                    {
                        _layer.ClearGradients();
                    }
                }

                cost /= totalWeight;
                LastTrainingEpochs++;

                // Early stopping if the cost has converged. Note: this checks the training cost
                // only, so it detects that training has stalled, not overfitting (which would
                // need a separate validation set).
                if (prevCost != null && Math.Abs(cost - prevCost.Value) < TOLERANCE)
                {
                    break;
                }

                prevCost = cost;
            }

            return cost;
        }

        // One optimizer step from caller-supplied gradients dL/da of the network output
        // (e.g. a policy gradient that has no target vector), averaged over the batch.
        // The loss function of the network is not used.
        public void TrainOnGradients(IList<(double[] input, double[] outputGradient)> batch, double gradientClipValue = 0.0)
        {
            if (batch == null)
            {
                throw new ArgumentNullException(nameof(batch));
            }
            if (batch.Count == 0)
            {
                return;
            }

            Layer.CheckClipValue(gradientClipValue);

            // Check every sample before backpropagating any of them: an exception halfway
            // through would leave the gradients of the earlier samples in the accumulators,
            // and they would be added to the next update
            CheckSamples(batch, nameof(batch), "outputGradient");

            for (var chunkStart = 0; chunkStart < batch.Count; chunkStart += CHUNK_SIZE)
            {
                var count = Math.Min(CHUNK_SIZE, batch.Count - chunkStart);
                var start = chunkStart;
                _layer.Forward(Matrix.FromColumns(_layer.NumberOfInputs, count, j => batch[start + j].input));
                _layer.Backpropagate(Matrix.FromColumns(_layer.NetworkOutputs, count, j => batch[start + j].outputGradient));
            }

            _layer.Optimize(batch.Count, gradientClipValue);
        }

        // Moves the parameters towards the source network by tau, see Layer.SoftUpdateFrom
        public void SoftUpdateFrom(NeuralNetwork source, double tau)
        {
            if (source == null)
            {
                throw new ArgumentNullException(nameof(source));
            }

            _layer.SoftUpdateFrom(source._layer, tau);
        }

        // All weights and biases in a flat array, see Layer.GetWeightsFlattened
        public double[] GetWeightsFlattened()
        {
            return _layer.GetWeightsFlattened();
        }

        // See Layer.SetWeightsFlattened, which also checks the arguments
        public void SetWeightsFlattened(double[] weights, ref int offset)
        {
            _layer.SetWeightsFlattened(weights, ref offset);
        }

        private static void CheckLength(double[] array, int expectedLength, string name)
        {
            if (array == null)
            {
                throw new ArgumentNullException(name);
            }
            if (array.Length != expectedLength)
            {
                throw new ArgumentException($"Expected {expectedLength} values, got {array.Length}.", name);
            }
        }

        // Fisher-Yates shuffle
        private static void Shuffle(int[] array)
        {
            for (var i = array.Length - 1; i > 0; i--)
            {
                var j = (int)(RandomGen.NextDouble() * (i + 1));
                (array[i], array[j]) = (array[j], array[i]);
            }
        }
    }
}
