using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace NeuralNetwork
{
    class Program
    {
        // Learns XOR, the classic example of a problem that is not linearly separable: no
        // single straight line separates {(0,0), (1,1)} from {(1,0), (0,1)}, so a network
        // without hidden layers (a single linear classifier) cannot solve it. The hidden
        // layers with non-linear activations learn a new representation of the inputs in
        // which the two classes become separable.
        // XOR is treated as a 2-class classification: the targets are one-hot vectors,
        // [1, 0] = "XOR is 1", [0, 1] = "XOR is 0". The softmax output gives the predicted
        // probability of each class, the larger one is the prediction.
        static void Main(string[] args)
        {
            NeuralNetwork neuralNetwork = new NeuralNetwork(
                new DenseLayer(2, ActivationType.LEAKY_RELU, 4)
                 .AddLayer(ActivationType.LEAKY_RELU, 8)
                 .AddLayer(ActivationType.SOFTMAX, 2),
                LossType.MULTICLASS_CROSS_ENTROPY,
                OptimizerType.ADAM,
                // The default Adam learning rate (0.001) is too slow for 1000 full-batch epochs
                learningRate: 0.01
            );

            var trainingData = new List<(double[] input, double[] target)>
            {
                (new double[] { 0, 0 }, new double[] { 0, 1 }),
                (new double[] { 1, 0 }, new double[] { 1, 0 }),
                (new double[] { 0, 1 }, new double[] { 1, 0 }),
                (new double[] { 1, 1 }, new double[] { 0, 1 }),
            };

            const int epochs = 1000;
            Stopwatch watch = Stopwatch.StartNew();
            var cost = neuralNetwork.Train(trainingData, epochs);
            watch.Stop();

            Console.WriteLine("Cost: " + cost);
            if (neuralNetwork.LastTrainingEpochs < epochs)
            {
                Console.WriteLine($"Early stop after {neuralNetwork.LastTrainingEpochs} epochs");
            }
            Console.WriteLine($"Training elapsed time: {watch.ElapsedMilliseconds} ms");

            foreach (var (input, _) in trainingData)
            {
                var predict = neuralNetwork.Forward(input);
                Console.WriteLine($"[{string.Join(", ", input)}] -> [{string.Join(", ", predict)}]");
            }
        }
    }
}
