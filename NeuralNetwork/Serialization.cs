using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace NeuralNetwork
{
    // Every property is required, a missing property must not fall back to a default value
    internal sealed class NetworkModel
    {
        [JsonRequired]
        public int FormatVersion { get; set; }
        [JsonRequired]
        public LossType Loss { get; set; }
        [JsonRequired]
        public OptimizerType Optimizer { get; set; }
        [JsonRequired]
        public double LearningRate { get; set; }
        [JsonRequired]
        public List<LayerModel> Layers { get; set; }
    }

    internal sealed class LayerModel
    {
        [JsonRequired]
        public ActivationType Activation { get; set; }
        // Weights[output][input]
        [JsonRequired]
        public double[][] Weights { get; set; }
        [JsonRequired]
        public double[] Bias { get; set; }
    }

    internal static class NetworkSerializer
    {
        // Version history:
        // 1: the original format
        // 2: adds the HUBER loss
        // A model is written with the oldest version that can represent it, so builds that
        // only know version 1 can still read every network that does not use the new
        // features, and reject the others with "Unsupported format version" instead of a
        // confusing parse error. Reading accepts every version up to FORMAT_VERSION.
        const int FORMAT_VERSION = 2;
        const int MIN_FORMAT_VERSION = 1;

        // The oldest format version that can represent the model
        private static int RequiredVersion(LossType loss)
        {
            return loss == LossType.HUBER ? 2 : 1;
        }

        private static readonly JsonSerializerOptions Options = new JsonSerializerOptions
        {
            WriteIndented = true,
            // Enums as names, numeric values are rejected
            Converters = { new JsonStringEnumConverter(allowIntegerValues: false) },
            // Keeps a diverged network (NaN or infinite weights) serializable
            NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
        };

        public static string ToJson(NeuralNetwork network)
        {
            var model = new NetworkModel
            {
                FormatVersion = RequiredVersion(network.LossType),
                Loss = network.LossType,
                Optimizer = network.OptimizerType,
                LearningRate = network.LearningRate,
                Layers = new List<LayerModel>(),
            };

            for (var layer = network.FirstLayer; layer != null; layer = layer.Next)
            {
                // The format describes dense layers only so far
                if (layer is not DenseLayer dense)
                {
                    throw new NotSupportedException($"Serializing a {layer.GetType().Name} is not supported.");
                }

                model.Layers.Add(new LayerModel
                {
                    Activation = dense.ActivationType,
                    Weights = ToJagged(dense.Weights),
                    Bias = dense.Bias.ConvertToArray(),
                });
            }

            return JsonSerializer.Serialize(model, Options);
        }

        public static NeuralNetwork FromJson(string json)
        {
            if (json == null)
            {
                throw new ArgumentNullException(nameof(json));
            }

            NetworkModel model;
            try
            {
                model = JsonSerializer.Deserialize<NetworkModel>(json, Options);
            }
            catch (JsonException e)
            {
                throw new InvalidDataException("The neural network JSON is malformed: " + e.Message, e);
            }

            Validate(model);

            try
            {
                // Build the layers from the output layer backwards, each layer links to the next one
                Layer next = null;
                for (int i = model.Layers.Count - 1; i >= 0; i--)
                {
                    var layerModel = model.Layers[i];
                    var weights = Matrix.Create(ToRectangular(layerModel.Weights));
                    var bias = Matrix.ConvertToMatrix(layerModel.Bias);
                    var optimizer = OptimizerFactory.Get(model.Optimizer, weights.Columns, weights.Rows, model.LearningRate);
                    next = new DenseLayer(weights, bias, layerModel.Activation, optimizer, next);
                }

                return NeuralNetwork.WithLayerOptimizers(next, model.Loss, model.Optimizer, model.LearningRate);
            }
            catch (ArgumentException e)
            {
                // E.g. an invalid learning rate
                throw new InvalidDataException("The neural network JSON describes an invalid network: " + e.Message, e);
            }
        }

        private static void Validate(NetworkModel model)
        {
            if (model == null)
            {
                throw new InvalidDataException("The neural network JSON is empty.");
            }
            if (model.FormatVersion < MIN_FORMAT_VERSION || model.FormatVersion > FORMAT_VERSION)
            {
                throw new InvalidDataException($"Unsupported format version {model.FormatVersion}, expected {MIN_FORMAT_VERSION} to {FORMAT_VERSION}.");
            }
            if (model.FormatVersion < RequiredVersion(model.Loss))
            {
                throw new InvalidDataException($"Loss {model.Loss} needs format version {RequiredVersion(model.Loss)}, the file has version {model.FormatVersion}.");
            }
            if (model.Layers == null || model.Layers.Count == 0)
            {
                throw new InvalidDataException("The neural network has no layers.");
            }

            int? previousOutputs = null;
            for (int i = 0; i < model.Layers.Count; i++)
            {
                var layer = model.Layers[i];
                var weights = layer?.Weights;

                if (weights == null || weights.Length == 0 || weights[0] == null || weights[0].Length == 0)
                {
                    throw new InvalidDataException($"Layer {i} has no weights.");
                }
                foreach (var row in weights)
                {
                    if (row == null || row.Length != weights[0].Length)
                    {
                        throw new InvalidDataException($"Layer {i} has a non-rectangular weight matrix.");
                    }
                }
                if (layer.Bias == null || layer.Bias.Length != weights.Length)
                {
                    throw new InvalidDataException($"Layer {i} has {layer.Bias?.Length ?? 0} bias values, expected {weights.Length}.");
                }
                if (previousOutputs != null && weights[0].Length != previousOutputs)
                {
                    throw new InvalidDataException($"Layer {i} has {weights[0].Length} inputs, but the previous layer has {previousOutputs} outputs.");
                }

                previousOutputs = weights.Length;
            }
        }

        private static double[][] ToJagged(Matrix matrix)
        {
            var array = new double[matrix.Rows][];
            for (int row = 0; row < matrix.Rows; row++)
            {
                array[row] = new double[matrix.Columns];
                for (int col = 0; col < matrix.Columns; col++)
                {
                    array[row][col] = matrix[row, col];
                }
            }
            return array;
        }

        // Expects a non-empty rectangular array (checked by Validate)
        private static double[,] ToRectangular(double[][] array)
        {
            var result = new double[array.Length, array[0].Length];
            for (int row = 0; row < array.Length; row++)
            {
                for (int col = 0; col < array[0].Length; col++)
                {
                    result[row, col] = array[row][col];
                }
            }
            return result;
        }
    }
}
