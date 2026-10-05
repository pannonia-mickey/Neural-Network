using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace NeuralNetwork
{
    // Every property of the network is required, a missing property must not fall back to a
    // default value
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

    internal enum LayerType
    {
        DENSE,
        CONV2D,
        MAXPOOL2D,
        AVGPOOL2D,
        FLATTEN,
        BATCHNORM,
    };

    // The properties that a layer type needs are required for that type (see
    // NetworkSerializer.Validate), the others are absent. The properties are nullable so that
    // a missing one is noticed instead of silently becoming 0 or the first enum value.
    internal sealed class LayerModel
    {
        // Absent for a dense layer: the files of format versions 1 and 2 have only those
        public LayerType? Type { get; set; }
        public ActivationType? Activation { get; set; }
        // Weights[output][input]; for a convolution Weights[output channel][patch element],
        // the patch element is (input channel, ky, kx), see Conv2DLayer; for a batch
        // normalization Weights[feature][0] is the scale gamma and Bias[feature] the shift
        public double[][] Weights { get; set; }
        public double[] Bias { get; set; }
        // The inference statistics of a batch normalization, one value per feature. Not
        // parameters, but the output of a loaded network needs them.
        public double[] RunningMean { get; set; }
        public double[] RunningVariance { get; set; }
        // The shape of the input image of a convolution, pooling or flatten layer, and of a
        // batch normalization of an image (absent for one of a vector)
        public int? Channels { get; set; }
        public int? Height { get; set; }
        public int? Width { get; set; }
        public int? KernelSize { get; set; }
        public int? PoolSize { get; set; }
        public int? Stride { get; set; }
        public int? Padding { get; set; }
    }

    internal static class NetworkSerializer
    {
        // Version history:
        // 1: the original format
        // 2: adds the HUBER loss
        // 3: adds the layer types CONV2D and MAXPOOL2D (the layer property "Type")
        // 4: adds the layer types AVGPOOL2D, FLATTEN and BATCHNORM (with the layer
        //    properties RunningMean and RunningVariance)
        // A model is written with the oldest version that can represent it, so builds that
        // only know version 1 can still read every network that does not use the new
        // features, and reject the others with "Unsupported format version" instead of a
        // confusing parse error. Reading accepts every version up to FORMAT_VERSION.
        const int FORMAT_VERSION = 4;
        const int MIN_FORMAT_VERSION = 1;

        // The oldest format version that can represent the model
        private static int RequiredVersion(LossType loss, IEnumerable<LayerType> layerTypes)
        {
            var types = layerTypes.ToList();
            if (types.Any(type => type is LayerType.AVGPOOL2D or LayerType.FLATTEN or LayerType.BATCHNORM))
            {
                return 4;
            }
            if (types.Any(type => type != LayerType.DENSE))
            {
                return 3;
            }
            return loss == LossType.HUBER ? 2 : 1;
        }

        private static LayerType TypeOf(LayerModel layer)
        {
            return layer.Type ?? LayerType.DENSE;
        }

        private static readonly JsonSerializerOptions Options = new JsonSerializerOptions
        {
            WriteIndented = true,
            // Enums as names, numeric values are rejected
            Converters = { new JsonStringEnumConverter(allowIntegerValues: false) },
            // Keeps a diverged network (NaN or infinite weights) serializable
            NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
            // The properties a layer type does not use are left out
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        };

        public static string ToJson(NeuralNetwork network)
        {
            var layers = new List<LayerModel>();
            for (var layer = network.FirstLayer; layer != null; layer = layer.Next)
            {
                layers.Add(ToModel(layer));
            }

            var model = new NetworkModel
            {
                FormatVersion = RequiredVersion(network.LossType, layers.Select(TypeOf)),
                Loss = network.LossType,
                Optimizer = network.OptimizerType,
                LearningRate = network.LearningRate,
                Layers = layers,
            };

            return JsonSerializer.Serialize(model, Options);
        }

        private static LayerModel ToModel(Layer layer)
        {
            switch (layer)
            {
                case DenseLayer dense:
                    return new LayerModel
                    {
                        Activation = dense.ActivationType,
                        Weights = ToJagged(dense.Weights),
                        Bias = dense.Bias.ConvertToArray(),
                    };
                case Conv2DLayer conv:
                    return new LayerModel
                    {
                        Type = LayerType.CONV2D,
                        Activation = conv.ActivationType,
                        Weights = ToJagged(conv.Weights),
                        Bias = conv.Bias.ConvertToArray(),
                        Channels = conv.InputShape.Channels,
                        Height = conv.InputShape.Height,
                        Width = conv.InputShape.Width,
                        KernelSize = conv.KernelSize,
                        Stride = conv.Stride,
                        Padding = conv.Padding,
                    };
                case MaxPool2DLayer pool:
                    return PoolModel(LayerType.MAXPOOL2D, pool);
                case AvgPool2DLayer pool:
                    return PoolModel(LayerType.AVGPOOL2D, pool);
                case FlattenLayer flatten:
                    return new LayerModel
                    {
                        Type = LayerType.FLATTEN,
                        Channels = flatten.InputShape.Channels,
                        Height = flatten.InputShape.Height,
                        Width = flatten.InputShape.Width,
                    };
                case BatchNormLayer norm:
                    return new LayerModel
                    {
                        Type = LayerType.BATCHNORM,
                        Activation = norm.ActivationType,
                        Weights = ToJagged(norm.Weights),
                        Bias = norm.Bias.ConvertToArray(),
                        RunningMean = norm.RunningMean,
                        RunningVariance = norm.RunningVariance,
                        // A vector has no image shape
                        Channels = norm.IsImage ? norm.InputShape.Channels : null,
                        Height = norm.IsImage ? norm.InputShape.Height : null,
                        Width = norm.IsImage ? norm.InputShape.Width : null,
                    };
                default:
                    throw new NotSupportedException($"Serializing a {layer.GetType().Name} is not supported.");
            }
        }

        private static LayerModel PoolModel(LayerType type, Pool2DLayer pool)
        {
            return new LayerModel
            {
                Type = type,
                Channels = pool.InputShape.Channels,
                Height = pool.InputShape.Height,
                Width = pool.InputShape.Width,
                PoolSize = pool.PoolSize,
                Stride = pool.Stride,
            };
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
                    var layer = BuildLayer(model.Layers[i], model, next);
                    var problem = next == null ? null : Layer.CheckFollows(layer, next);
                    if (problem != null)
                    {
                        throw new InvalidDataException($"Layer {i + 1}: {problem}");
                    }
                    next = layer;
                }

                return NeuralNetwork.WithLayerOptimizers(next, model.Loss, model.Optimizer, model.LearningRate);
            }
            catch (ArgumentException e)
            {
                // E.g. an invalid learning rate or a shape the layer does not accept
                throw new InvalidDataException("The neural network JSON describes an invalid network: " + e.Message, e);
            }
        }

        // The model has been validated: the properties its layer type needs are present
        private static Layer BuildLayer(LayerModel layerModel, NetworkModel model, Layer next)
        {
            switch (TypeOf(layerModel))
            {
                case LayerType.DENSE:
                {
                    var (weights, bias, optimizer) = BuildParameters(layerModel, model);
                    return new DenseLayer(weights, bias, layerModel.Activation.Value, optimizer, next);
                }
                case LayerType.CONV2D:
                {
                    var (weights, bias, optimizer) = BuildParameters(layerModel, model);
                    var inputShape = new ImageShape(layerModel.Channels.Value, layerModel.Height.Value, layerModel.Width.Value);
                    return new Conv2DLayer(inputShape, layerModel.KernelSize.Value, layerModel.Stride.Value, layerModel.Padding.Value,
                                           weights, bias, layerModel.Activation.Value, optimizer, next);
                }
                case LayerType.MAXPOOL2D:
                    return new MaxPool2DLayer(ImageShapeOf(layerModel), layerModel.PoolSize.Value, layerModel.Stride.Value, next);
                case LayerType.AVGPOOL2D:
                    return new AvgPool2DLayer(ImageShapeOf(layerModel), layerModel.PoolSize.Value, layerModel.Stride.Value, next);
                case LayerType.FLATTEN:
                    return new FlattenLayer(ImageShapeOf(layerModel), next);
                case LayerType.BATCHNORM:
                {
                    var (weights, bias, optimizer) = BuildParameters(layerModel, model);
                    // Without an image shape the layer normalizes a vector with one scale per feature
                    bool isImage = layerModel.Channels != null;
                    var shape = isImage ? ImageShapeOf(layerModel) : new ImageShape(weights.Rows, 1, 1);
                    return new BatchNormLayer(shape, isImage, weights, bias, layerModel.RunningMean, layerModel.RunningVariance,
                                              layerModel.Activation.Value, optimizer, next);
                }
                default:
                    throw new InvalidDataException($"Unknown layer type {TypeOf(layerModel)}.");
            }
        }

        private static ImageShape ImageShapeOf(LayerModel layerModel)
        {
            return new ImageShape(layerModel.Channels.Value, layerModel.Height.Value, layerModel.Width.Value);
        }

        private static (Matrix weights, Matrix bias, IOptimizer optimizer) BuildParameters(LayerModel layerModel, NetworkModel model)
        {
            var weights = Matrix.Create(ToRectangular(layerModel.Weights));
            var bias = Matrix.ConvertToMatrix(layerModel.Bias);
            var optimizer = OptimizerFactory.Get(model.Optimizer, weights.Columns, weights.Rows, model.LearningRate);
            return (weights, bias, optimizer);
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
            if (model.Layers == null || model.Layers.Count == 0)
            {
                throw new InvalidDataException("The neural network has no layers.");
            }
            if (model.Layers.Any(layer => layer == null))
            {
                throw new InvalidDataException("The neural network has an empty layer entry.");
            }

            int requiredVersion = RequiredVersion(model.Loss, model.Layers.Select(TypeOf));
            if (model.FormatVersion < requiredVersion)
            {
                throw new InvalidDataException($"This network needs format version {requiredVersion} (loss {model.Loss} or its layer types), the file has version {model.FormatVersion}.");
            }

            for (int i = 0; i < model.Layers.Count; i++)
            {
                var layer = model.Layers[i];
                switch (TypeOf(layer))
                {
                    case LayerType.DENSE:
                        ValidateParameters(i, layer);
                        break;
                    case LayerType.CONV2D:
                        ValidateParameters(i, layer);
                        RequireProperties(i, "convolution", (nameof(layer.Channels), layer.Channels), (nameof(layer.Height), layer.Height),
                                          (nameof(layer.Width), layer.Width), (nameof(layer.KernelSize), layer.KernelSize),
                                          (nameof(layer.Stride), layer.Stride), (nameof(layer.Padding), layer.Padding));
                        break;
                    case LayerType.MAXPOOL2D:
                    case LayerType.AVGPOOL2D:
                        RequireProperties(i, "pooling", (nameof(layer.Channels), layer.Channels), (nameof(layer.Height), layer.Height),
                                          (nameof(layer.Width), layer.Width), (nameof(layer.PoolSize), layer.PoolSize),
                                          (nameof(layer.Stride), layer.Stride));
                        break;
                    case LayerType.FLATTEN:
                        RequireProperties(i, "flatten", (nameof(layer.Channels), layer.Channels), (nameof(layer.Height), layer.Height),
                                          (nameof(layer.Width), layer.Width));
                        break;
                    case LayerType.BATCHNORM:
                        ValidateBatchNorm(i, layer);
                        break;
                }
            }
        }

        private static void RequireProperties(int index, string kind, params (string name, int? value)[] properties)
        {
            foreach (var (name, value) in properties)
            {
                if (value == null)
                {
                    throw new InvalidDataException($"Layer {index} is a {kind} layer without the property {name}.");
                }
            }
        }

        private static void ValidateBatchNorm(int index, LayerModel layer)
        {
            ValidateParameters(index, layer);

            var features = layer.Weights.Length;
            if (layer.Weights[0].Length != 1)
            {
                throw new InvalidDataException($"Layer {index} is a batch normalization layer with {layer.Weights[0].Length} scale values per feature, expected 1.");
            }
            if (layer.RunningMean == null || layer.RunningMean.Length != features)
            {
                throw new InvalidDataException($"Layer {index} has {layer.RunningMean?.Length ?? 0} running means, expected {features}.");
            }
            if (layer.RunningVariance == null || layer.RunningVariance.Length != features)
            {
                throw new InvalidDataException($"Layer {index} has {layer.RunningVariance?.Length ?? 0} running variances, expected {features}.");
            }
            if (layer.RunningVariance.Any(variance => variance < 0.0))
            {
                throw new InvalidDataException($"Layer {index} has a negative running variance.");
            }

            // The image shape is all or nothing: a vector has none, an image all three
            int shapeProperties = new[] { layer.Channels, layer.Height, layer.Width }.Count(value => value != null);
            if (shapeProperties != 0 && shapeProperties != 3)
            {
                throw new InvalidDataException($"Layer {index} is a batch normalization layer with only some of Channels, Height and Width.");
            }
        }

        // The activation, the weights and the bias of a layer that has parameters
        private static void ValidateParameters(int index, LayerModel layer)
        {
            var weights = layer.Weights;

            if (layer.Activation == null)
            {
                throw new InvalidDataException($"Layer {index} has no activation.");
            }
            if (weights == null || weights.Length == 0 || weights[0] == null || weights[0].Length == 0)
            {
                throw new InvalidDataException($"Layer {index} has no weights.");
            }
            foreach (var row in weights)
            {
                if (row == null || row.Length != weights[0].Length)
                {
                    throw new InvalidDataException($"Layer {index} has a non-rectangular weight matrix.");
                }
            }
            if (layer.Bias == null || layer.Bias.Length != weights.Length)
            {
                throw new InvalidDataException($"Layer {index} has {layer.Bias?.Length ?? 0} bias values, expected {weights.Length}.");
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
