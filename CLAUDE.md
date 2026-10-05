# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

.NET 9. The solution is `NeuralNetwork.slnx` (root console project + xUnit test project).

```bash
dotnet build NeuralNetwork.slnx
dotnet run --project NeuralNetwork.csproj          # XOR demo in Program.cs
dotnet test NeuralNetwork.slnx
dotnet test NeuralNetwork.slnx --filter "FullyQualifiedName~GradientTests"            # one class
dotnet test NeuralNetwork.slnx --filter "FullyQualifiedName~GradientTests.MethodName" # one test
```

## Layout quirks

- The library project `NeuralNetwork.csproj` sits at the repo root (it's an `Exe`, with `Program.cs` as the demo); its sources are in `NeuralNetwork/`. The test project lives in `NeuralNetwork.Tests/`, and the root csproj excludes it via `DefaultItemExcludes`. If you add another subproject, exclude it the same way.
- `InternalsVisibleTo NeuralNetwork.Tests`: tests use `internal` members (`FirstLayer`, `DropoutMask`, `Optimizer`, `OutputActivation`, the concrete activation/loss/optimizer classes). `Weights`, `Bias`, `Optimizer` and `ActivationType` belong to `DenseLayer`, tests reach them through `layer.AsDense()` (`TestHelpers.cs`). Most internal accessors exist only for serialization or tests, and they're commented that way.
- The class `NeuralNetwork.NeuralNetwork` has the same name as its namespace. Tests alias it as `using NN = NeuralNetwork.NeuralNetwork;`.

## Architecture

- **Layers are a singly linked list.** The first `Layer` represents the whole network. `Forward`, `Backpropagate`, `Optimize`, `SetOptimizer`, `Clone`, `SoftUpdateFrom` and `Get/SetWeightsFlattened` all recurse through `_next`. `AddLayer` appends a dense layer to the tail and returns the *first* layer, so calls chain: `new DenseLayer(in, act, out).AddLayer(act, out)...`. Code that walks the layers externally uses `for (l = first; l != null; l = l.Next)` (see `Serialization.cs`).
- **`Layer` is the abstract base, `DenseLayer` the only concrete type so far.** `Layer.cs` owns what every layer type shares: the chain, dropout between layers (mask, scaling), the parameter-version check that rejects stale caches, the accumulated sample count, Polyak averaging and the flattened-weights layout. A concrete layer implements only its own math through the `private protected` hooks: `ForwardCore`, `BackwardCore`, `OptimizeCore`, `CaptureCache`/`RestoreCache`, `OwnParameterBlocks`, `CloneCore`, `HasSameArchitectureAs` and so on. They are `private protected`, so only this assembly can add layer types. Weights, bias, optimizer and the gradient accumulators live in `DenseLayer`, not in the base; a layer without parameters returns no parameter blocks and does nothing in `OptimizeCore`.
- **Column-vector convention:** a layer computes `a = f(W·x + b)`, where W is `(outputs × inputs)` and each sample is an `(n × 1)` `Matrix`. A mini-batch is one `(n × B)` matrix with one sample per column: everything in `Layer.Forward`/`Backpropagate`, the activations (softmax normalizes per column) and the loss gradients must work column by column. `Matrix` is row-major over a flat `double[]` (`Data`). Inside `Matrix`, `operator *` between matrices is the **element-wise** (Hadamard) product; matrix multiplication is `Matrix.Dot`, `DotTransposeA` or `AddDotTransposeB`.
- **Training flow** (`NeuralNetwork.Train`): each mini-batch goes through the layers in chunks of up to `CHUNK_SIZE` samples (columns). `Forward` caches x, z and a in every layer, then `Backpropagate` *accumulates* dW and db summed over the columns, then `Optimize(batchSize)` divides by the batch size, optionally clips, steps the per-layer optimizer and clears the accumulators. Training stops early when the epoch cost changes by less than `1e-8`. `TrainWeighted` (sample weights) and `TrainOnGradients` (caller-supplied dL/da, e.g. policy gradients) are variants of the same flow. `SoftUpdateFrom` (Polyak averaging), `Clone` and flattened weights also exist for RL-style use.
- **Fused output gradient:** for SOFTMAX + MULTICLASS_CROSS_ENTROPY and SIGMOID + BINARY_CROSS_ENTROPY, the network passes `aL − y` as dL/dz and `Backpropagate(..., outputErrorIsPreActivation: true)` skips the output activation's derivative. The loss owns the pairing: it implements `IFusedOutputLoss` (`CanFuseWith` + `FusedOutputGradient`), and `HasFusedOutputGradient` only asks it. A new pairing with a simplified gradient goes there.
- **Activations** (`IActivation`: `Function`, `Backward(input, output, outputError)`, `InitialWeight`): element-wise activations derive from `ElementwiseActivation` and implement only `Gradient`, which takes the activation **output** a (not z), even where the lambda parameter is named `z`. Activations whose derivative needs z or a full Jacobian (softmax, GELU) implement `IActivation` directly. Each activation picks its weight initialization via `InitialWeight`: Glorot for sigmoid, tanh and softmax; He for everything else (the `ElementwiseActivation` default).
- **Factories:** `ActivationFactory`, `LossFunctionFactory` and `OptimizerFactory` map enum → implementation. Adding a type means updating the enum, the factory switch and, because enums serialize by name, the JSON format too. Each layer has its own `IOptimizer` instance, since the state has the parameters' shape. The default learning rate is 0.001 for Adam and 0.075 otherwise.
- **Serialization** (`Serialization.cs`): JSON with `FORMAT_VERSION`, enums as strings, NaN/Infinity allowed. Optimizer *state* is not saved. `FromJson` validates and throws `InvalidDataException`.
- **Performance:** the matrix products in `Matrix` use `Vector<double>` SIMD. Multi-column products go through the register-blocked `AddProduct` kernel (FMA); the column-vector paths are memory-bound. `RunRanges` parallelizes above `PARALLEL_THRESHOLD_VECTOR` / `PARALLEL_THRESHOLD_BLOCKED` multiply-adds. Results are deterministic but not bitwise equal to a naive loop, so compare products with a tolerance.
- **Randomness** goes through `RandomGen` (thread-local `Random`). `RandomGen.SetSeed` is global, so the test assembly disables parallelization (`TestHelpers.cs`). Keep that in mind when adding seeded tests.

## Testing conventions

- `TestHelpers.MaxGradientError` checks backprop against central finite differences, using reference losses that are independent of `LossFunction.cs`. Use it for any change to activations, losses or backprop.
- `TestHelpers.CreateXorNetwork` and `XorOneHot` are the standard training fixtures.

## Code style

Explanatory "Background:" comments describe the math (chain rule, initialization, dropout, etc.) next to the code. Keep them accurate when you change behavior, and match their density in new code.
