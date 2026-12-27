import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// The layers VGGT-mu is made of, as pieces of an MPSGraph whose weights are inputs.
final class Builder {
    struct Input { var name: String; var tensor: MPSGraphTensor; var shape: [Int]; var isWeight: Bool }

    let graph = MPSGraph()
    /// Type of weights and matrix products. Sums of tokens and normalization always use 32 bits.
    let type: MPSDataType
    private(set) var inputs: [Input] = []

    init(type: MPSDataType) { self.type = type }

    func input(_ name: String, _ shape: [Int], _ type: MPSDataType) -> MPSGraphTensor { add(name, shape, type, isWeight: false) }

    func weight(_ name: String, _ shape: [Int]) -> MPSGraphTensor {
        inputs.first { $0.isWeight && $0.name == name }?.tensor ?? add(name, shape, type, isWeight: true)
    }

    private func add(_ name: String, _ shape: [Int], _ type: MPSDataType, isWeight: Bool) -> MPSGraphTensor {
        let tensor = graph.placeholder(shape: shape.ns, dataType: type, name: name)
        inputs.append(Input(name: name, tensor: tensor, shape: shape, isWeight: isWeight))
        return tensor
    }

    func cast(_ x: MPSGraphTensor) -> MPSGraphTensor { x.dataType == type ? x : graph.cast(x, to: type, name: nil) }
    func full(_ x: MPSGraphTensor) -> MPSGraphTensor { x.dataType == .float32 ? x : graph.cast(x, to: .float32, name: nil) }

    func linear(_ x: MPSGraphTensor, _ name: String, _ from: Int, _ to: Int, bias: Bool = true) -> MPSGraphTensor {
        let matrix = graph.transpose(weight(name + ".weight", [to, from]), permutation: [1, 0], name: nil)
        let product = graph.matrixMultiplication(primary: x, secondary: matrix, name: nil)
        return bias ? graph.addition(product, weight(name + ".bias", [to]), name: nil) : product
    }

    /// Exact GELU, x * (1 + erf(x / sqrt 2)) / 2, not the tanh approximation.
    func gelu(_ x: MPSGraphTensor) -> MPSGraphTensor {
        let scaled = graph.multiplication(x, graph.constant(0.5.squareRoot(), dataType: x.dataType), name: nil)
        let gate = graph.multiplication(graph.addition(graph.erf(with: scaled, name: nil), graph.constant(1, dataType: x.dataType), name: nil),
                                        graph.constant(0.5, dataType: x.dataType), name: nil)
        return graph.multiplication(x, gate, name: nil)
    }

    /// Zero mean and unit variance over the last dimension.
    func normalize(_ x: MPSGraphTensor, epsilon: Float) -> MPSGraphTensor {
        let axis = [NSNumber(value: x.shape!.count - 1)]
        return graph.normalize(x, mean: graph.mean(of: x, axes: axis, name: nil), variance: graph.variance(of: x, axes: axis, name: nil),
                               gamma: nil, beta: nil, epsilon: epsilon, name: nil)
    }

    func norm(_ x: MPSGraphTensor, _ name: String, epsilon: Float) -> MPSGraphTensor {
        let size = x.shape!.last!.intValue
        let scaled = graph.multiplication(normalize(full(x), epsilon: epsilon), full(weight(name + ".weight", [size])), name: nil)
        return graph.addition(scaled, full(weight(name + ".bias", [size])), name: nil)
    }

    /// What each square of `patch` pixels of [images, height, width, RGBA] looks like, as [images, patches, dim].
    func patches(_ pixels: MPSGraphTensor, _ name: String, dim: Int, patch: Int) -> MPSGraphTensor {
        // Bytes become the normalized RGB that the networks were trained on.
        func color(_ values: [Float]) -> MPSGraphTensor { graph.constant(values.withUnsafeBytes { Data($0) }, shape: [1, 1, 1, 3], dataType: .float32) }
        let rgb = full(graph.sliceTensor(pixels, dimension: 3, start: 0, length: 3, name: nil)), shape = pixels.shape!.map(\.intValue)
        let image = graph.division(graph.subtraction(rgb, color([0.485, 0.456, 0.406].map { $0 * 255 }), name: nil), color([0.229, 0.224, 0.225].map { $0 * 255 }), name: nil)
        let convolution = MPSGraphConvolution2DOpDescriptor(strideInX: patch, strideInY: patch, dilationRateInX: 1, dilationRateInY: 1, groups: 1,
                                                            paddingStyle: .explicit, dataLayout: .NHWC, weightsLayout: .OIHW)!
        let x = graph.convolution2D(cast(image), weights: weight(name + ".weight", [dim, 3, patch, patch]), descriptor: convolution, name: nil)
        return graph.addition(graph.reshape(x, shape: [shape[0], shape[1] / patch * (shape[2] / patch), dim].ns, name: nil), weight(name + ".bias", [dim]), name: nil)
    }

    /// Which patches the tokens after the first `special` are, for turning queries and keys by their position.
    struct Turn: Hashable {
        var rows: Int, columns: Int, special: Int
    }

    /// Queries, keys and values as [batch, heads, tokens, size].
    func queries(_ x: MPSGraphTensor, _ shape: [Int], prefix: String = "", epsilon: Float, heads: Int,
                 normalized: Bool, turn: Turn?) -> (MPSGraphTensor, MPSGraphTensor, MPSGraphTensor) {
        let (batch, tokens, dim) = (shape[0], shape[1], shape[2]), size = dim / heads
        let all = linear(cast(norm(x, prefix + "norm1", epsilon: epsilon)), prefix + "attn.qkv", dim, 3 * dim)
        let split = graph.reshape(all, shape: [batch, tokens, 3, heads, size].ns, name: nil)
        func part(_ i: Int) -> MPSGraphTensor {
            let one = graph.reshape(graph.sliceTensor(split, dimension: 2, start: i, length: 1, name: nil), shape: [batch, tokens, heads, size].ns, name: nil)
            return graph.transpose(one, permutation: [0, 2, 1, 3], name: nil)
        }
        var q = part(0), k = part(1)
        if normalized { (q, k) = (norm(q, prefix + "attn.q_norm", epsilon: 1e-5), norm(k, prefix + "attn.k_norm", epsilon: 1e-5)) }
        if let turn { (q, k) = (rotate(full(q), turn, size), rotate(full(k), turn, size)) }
        return (cast(q), cast(k), part(2))
    }

    /// 2D rotary embedding: half of the features turn with the row, the others with the column. Positions run from -1 to 1 along
    /// the longer side. Special tokens stay as they are.
    private func rotate(_ x: MPSGraphTensor, _ grid: Turn, _ size: Int) -> MPSGraphTensor {
        let quarter = size / 4, longer = Double(max(grid.rows, grid.columns))
        var angles = [Double](repeating: 0, count: grid.special * size)
        for patch in 0..<grid.rows * grid.columns {
            var half: [Double] = []
            for place in [patch / grid.columns, patch % grid.columns] {
                let position: Double = 2 * (Double(place) + 0.5) / longer - 1
                for i in 0..<quarter { half.append(2 * .pi * position / pow(100, Double(i) / Double(quarter))) }
            }
            angles += half + half
        }
        func constant(_ values: [Double]) -> MPSGraphTensor {
            graph.constant(values.map { Float($0) }.withUnsafeBytes { Data($0) }, shape: [1, 1, values.count / size, size].ns, dataType: .float32)
        }
        func half(_ i: Int) -> MPSGraphTensor { graph.sliceTensor(x, dimension: 3, start: i * size / 2, length: size / 2, name: nil) }
        let turned = graph.concatTensors([graph.negative(with: half(1), name: nil), half(0)], dimension: 3, name: nil)
        return graph.addition(graph.multiplication(x, constant(angles.map { cos($0) }), name: nil), graph.multiplication(turned, constant(angles.map { sin($0) }), name: nil), name: nil)
    }

    /// The rest of a block after attention: output projection, then the two-layer network. `gates` are 3 * dim factors for what
    /// attention adds, what the network adds, and the result.
    func finish(_ x: MPSGraphTensor, attention: MPSGraphTensor, prefix: String = "", dim: Int, epsilon: Float, gates: MPSGraphTensor? = nil) -> MPSGraphTensor {
        func gated(_ x: MPSGraphTensor, _ i: Int) -> MPSGraphTensor {
            gates.map { graph.multiplication(x, graph.sliceTensor($0, dimension: 0, start: i * dim, length: dim, name: nil), name: nil) } ?? x
        }
        func add(_ x: MPSGraphTensor, _ change: MPSGraphTensor, _ scale: String, _ gate: Int) -> MPSGraphTensor {
            graph.addition(x, gated(graph.multiplication(full(change), full(weight(prefix + scale + ".gamma", [dim])), name: nil), gate), name: nil)
        }
        let y = add(x, linear(attention, prefix + "attn.proj", dim, dim), "ls1", 0)
        let hidden = gelu(linear(cast(norm(y, prefix + "norm2", epsilon: epsilon)), prefix + "mlp.fc1", dim, 4 * dim))
        return gated(add(y, linear(hidden, prefix + "mlp.fc2", 4 * dim, dim), "ls2", 1), 2)
    }

    /// A whole transformer block with attention inside each batch entry.
    func block(_ x: MPSGraphTensor, _ shape: [Int], prefix: String, epsilon: Float, heads: Int, normalized: Bool = false, turn: Turn? = nil,
               gates: MPSGraphTensor? = nil) -> MPSGraphTensor {
        let (q, k, v) = queries(x, shape, prefix: prefix, epsilon: epsilon, heads: heads, normalized: normalized, turn: turn)
        let mixed = graph.scaledDotProductAttention(query: q, key: k, value: v, mask: nil, scale: 1 / Float(shape[2] / heads).squareRoot(), name: nil)
        let flat = graph.reshape(graph.transpose(mixed, permutation: [0, 2, 1, 3], name: nil), shape: shape.ns, name: nil)
        return finish(x, attention: flat, prefix: prefix, dim: shape[2], epsilon: epsilon, gates: gates)
    }
}

/// A compiled graph that reads and writes ranges of Metal buffers.
final class Program {
    typealias Weight = (_ name: String, _ shape: [Int], _ type: MPSDataType) throws -> (buffer: MTLBuffer, offset: Int)

    private let executable: MPSGraphExecutable
    private let inputs: [Builder.Input]
    private let outputs: [(name: String, tensor: MPSGraphTensor)]
    private let weight: Weight

    init(_ builder: Builder, outputs named: [String: MPSGraphTensor], device: MTLDevice, weight: @escaping Weight) {
        self.weight = weight
        outputs = named.map { ($0.key, $0.value) }
        var feeds: [MPSGraphTensor: MPSGraphShapedType] = [:]
        for input in builder.inputs { feeds[input.tensor] = MPSGraphShapedType(shape: input.shape.ns, dataType: input.tensor.dataType) }
        // Only the GPU. By default, iPhones may also use the Neural Engine, where 32-bit numbers don't stay 32-bit: all that came out was NaN.
        let options = MPSGraphCompilationDescriptor()
        options.optimizationLevel = .level0
        executable = builder.graph.compile(with: MPSGraphDevice(mtlDevice: device), feeds: feeds, targetTensors: outputs.map(\.tensor),
                                           targetOperations: nil, compilationDescriptor: options)
        // The executable has its own order of inputs.
        inputs = (executable.feedTensors ?? []).map { feed in builder.inputs.first { $0.tensor === feed }! }
    }

    func encode(_ commands: MPSCommandBuffer, inputs values: [String: (MTLBuffer, Int)], weights name: (String) -> String,
                outputs targets: [String: (MTLBuffer, Int)]) throws {
        let feeds = try inputs.map { input in
            let (buffer, offset) = input.isWeight ? try weight(name(input.name), input.shape, input.tensor.dataType) : values[input.name]!
            return Self.data(buffer, offset, input.shape.ns, input.tensor.dataType)
        }
        // Outputs come back in the order of the target tensors.
        let results = (executable.targetTensors ?? []).map { target in
            let output = outputs.first { $0.tensor === target }!
            let (buffer, offset) = targets[output.name]!
            return Self.data(buffer, offset, target.shape!, target.dataType)
        }
        executable.encode(to: commands, inputs: feeds, results: results, executionDescriptor: nil)
    }

    private static func data(_ buffer: MTLBuffer, _ offset: Int, _ shape: [NSNumber], _ type: MPSDataType) -> MPSGraphTensorData {
        let descriptor = MPSNDArrayDescriptor(dataType: type, shape: shape)
        descriptor.preferPackedRows = true
        return MPSGraphTensorData(MPSNDArray(buffer: buffer, offset: offset, descriptor: descriptor))
    }
}

extension [Int] {
    var ns: [NSNumber] { map { NSNumber(value: $0) } }
}
