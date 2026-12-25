import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// The layers VGGT is made of, as pieces of an MPSGraph whose weights are inputs.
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

    func linear(_ x: MPSGraphTensor, _ name: String, _ from: Int, _ to: Int) -> MPSGraphTensor {
        let matrix = graph.transpose(weight(name + ".weight", [to, from]), permutation: [1, 0], name: nil)
        return graph.addition(graph.matrixMultiplication(primary: x, secondary: matrix, name: nil), weight(name + ".bias", [to]), name: nil)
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

    /// Queries, keys and values as [batch, heads, tokens, size]. With a grid, queries and keys are normalized and
    /// rotated by their patch position.
    func queries(_ x: MPSGraphTensor, _ shape: [Int], prefix: String = "", epsilon: Float, heads: Int,
                 grid: (rows: Int, columns: Int)?) -> (MPSGraphTensor, MPSGraphTensor, MPSGraphTensor) {
        let (batch, tokens, dim) = (shape[0], shape[1], shape[2]), size = dim / heads
        let all = linear(cast(norm(x, prefix + "norm1", epsilon: epsilon)), prefix + "attn.qkv", dim, 3 * dim)
        let split = graph.reshape(all, shape: [batch, tokens, 3, heads, size].ns, name: nil)
        func part(_ i: Int) -> MPSGraphTensor {
            let one = graph.reshape(graph.sliceTensor(split, dimension: 2, start: i, length: 1, name: nil), shape: [batch, tokens, heads, size].ns, name: nil)
            return graph.transpose(one, permutation: [0, 2, 1, 3], name: nil)
        }
        guard let grid else { return (part(0), part(1), part(2)) }
        let q = norm(part(0), prefix + "attn.q_norm", epsilon: 1e-5), k = norm(part(1), prefix + "attn.k_norm", epsilon: 1e-5)
        return (cast(rotate(q, grid, size)), cast(rotate(k, grid, size)), part(2))
    }

    /// 2D rotary embedding: the first half of the features turns with the row, the second with the column. Special tokens
    /// sit at position 0 and patches start at 1.
    private func rotate(_ x: MPSGraphTensor, _ grid: (rows: Int, columns: Int), _ size: Int) -> MPSGraphTensor {
        let quarter = size / 4, special = VGGT.specialTokens
        var cosines: [Float] = [], sines: [Float] = []
        for token in 0..<special + grid.rows * grid.columns {
            let patch = token - special
            let position = patch < 0 ? (0, 0) : (patch / grid.columns + 1, patch % grid.columns + 1)
            for p in [position.0, position.1] {
                let angles = (0..<quarter).map { Double(p) / pow(100, Double($0) / Double(quarter)) }
                for angle in angles + angles {
                    cosines.append(Float(cos(angle)))
                    sines.append(Float(sin(angle)))
                }
            }
        }
        func constant(_ values: [Float]) -> MPSGraphTensor {
            graph.constant(values.withUnsafeBytes { Data($0) }, shape: [1, 1, values.count / size, size].ns, dataType: .float32)
        }
        func part(_ i: Int) -> MPSGraphTensor { graph.sliceTensor(x, dimension: 3, start: i * quarter, length: quarter, name: nil) }
        let turned = graph.concatTensors([graph.negative(with: part(1), name: nil), part(0), graph.negative(with: part(3), name: nil), part(2)], dimension: 3, name: nil)
        return graph.addition(graph.multiplication(x, constant(cosines), name: nil), graph.multiplication(turned, constant(sines), name: nil), name: nil)
    }

    /// The rest of a block after attention: output projection, then the two-layer network.
    func finish(_ x: MPSGraphTensor, attention: MPSGraphTensor, prefix: String = "", dim: Int, epsilon: Float) -> MPSGraphTensor {
        func add(_ x: MPSGraphTensor, _ change: MPSGraphTensor, _ scale: String) -> MPSGraphTensor {
            graph.addition(x, graph.multiplication(full(change), full(weight(prefix + scale + ".gamma", [dim])), name: nil), name: nil)
        }
        let y = add(x, linear(attention, prefix + "attn.proj", dim, dim), "ls1")
        let hidden = gelu(linear(cast(norm(y, prefix + "norm2", epsilon: epsilon)), prefix + "mlp.fc1", dim, 4 * dim))
        return add(y, linear(hidden, prefix + "mlp.fc2", 4 * dim, dim), "ls2")
    }

    /// A whole transformer block with attention inside each batch entry.
    func block(_ x: MPSGraphTensor, _ shape: [Int], prefix: String, epsilon: Float, heads: Int, grid: (rows: Int, columns: Int)?) -> MPSGraphTensor {
        let (q, k, v) = queries(x, shape, prefix: prefix, epsilon: epsilon, heads: heads, grid: grid)
        let mixed = graph.scaledDotProductAttention(query: q, key: k, value: v, mask: nil, scale: 1 / Float(shape[2] / heads).squareRoot(), name: nil)
        let flat = graph.reshape(graph.transpose(mixed, permutation: [0, 2, 1, 3], name: nil), shape: shape.ns, name: nil)
        return finish(x, attention: flat, prefix: prefix, dim: shape[2], epsilon: epsilon)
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
        executable = builder.graph.compile(with: MPSGraphDevice(mtlDevice: device), feeds: feeds, targetTensors: outputs.map(\.tensor),
                                           targetOperations: nil, compilationDescriptor: nil)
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
