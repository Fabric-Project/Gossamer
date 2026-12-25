import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import simd

/// What it takes to run a network that guesses the cameras of a set of photos in one pass.
///
/// All blocks of a kind share one MPSGraph, with the weights as inputs. Everything that does not mix photos runs a few
/// photos at a time, and attention between photos runs for a slice of the tokens at a time, so memory grows with the
/// number of photos and not with its square.
public class CameraNetwork {
    public enum Precision: Sendable {
        /// 32-bit everywhere. Slow, for checking the other one.
        case full
        /// 16-bit weights and products, 32-bit token sums and normalization.
        case half
    }

    public struct Prediction: Sendable {
        /// Focal lengths are for the image the network saw.
        public var camera: Camera
    }

    let device: MTLDevice, weights: SafeTensors, precision: Precision
    private let queue: MTLCommandQueue
    private var buffers: [String: (buffer: MTLBuffer, offset: Int)] = [:], programs: [String: Program] = [:]
    private var submitted: [MTLCommandBuffer] = []
    /// Seconds per part of the last call.
    public internal(set) var timings: [(part: String, seconds: Double)] = []

    static let framesAtOnce = 8, queriesAtOnce = 512, inFlight = 4

    init(device: MTLDevice, weights url: URL, precision: Precision) throws {
        guard let queue = device.makeCommandQueue() else { throw GossamerError.gpu("no command queue") }
        (self.device, self.queue, self.precision) = (device, queue, precision)
        weights = try SafeTensors(contentsOf: url)
        try weights.startLoading(device: device)
    }

    /// The largest centered part of a photo with the shape of the network's input.
    static func crop(width w: Int, height h: Int, to input: (width: Int, height: Int), shape: Double) -> (origin: SIMD2<Float>, size: SIMD2<Float>) {
        let full = SIMD2(Double(w), Double(h)), size = full.y / full.x > shape ? SIMD2(full.x, full.x * shape) : SIMD2(full.y / shape, full.y)
        return (SIMD2<Float>((full - size) / 2), SIMD2<Float>(size))
    }

    // MARK: Blocks

    final var type: MPSDataType { precision == .half ? .float16 : .float32 }
    static func size(_ type: MPSDataType) -> Int { type == .float16 ? 2 : 4 }

    /// A transformer block with attention inside each batch entry. Its input is `x`, its output `y`, and `gates` an input too if it has them.
    final func localBlock(_ shape: [Int], epsilon: Float, heads: Int, normalized: Bool = false, turn: Builder.Turn? = nil, isGated: Bool = false, full: Bool = false) throws -> Program {
        try program("block \(shape) \(heads) \(normalized) \(String(describing: turn)) \(isGated)", full: full) { b in
            ["y": b.block(b.input("x", shape, .float32), shape, prefix: "", epsilon: epsilon, heads: heads, normalized: normalized, turn: turn,
                          gates: isGated ? b.input("gates", [3 * shape[2]], .float32) : nil)]
        }
    }

    /// Room for the queries, keys, values and result of attention between all tokens.
    struct AttentionScratch {
        let q, k, v, mixed: MTLBuffer, type: MPSDataType
        init(_ network: CameraNetwork, tokens: Int, dim: Int, full: Bool = false) throws {
            type = full ? .float32 : network.type
            func make() throws -> MTLBuffer { try network.makeBuffer(tokens * dim * CameraNetwork.size(full ? .float32 : network.type)) }
            (q, k, v, mixed) = (try make(), try make(), try make(), try make())
        }
    }

    /// Runs a block with attention between the tokens of all photos, in place.
    final func mixingBlock(_ tokens: MTLBuffer, frames: Int, perFrame: Int, dim: Int, prefix: String, heads: Int, normalized: Bool, turn: Builder.Turn? = nil,
                           gates: (buffer: MTLBuffer, offset: Int)? = nil, scratch: AttentionScratch) throws {
        let total = frames * perFrame, headSize = dim / heads, type = scratch.type, typeSize = Self.size(type), full = type == .float32
        let name = { (key: String) in prefix + key }
        func eachBatch(_ body: (Int, Int) throws -> Void) throws {
            for start in stride(from: 0, to: frames, by: Self.framesAtOnce) { try body(start * perFrame * dim, min(Self.framesAtOnce, frames - start)) }
        }
        try eachBatch { offset, n in
            let shape = [n, perFrame, dim], at = offset * typeSize
            try run { commands in
                let project = try program("project \(shape) \(String(describing: turn))", full: full) { b in
                    let (q, k, v) = b.queries(b.input("x", shape, .float32), shape, epsilon: 1e-5, heads: heads, normalized: normalized, turn: turn)
                    func flat(_ t: MPSGraphTensor) -> MPSGraphTensor { // [tokens, heads, size], so that slices of tokens are contiguous
                        b.graph.reshape(b.graph.transpose(t, permutation: [0, 2, 1, 3], name: nil), shape: [n * perFrame, heads, headSize].ns, name: nil)
                    }
                    return ["q": flat(q), "k": flat(k), "v": flat(v)]
                }
                try project.encode(commands, inputs: ["x": (tokens, offset * 4)], weights: name, outputs: ["q": (scratch.q, at), "k": (scratch.k, at), "v": (scratch.v, at)])
            }
        }
        for start in stride(from: 0, to: total, by: Self.queriesAtOnce) {
            let n = min(Self.queriesAtOnce, total - start), offset = start * dim * typeSize
            try run { commands in
                let attend = try program("attend \(n) \(total) \(dim)", full: full) { b in
                    func split(_ name: String, _ count: Int) -> MPSGraphTensor {
                        let t = b.input(name, [1, count, heads, headSize], type)
                        return b.graph.transpose(t, permutation: [0, 2, 1, 3], name: nil)
                    }
                    let y = b.graph.scaledDotProductAttention(query: split("q", n), key: split("k", total), value: split("v", total),
                                                              mask: nil, scale: 1 / Float(headSize).squareRoot(), name: nil)
                    return ["y": b.graph.reshape(b.graph.transpose(y, permutation: [0, 2, 1, 3], name: nil), shape: [n, dim].ns, name: nil)]
                }
                try attend.encode(commands, inputs: ["q": (scratch.q, offset), "k": (scratch.k, 0), "v": (scratch.v, 0)], weights: { $0 }, outputs: ["y": (scratch.mixed, offset)])
            }
        }
        try eachBatch { offset, n in
            let shape = [n, perFrame, dim]
            try run { commands in
                let finish = try program("feed forward \(shape) \(gates != nil)", full: full) { b in
                    ["y": b.finish(b.input("x", shape, .float32), attention: b.input("attention", shape, type), dim: dim, epsilon: 1e-5,
                                   gates: gates.map { _ in b.input("gates", [3 * dim], .float32) })]
                }
                var inputs = ["x": (tokens, offset * 4), "attention": (scratch.mixed, offset * typeSize)]
                if let gates { inputs["gates"] = (gates.buffer, gates.offset) }
                try finish.encode(commands, inputs: inputs, weights: name, outputs: ["y": (tokens, offset * 4)])
            }
        }
    }

    // MARK: Running graphs

    final func program(_ key: String, full: Bool = false, _ build: (Builder) throws -> [String: MPSGraphTensor]) throws -> Program {
        let key = "\(key) \(full)"
        if let existing = programs[key] { return existing }
        let builder = Builder(type: full ? .float32 : type)
        let outputs = try build(builder)
        let new = Program(builder, outputs: outputs, device: device) { [unowned self] name, shape, type in
            let half = type == .float16, key = "\(name) \(half)"
            if let existing = buffers[key] { return existing }
            let place = try weights.place(name, shape: shape, half: half, device: device)
            buffers[key] = place
            return place
        }
        programs[key] = new
        return new
    }

    /// Submits work without waiting, but never lets much of it pile up.
    final func run(_ encode: (MPSCommandBuffer) throws -> Void) throws {
        let commands = MPSCommandBuffer(from: queue)
        try autoreleasepool { try encode(commands) }
        let root = commands.rootCommandBuffer
        commands.commit()
        submitted.append(root)
        if submitted.count > Self.inFlight { try finish(submitted.removeFirst()) }
    }

    final func wait() throws {
        defer { submitted = [] }
        for commands in submitted { try finish(commands) }
    }

    private func finish(_ commands: MTLCommandBuffer) throws {
        commands.waitUntilCompleted()
        if let error = commands.error { throw GossamerError.gpu("camera network: \(error.localizedDescription)") }
    }

    final func makeBuffer(_ length: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw GossamerError.gpu("not enough memory for this many photos")
        }
        return buffer
    }

    final func upload(_ values: [Float]) throws -> MTLBuffer {
        let buffer = try makeBuffer(values.count * 4)
        values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return buffer
    }
}
