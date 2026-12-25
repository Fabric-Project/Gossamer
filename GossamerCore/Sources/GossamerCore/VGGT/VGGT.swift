import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import simd

/// VGGT-1B (Wang et al., 2025), which predicts the cameras of a set of photos in one pass.
///
/// Three stacks of 24 transformer blocks: an image encoder (DINOv2), then blocks that alternate between looking at one
/// photo and at all photos. A small head reads the cameras from one token per photo.
///
/// All blocks of a kind share one MPSGraph, with the weights as inputs. Everything that does not mix photos runs a few
/// photos at a time, and attention between photos runs for a slice of the tokens at a time, so memory grows with the
/// number of photos and not with its square.
public final class VGGT {
    static let patch = 14, dim = 1024, heads = 16, depth = 24, specialTokens = 5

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

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let weights: SafeTensors
    private let precision: Precision
    /// Photos are resized to this width. The model was trained at up to 518, and time falls with the square or faster.
    /// Cameras get rougher below that; at 336 `CameraRefiner` still makes them exact, at 252 it no longer does.
    private let width: Int
    private var buffers: [String: (buffer: MTLBuffer, offset: Int)] = [:]
    private var programs: [String: Program] = [:]
    /// Seconds per part of the last call.
    public private(set) var timings: [(part: String, seconds: Double)] = []

    private static let framesAtOnce = 8, queriesAtOnce = 512, inFlight = 4

    public init(device: MTLDevice, weights url: URL, precision: Precision = .half, width: Int = 336) throws {
        precondition(width > 0 && width % Self.patch == 0)
        self.width = width
        guard let queue = device.makeCommandQueue() else { throw GossamerError.gpu("no command queue") }
        (self.device, self.queue, self.precision) = (device, queue, precision)
        weights = try SafeTensors(contentsOf: url)
        try weights.startLoading(device: device)
    }

    private var type: MPSDataType { precision == .half ? .float16 : .float32 }
    private var typeSize: Int { precision == .half ? 2 : 4 }

    // MARK: Prediction

    /// The size at which the network sees photos of this shape: whole patches, and never taller than wide.
    func inputSize(width w: Int, height h: Int) -> (width: Int, height: Int) {
        let columns = width / Self.patch
        return (width, max(1, min(columns, Int((Double(h) * Double(columns) / Double(w)).rounded(.toNearestOrEven)))) * Self.patch)
    }

    /// The largest centered part of a photo with the shape of the network's input.
    static func crop(width w: Int, height h: Int, to input: (width: Int, height: Int), shape: Double) -> (origin: SIMD2<Float>, size: SIMD2<Float>) {
        let full = SIMD2(Double(w), Double(h)), size = full.y / full.x > shape ? SIMD2(full.x, full.x * shape) : SIMD2(full.y / shape, full.y)
        return (SIMD2<Float>((full - size) / 2), SIMD2<Float>(size))
    }

    /// Cameras for the `chosen` images, or for all, in a space where the first of them is the origin. Also an embedding for
    /// every image; images of the same things have similar ones. All must have one `inputSize`.
    ///
    /// Embeddings take time in proportion to the number of images, cameras to the square of the number chosen.
    func predict(_ images: [PixelImage], chosen: [Int]? = nil, progress: (Double) throws -> Void = { _ in }) throws -> (predictions: [Prediction], embeddings: [[Float]]) {
        let chosen = chosen ?? Array(images.indices)
        guard let first = images.first, !chosen.isEmpty else { return ([], []) }
        guard first.width == width, first.height % Self.patch == 0, images.allSatisfy({ $0.width == first.width && $0.height == first.height }) else {
            throw GossamerError.scene("photos must all have the network's size")
        }
        timings = []
        var clock = Date()
        func lap(_ part: String) { timings.append((part, Date().timeIntervalSince(clock))); clock = Date() }
        let columns = width / Self.patch, rows = first.height / Self.patch
        try weights.waitUntilLoaded()
        lap("load model")
        // The encoder's work grows with the photos, the main network's with the chosen ones.
        let share = Double(images.count) / Double(images.count + 6 * chosen.count)

        let frames = chosen.count, perFrame = rows * columns + Self.specialTokens, frameFloats = perFrame * Self.dim
        let encoded = try makeBuffer(images.count * frameFloats * 4)
        try encodeImages(images, rows: rows, columns: columns, into: encoded) { try progress(share * $0) }
        // The encoder's class token describes the whole photo.
        let source = encoded.contents().assumingMemoryBound(to: Float.self)
        let embeddings = images.indices.map { Array(UnsafeBufferPointer(start: source + $0 * frameFloats, count: Self.dim)) }
        lap("image encoder")

        let tokens = try makeBuffer(frames * frameFloats * 4), target = tokens.contents().assumingMemoryBound(to: Float.self)
        let camera = try weights.floats("aggregator.camera_token", shape: [1, 2, 1, Self.dim])
        let registers = try weights.floats("aggregator.register_token", shape: [1, 2, 4, Self.dim])
        for (f, photo) in chosen.enumerated() {
            let frame = target + f * frameFloats, which = f == 0 ? 0 : 1
            memcpy(frame, source + photo * frameFloats, frameFloats * 4)
            // The first photo, which defines the coordinate system, gets its own camera and register tokens.
            for k in 0..<Self.dim { frame[k] = camera[which * Self.dim + k] }
            for k in 0..<4 * Self.dim { frame[Self.dim + k] = registers[which * 4 * Self.dim + k] }
        }
        let cameraTokens = try alternate(tokens, frames: frames, rows: rows, columns: columns) { try progress(share + (1 - share) * $0) }
        lap("main network")
        let poses = try readCameras(cameraTokens, frames: frames)
        lap("camera head")
        let predictions = (0..<frames).map { i -> Prediction in
            let p = Array(poses[i * 9..<i * 9 + 9])
            let columnsOfR = simd_float3x3(simd_quatf(ix: p[3], iy: p[4], iz: p[5], r: p[6]).normalized)
            let r = columnsOfR.transpose
            let size = SIMD2(Float(first.width), Float(first.height))
            return Prediction(camera: Camera(rotation: (r[0], r[1], r[2]), translation: [p[0], p[1], p[2]],
                                             focal: size / 2 / SIMD2(tan(p[8] / 2), tan(p[7] / 2)), center: size / 2, width: first.width, height: first.height))
        }
        return (predictions, embeddings)
    }

    // MARK: Parts

    /// Writes [frames, special + patches, dim]: the class token, 4 register tokens, then what DINOv2 sees in each patch.
    private func encodeImages(_ images: [PixelImage], rows: Int, columns: Int, into tokens: MTLBuffer, progress: (Double) throws -> Void) throws {
        let height = rows * Self.patch, width = self.width, patches = rows * columns, bytes = width * height * 4
        let perFrame = patches + Self.specialTokens
        let positions = try upload(positionEmbedding(rows: rows, columns: columns))
        let pixels = try makeBuffer(images.count * bytes)
        for (i, image) in images.enumerated() { memcpy(pixels.contents() + i * bytes, image.pixels.contents(), bytes) }

        let prefix = "aggregator.patch_embed."
        let hidden = try makeBuffer(images.count * perFrame * Self.dim * 4)
        for start in stride(from: 0, to: images.count, by: Self.framesAtOnce) {
            try progress(Double(start) / Double(images.count))
            let n = min(Self.framesAtOnce, images.count - start), shape = [n, perFrame, Self.dim]
            try run { commands in
                let embed = try program("embed \(n) \(rows)") { b in
                    // Bytes in RGBA order become the normalized RGB that the network was trained on.
                    func color(_ values: [Float]) -> MPSGraphTensor { b.graph.constant(values.withUnsafeBytes { Data($0) }, shape: [1, 1, 1, 3], dataType: .float32) }
                    let rgb = b.full(b.graph.sliceTensor(b.input("pixels", [n, height, width, 4], .uInt8), dimension: 3, start: 0, length: 3, name: nil))
                    let image = b.graph.division(b.graph.subtraction(rgb, color([0.485, 0.456, 0.406].map { $0 * 255 }), name: nil),
                                                 color([0.229, 0.224, 0.225].map { $0 * 255 }), name: nil)
                    let kernel = b.weight("proj.weight", [Self.dim, 3, Self.patch, Self.patch])
                    let convolution = MPSGraphConvolution2DOpDescriptor(
                        strideInX: Self.patch, strideInY: Self.patch, dilationRateInX: 1, dilationRateInY: 1, groups: 1,
                        paddingStyle: .explicit, dataLayout: .NHWC, weightsLayout: .OIHW)!
                    var x = b.graph.convolution2D(b.cast(image), weights: kernel, descriptor: convolution, name: nil)
                    x = b.graph.addition(b.graph.reshape(x, shape: [n, patches, Self.dim].ns, name: nil), b.weight("proj.bias", [Self.dim]), name: nil)
                    func each(_ tensor: MPSGraphTensor, _ count: Int) -> MPSGraphTensor { b.graph.broadcast(tensor, shape: [n, count, Self.dim].ns, name: nil) }
                    let position = b.input("positions", [1, patches + 1, Self.dim], .float32)
                    let first = b.graph.addition(b.full(b.weight("cls_token", [1, 1, Self.dim])), b.graph.sliceTensor(position, dimension: 1, start: 0, length: 1, name: nil), name: nil)
                    let rest = b.graph.addition(b.full(x), b.graph.sliceTensor(position, dimension: 1, start: 1, length: patches, name: nil), name: nil)
                    return ["tokens": b.graph.concatTensors([each(first, 1), each(b.full(b.weight("register_tokens", [1, 4, Self.dim])), 4), rest], dimension: 1, name: nil)]
                }
                try embed.encode(commands, inputs: ["pixels": (pixels, start * bytes), "positions": (positions, 0)],
                                 weights: { $0.hasPrefix("proj") ? prefix + "patch_embed." + $0 : prefix + $0 }, outputs: ["tokens": (hidden, start * perFrame * Self.dim * 4)])
            }
            for layer in 0..<Self.depth {
                try run { commands in
                    try localBlock(shape, epsilon: 1e-6, heads: Self.heads, grid: nil)
                        .encode(commands, inputs: ["x": (hidden, start * perFrame * Self.dim * 4)], weights: { prefix + "blocks.\(layer)." + $0 },
                                outputs: ["y": (hidden, start * perFrame * Self.dim * 4)])
                }
            }
            try run { commands in
                let finish = try program("finish \(shape)") { b in
                    let x = b.input("x", shape, .float32)
                    return ["y": b.norm(x, "norm", epsilon: 1e-6)]
                }
                try finish.encode(commands, inputs: ["x": (hidden, start * perFrame * Self.dim * 4)], weights: { prefix + $0 },
                                  outputs: ["y": (tokens, start * perFrame * Self.dim * 4)])
            }
        }
        try wait()
    }

    /// Runs the 48 alternating blocks in place. Returns [frames, 2 * dim]: each camera token after the last block of either kind.
    private func alternate(_ tokens: MTLBuffer, frames: Int, rows: Int, columns: Int, progress: (Double) throws -> Void) throws -> MTLBuffer {
        let perFrame = rows * columns + Self.specialTokens, total = frames * perFrame, headSize = Self.dim / Self.heads
        let q = try makeBuffer(total * Self.dim * typeSize), k = try makeBuffer(total * Self.dim * typeSize)
        let v = try makeBuffer(total * Self.dim * typeSize), mixed = try makeBuffer(total * Self.dim * typeSize)
        let result = try makeBuffer(frames * 2 * Self.dim * 4)
        let source = tokens.contents().assumingMemoryBound(to: Float.self), target = result.contents().assumingMemoryBound(to: Float.self)
        func keepCameras(_ half: Int) throws {
            try wait()
            for f in 0..<frames { memcpy(target + (2 * f + half) * Self.dim, source + f * perFrame * Self.dim, Self.dim * 4) }
        }
        func eachBatch(_ body: (Int, Int) throws -> Void) throws {
            for start in stride(from: 0, to: frames, by: Self.framesAtOnce) { try body(start * perFrame * Self.dim, min(Self.framesAtOnce, frames - start)) }
        }

        for layer in 0..<Self.depth {
            try progress(Double(layer) / Double(Self.depth))
            try eachBatch { offset, n in
                try run {
                    try localBlock([n, perFrame, Self.dim], epsilon: 1e-5, heads: Self.heads, grid: (rows, columns))
                        .encode($0, inputs: ["x": (tokens, offset * 4)], weights: { "aggregator.frame_blocks.\(layer)." + $0 }, outputs: ["y": (tokens, offset * 4)])
                }
            }
            if layer == Self.depth - 1 { try keepCameras(0) }

            let name = { (key: String) in "aggregator.global_blocks.\(layer)." + key }
            try eachBatch { offset, n in
                let shape = [n, perFrame, Self.dim], at = offset * typeSize
                try run { commands in
                    let project = try program("project \(shape) \(rows)") { b in
                        let (q, k, v) = b.queries(b.input("x", shape, .float32), shape, epsilon: 1e-5, heads: Self.heads, grid: (rows, columns))
                        func flat(_ t: MPSGraphTensor) -> MPSGraphTensor { // [tokens, heads, size], so that slices of tokens are contiguous
                            b.graph.reshape(b.graph.transpose(t, permutation: [0, 2, 1, 3], name: nil), shape: [n * perFrame, Self.heads, headSize].ns, name: nil)
                        }
                        return ["q": flat(q), "k": flat(k), "v": flat(v)]
                    }
                    try project.encode(commands, inputs: ["x": (tokens, offset * 4)], weights: name, outputs: ["q": (q, at), "k": (k, at), "v": (v, at)])
                }
            }
            for start in stride(from: 0, to: total, by: Self.queriesAtOnce) {
                let n = min(Self.queriesAtOnce, total - start), offset = start * Self.dim * typeSize
                try run { commands in
                    let attend = try program("attend \(n) \(total)") { b in
                        func heads(_ name: String, _ count: Int) -> MPSGraphTensor {
                            let t = b.input(name, [1, count, Self.heads, headSize], type)
                            return b.graph.transpose(t, permutation: [0, 2, 1, 3], name: nil)
                        }
                        let y = b.graph.scaledDotProductAttention(query: heads("q", n), key: heads("k", total), value: heads("v", total),
                                                                  mask: nil, scale: 1 / Float(headSize).squareRoot(), name: nil)
                        return ["y": b.graph.reshape(b.graph.transpose(y, permutation: [0, 2, 1, 3], name: nil), shape: [n, Self.dim].ns, name: nil)]
                    }
                    try attend.encode(commands, inputs: ["q": (q, offset), "k": (k, 0), "v": (v, 0)], weights: { $0 }, outputs: ["y": (mixed, offset)])
                }
            }
            try eachBatch { offset, n in
                let shape = [n, perFrame, Self.dim]
                try run { commands in
                    let finish = try program("feed forward \(shape)") { b in
                        ["y": b.finish(b.input("x", shape, .float32), attention: b.input("attention", shape, type), dim: Self.dim, epsilon: 1e-5)]
                    }
                    try finish.encode(commands, inputs: ["x": (tokens, offset * 4), "attention": (mixed, offset * typeSize)], weights: name,
                                      outputs: ["y": (tokens, offset * 4)])
                }
            }
        }
        try keepCameras(1)
        return result
    }

    /// Reads translation, quaternion (x, y, z, w) and vertical and horizontal field of view, refined over 4 rounds.
    private func readCameras(_ tokens: MTLBuffer, frames: Int) throws -> [Float] {
        let dim = 2 * Self.dim, output = try makeBuffer(frames * 9 * 4)
        try run { commands in
            let head = try program("cameras \(frames)", full: true) { b in
                let g = b.graph, x = b.norm(b.input("x", [1, frames, dim], .float32), "token_norm", epsilon: 1e-5)
                var pose = g.broadcast(b.weight("empty_pose_tokens", [1, 1, 9]), shape: [1, frames, 9].ns, name: nil)
                for round in 0..<4 {
                    let embedded = b.linear(pose, "embed_pose", 9, dim)
                    let active = g.multiplication(embedded, g.sigmoid(with: embedded, name: nil), name: nil)
                    let modulation = b.linear(active, "poseLN_modulation.1", dim, 3 * dim)
                    func part(_ i: Int) -> MPSGraphTensor { g.sliceTensor(modulation, dimension: 2, start: i * dim, length: dim, name: nil) }
                    let scale = g.addition(part(1), g.constant(1, dataType: .float32), name: nil)
                    let modulated = g.addition(g.multiplication(b.normalize(x, epsilon: 1e-6), scale, name: nil), part(0), name: nil)
                    var y = g.addition(g.multiplication(part(2), modulated, name: nil), x, name: nil)
                    for layer in 0..<4 { y = b.block(y, [1, frames, dim], prefix: "trunk.\(layer).", epsilon: 1e-5, heads: Self.heads, grid: nil) }
                    let change = b.linear(b.gelu(b.linear(b.norm(y, "trunk_norm", epsilon: 1e-5), "pose_branch.fc1", dim, dim / 2)), "pose_branch.fc2", dim / 2, 9)
                    pose = round == 0 ? change : g.addition(pose, change, name: nil)
                }
                let fields = g.reLU(with: g.sliceTensor(pose, dimension: 2, start: 7, length: 2, name: nil), name: nil)
                return ["poses": g.concatTensors([g.sliceTensor(pose, dimension: 2, start: 0, length: 7, name: nil), fields], dimension: 2, name: nil)]
            }
            try head.encode(commands, inputs: ["x": (tokens, 0)], weights: { "camera_head." + $0 }, outputs: ["poses": (output, 0)])
        }
        try wait()
        return output.array(of: Float.self, count: frames * 9)
    }

    /// The learned 37x37 position embedding resampled to the photo's grid, after the one of the class token.
    private func positionEmbedding(rows: Int, columns: Int) throws -> [Float] {
        let side = 37, dim = Self.dim
        let source = try weights.floats("aggregator.patch_embed.pos_embed", shape: [1, side * side + 1, dim])
        guard rows != side || columns != side else { return source }
        let vertical = BicubicFilter(from: side, to: rows).taps, horizontal = BicubicFilter(from: side, to: columns).taps
        var narrow = [Float](repeating: 0, count: side * columns * dim), output = Array(source[0..<dim]) + [Float](repeating: 0, count: rows * columns * dim)
        for y in 0..<side {
            for (x, tap) in horizontal.enumerated() {
                for (j, weight) in tap.weights.enumerated() {
                    for k in 0..<dim { narrow[(y * columns + x) * dim + k] += weight * source[(1 + y * side + tap.first + j) * dim + k] }
                }
            }
        }
        for (y, tap) in vertical.enumerated() {
            for (j, weight) in tap.weights.enumerated() {
                for k in 0..<columns * dim { output[dim + y * columns * dim + k] += weight * narrow[(tap.first + j) * columns * dim + k] }
            }
        }
        return output
    }

    // MARK: Running graphs

    private func localBlock(_ shape: [Int], epsilon: Float, heads: Int, grid: (rows: Int, columns: Int)?) throws -> Program {
        try program("block \(shape) \(grid.map { "\($0)" } ?? "")") { b in
            ["y": b.block(b.input("x", shape, .float32), shape, prefix: "", epsilon: epsilon, heads: heads, grid: grid)]
        }
    }

    private func program(_ key: String, full: Bool = false, _ build: (Builder) throws -> [String: MPSGraphTensor]) throws -> Program {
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

    private var submitted: [MTLCommandBuffer] = []

    /// Submits work without waiting, but never lets much of it pile up.
    private func run(_ encode: (MPSCommandBuffer) throws -> Void) throws {
        let commands = MPSCommandBuffer(from: queue)
        try autoreleasepool { try encode(commands) }
        let root = commands.rootCommandBuffer
        commands.commit()
        submitted.append(root)
        if submitted.count > Self.inFlight { try finish(submitted.removeFirst()) }
    }

    private func wait() throws {
        defer { submitted = [] }
        for commands in submitted { try finish(commands) }
    }

    private func finish(_ commands: MTLCommandBuffer) throws {
        commands.waitUntilCompleted()
        if let error = commands.error { throw GossamerError.gpu("VGGT: \(error.localizedDescription)") }
    }

    private func makeBuffer(_ length: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw GossamerError.gpu("not enough memory for this many photos")
        }
        return buffer
    }

    private func upload(_ values: [Float]) throws -> MTLBuffer {
        let buffer = try makeBuffer(values.count * 4)
        values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return buffer
    }
}

extension [Int] {
    var ns: [NSNumber] { map { NSNumber(value: $0) } }
}

extension VGGT {
    /// Copies the parts of the original `model.safetensors` that Gossamer uses to a file half their size, which also loads faster.
    public static func pack(_ original: URL, to target: URL) throws {
        try SafeTensors.pack(original, to: target) { $0.hasPrefix("aggregator.") || $0.hasPrefix("camera_head.") }
    }
}
