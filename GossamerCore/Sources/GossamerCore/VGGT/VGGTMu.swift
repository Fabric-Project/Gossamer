import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import simd

/// VGGT-mu (Nordström et al., 2026), which predicts cameras like VGGT-1B with a tenth of its weights.
///
/// An image encoder (DINOv3 ViT-B) of 12 blocks, then one block that looks at one photo and one that looks at all, which run 12 times in
/// turn. A head reads the lens of each photo and how each photo lies relative to each other one, and `PoseAveraging` makes cameras of that.
public final class VGGTMu: CameraNetwork {
    static let patch = 16, encoderDim = 768, encoderHeads = 12, encoderDepth = 12, prefixTokens = 5
    static let dim = 384, heads = 6, steps = 12, specialTokens = 17

    /// The longer side of the photos it sees. The model was trained at 256.
    private let size: Int
    var keepsTokens = false
    /// Of the last call, for checking: the special tokens if they are kept, per photo the nine numbers of its camera, and `PoseAveraging.numbers` for each pair.
    private(set) var raw: (special: [Float], cameras: [Float], pairs: [Float]) = ([], [], [])

    public init(device: MTLDevice, weights url: URL, precision: Precision = .half, size: Int = 256) throws {
        precondition(size > 0 && size % Self.patch == 0)
        self.size = size
        try super.init(device: device, weights: url, precision: precision)
    }

    /// Heights over widths it takes. Of other photos it sees the middle.
    static var shapes: ClosedRange<Double> { 0.5...2 }
    /// How many photos it should place at most. Its time grows with the square, while matching places more photos just as well.
    static var typicalCount: Int { 100 }

    /// The size at which it sees photos of this shape.
    func inputSize(width w: Int, height h: Int) -> (width: Int, height: Int) {
        let shape = min(max(Double(h) / Double(w), 0.5), 2)
        let shorter = max(1, Int((Double(size / Self.patch) * min(shape, 1 / shape)).rounded(.toNearestOrEven))) * Self.patch
        return shape >= 1 ? (shorter, size) : (size, shorter)
    }

    /// Cameras for the `chosen` images, or for all, in a space where the first of them is the origin. Also an embedding for
    /// every image; images of the same things have similar ones. All must have one `inputSize`.
    ///
    /// Embeddings take time in proportion to the number of images, cameras to the square of the number chosen.
    func predict(_ images: [PixelImage], chosen: [Int]? = nil, progress: (Double) throws -> Void = { _ in }) throws -> (predictions: [Prediction], embeddings: [[Float]]) {
        let chosen = chosen ?? Array(images.indices)
        guard let first = images.first, !chosen.isEmpty else { return ([], []) }
        guard first.width % Self.patch == 0, first.height % Self.patch == 0, images.allSatisfy({ $0.width == first.width && $0.height == first.height }) else {
            throw GossamerError.scene("photos must all have the network's size")
        }
        timings = []
        var clock = Date()
        func lap(_ part: String) { timings.append((part, Date().timeIntervalSince(clock))); clock = Date() }
        let columns = first.width / Self.patch, rows = first.height / Self.patch
        try weights.waitUntilLoaded()
        lap("load model")
        // The encoder's work grows with the photos, the rest with the square of the chosen ones.
        let share = Double(images.count) / (Double(images.count) + Double(chosen.count) * (1 + Double(chosen.count) / 40))

        let frames = chosen.count, perFrame = rows * columns + Self.specialTokens, frameFloats = perFrame * Self.dim
        let encoded = try makeBuffer(images.count * frameFloats * 4), classes = try makeBuffer(images.count * Self.encoderDim * 4)
        try encodeImages(images, rows: rows, columns: columns, into: encoded, classes: classes) { try progress(share * $0) }
        let describing = classes.contents().assumingMemoryBound(to: Float.self)
        let embeddings = images.indices.map { Array(UnsafeBufferPointer(start: describing + $0 * Self.encoderDim, count: Self.encoderDim)) }
        guard embeddings.allSatisfy({ $0.allSatisfy(\.isFinite) }) else { throw GossamerError.gpu("the camera network failed on this device") }
        lap("image encoder")

        let source = encoded.contents().assumingMemoryBound(to: Float.self)
        let tokens = try makeBuffer(frames * frameFloats * 4), target = tokens.contents().assumingMemoryBound(to: Float.self)
        let registers = Self.specialTokens - 1
        let camera = try weights.floats("camera_token", shape: [1, 2, 1, Self.dim]), register = try weights.floats("register_token", shape: [1, 2, registers, Self.dim])
        for (f, photo) in chosen.enumerated() {
            let frame = target + f * frameFloats, which = f == 0 ? 0 : 1 // The first photo is the origin
            memcpy(frame, source + photo * frameFloats, frameFloats * 4)
            for k in 0..<Self.dim { frame[k] = camera[which * Self.dim + k] }
            for k in 0..<registers * Self.dim { frame[Self.dim + k] = register[(which * registers) * Self.dim + k] }
        }
        let special = try alternate(tokens, frames: frames, rows: rows, columns: columns) { try progress(share + (1 - share) * $0) }
        lap("main network")
        let kept = keepsTokens ? special.array(of: Float.self, count: frames * Self.specialTokens * 2 * Self.dim) : []
        let (cameras, pairs) = try readCameras(special, frames: frames)
        raw = (kept, cameras, pairs)
        lap("camera head")
        let poses = PoseAveraging.solve(count: frames, pairs)
        lap("average poses")
        let predictions = poses.enumerated().map { i, pose -> Prediction in
            let r = simd_double3x3(pose.rotation).transpose, size = SIMD2(Float(first.width), Float(first.height))
            func half(_ field: Float) -> Float { tan((max(field, 0) + 0.01) / 2) }
            return Prediction(camera: Camera(rotation: (SIMD3<Float>(r[0]), SIMD3<Float>(r[1]), SIMD3<Float>(r[2])), translation: SIMD3<Float>(pose.translation),
                                             focal: size / 2 / SIMD2(half(cameras[i * 9 + 8]), half(cameras[i * 9 + 7])), center: size / 2, width: first.width, height: first.height))
        }
        return (predictions, embeddings)
    }

    /// Writes [images, special + patches, dim], where the special tokens are still empty, and a description of each whole photo.
    private func encodeImages(_ images: [PixelImage], rows: Int, columns: Int, into tokens: MTLBuffer, classes: MTLBuffer, progress: (Double) throws -> Void) throws {
        let (width, height) = (columns * Self.patch, rows * Self.patch), patches = rows * columns, bytes = width * height * 4, dim = Self.encoderDim
        let perFrame = patches + Self.prefixTokens, outFloats = (patches + Self.specialTokens) * Self.dim
        let pixels = try makeBuffer(images.count * bytes), hidden = try makeBuffer(Self.framesAtOnce * perFrame * dim * 4)
        for (i, image) in images.enumerated() { memcpy(pixels.contents() + i * bytes, image.pixels.contents(), bytes) }
        let turn = Builder.Turn(rows: rows, columns: columns, special: Self.prefixTokens)
        for start in stride(from: 0, to: images.count, by: Self.framesAtOnce) {
            try progress(Double(start) / Double(images.count))
            let n = min(Self.framesAtOnce, images.count - start), shape = [n, perFrame, dim]
            try run { commands in
                let embed = try program("embed \(n) \(rows)") { b in
                    let g = b.graph
                    let x = b.patches(b.input("pixels", [n, height, width, 4], .uInt8), "encoder.patch_embed.proj", dim: dim, patch: Self.patch)
                    func each(_ name: String, _ count: Int) -> MPSGraphTensor { g.broadcast(b.full(b.weight(name, [1, count, dim])), shape: [n, count, dim].ns, name: nil) }
                    return ["y": g.concatTensors([each("encoder.cls_token", 1), each("encoder.storage_tokens", 4), b.full(x)], dimension: 1, name: nil)]
                }
                try embed.encode(commands, inputs: ["pixels": (pixels, start * bytes)], weights: { $0 }, outputs: ["y": (hidden, 0)])
            }
            for layer in 0..<Self.encoderDepth {
                // In the first two blocks attention scores reach 5 million before they are scaled, far more than 16 bits hold. Later ones stay below 1000.
                try run {
                    try localBlock(shape, epsilon: 1e-5, heads: Self.encoderHeads, turn: turn, full: layer < 2)
                        .encode($0, inputs: ["x": (hidden, 0)], weights: { "encoder.blocks.\(layer)." + $0 }, outputs: ["y": (hidden, 0)])
                }
            }
            try run { commands in
                let finish = try program("finish \(shape)") { b in
                    let g = b.graph, x = b.norm(b.input("x", shape, .float32), "encoder.norm", epsilon: 1e-5)
                    let patchesOnly = g.sliceTensor(x, dimension: 1, start: Self.prefixTokens, length: patches, name: nil)
                    let empty = g.constant(0, shape: [n, Self.specialTokens, Self.dim].ns, dataType: .float32)
                    let whole = g.reshape(g.sliceTensor(x, dimension: 1, start: 0, length: 1, name: nil), shape: [n, dim].ns, name: nil)
                    return ["tokens": g.concatTensors([empty, b.full(b.linear(b.cast(patchesOnly), "encoder_proj", dim, Self.dim))], dimension: 1, name: nil),
                            "class": g.addition(whole, g.constant(0, dataType: .float32), name: nil)]
                }
                try finish.encode(commands, inputs: ["x": (hidden, 0)], weights: { $0 },
                                  outputs: ["tokens": (tokens, start * outFloats * 4), "class": (classes, start * dim * 4)])
            }
        }
        try wait()
    }

    /// Runs the two blocks in turn, in place. Returns [frames, special, 2 * dim]: the special tokens after the last block of either kind.
    private func alternate(_ tokens: MTLBuffer, frames: Int, rows: Int, columns: Int, progress: (Double) throws -> Void) throws -> MTLBuffer {
        let perFrame = rows * columns + Self.specialTokens, dim = Self.dim, special = Self.specialTokens
        let scratch = try AttentionScratch(self, tokens: frames * perFrame, dim: dim)
        let result = try makeBuffer(frames * special * 2 * dim * 4)
        let source = tokens.contents().assumingMemoryBound(to: Float.self), target = result.contents().assumingMemoryBound(to: Float.self)
        func keepSpecial(_ half: Int) throws {
            try wait()
            for f in 0..<frames { for t in 0..<special { memcpy(target + ((f * special + t) * 2 + half) * dim, source + (f * perFrame + t) * dim, dim * 4) } }
        }
        let own = try upload(gates("frame_block.")), shared = try upload(gates("global_block."))
        let turn = Builder.Turn(rows: rows, columns: columns, special: special)
        for step in 0..<Self.steps {
            try progress(Double(step) / Double(Self.steps))
            let gate = step * 3 * dim * 4
            for start in stride(from: 0, to: frames, by: Self.framesAtOnce) {
                let n = min(Self.framesAtOnce, frames - start), offset = start * perFrame * dim * 4
                try run {
                    try localBlock([n, perFrame, dim], epsilon: 1e-5, heads: Self.heads, normalized: true, turn: turn, isGated: true)
                        .encode($0, inputs: ["x": (tokens, offset), "gates": (own, gate)], weights: { "frame_block." + $0 }, outputs: ["y": (tokens, offset)])
                }
            }
            if step == Self.steps - 1 { try keepSpecial(0) }
            try mixingBlock(tokens, frames: frames, perFrame: perFrame, dim: dim, prefix: "global_block.", heads: Self.heads, normalized: true,
                            gates: (shared, gate), scratch: scratch)
        }
        try keepSpecial(1)
        return result
    }

    /// Factors for a block's parts at each step, [steps, 3 * dim]. They tell the block how far along it is.
    private func gates(_ prefix: String) throws -> [Float] {
        let hidden = 64, half = hidden / 2, out = 3 * Self.dim, name = prefix + "depth_scale.proj."
        let w0 = try weights.floats(name + "0.weight", shape: [hidden, 2 * hidden]), b0 = try weights.floats(name + "0.bias", shape: [hidden])
        let w1 = try weights.floats(name + "2.weight", shape: [out, hidden]), b1 = try weights.floats(name + "2.bias", shape: [out])
        return (0..<Self.steps).flatMap { step -> [Float] in
            let times = [step, min(step + 1, Self.steps - 1)].map { Float($0) / Float(Self.steps - 1) }
            let input = times.flatMap { t -> [Float] in
                let angles = (0..<half).map { t * exp(-log(Float(10000)) * Float($0) / Float(half)) }
                return angles.map { cos($0) } + angles.map { sin($0) }
            }
            let middle = (0..<hidden).map { row -> Float in
                let v = input.indices.reduce(b0[row]) { $0 + w0[row * input.count + $1] * input[$1] }
                return v / (1 + exp(-v))
            }
            return (0..<out).map { row in middle.indices.reduce(b1[row] + 1) { $0 + w1[row * hidden + $1] * middle[$1] } }
        }
    }

    /// Per photo: translation, quaternion, and vertical and horizontal field of view, the latter before their lower limit. Per pair of
    /// photos: `PoseAveraging.numbers`. In 32 bits, like the original.
    private func readCameras(_ special: MTLBuffer, frames: Int) throws -> (cameras: [Float], pairs: [Float]) {
        let dim = 2 * Self.dim, count = Self.specialTokens, shape = [frames, count, dim], numbers = PoseAveraging.numbers
        try run { commands in
            let start = try program("head start \(frames)", full: true) { b in ["y": b.norm(b.input("x", shape, .float32), "token_norm", epsilon: 1e-5)] }
            try start.encode(commands, inputs: ["x": (special, 0)], weights: { "camera_head." + $0 }, outputs: ["y": (special, 0)])
        }
        let scratch = try AttentionScratch(self, tokens: frames * count, dim: dim, full: true)
        for layer in 0..<4 {
            try mixingBlock(special, frames: frames, perFrame: count, dim: dim, prefix: "camera_head.trunk.\(layer).", heads: 16, normalized: false, scratch: scratch)
        }
        let features = try makeBuffer(frames * dim * 4), cameras = try makeBuffer(frames * 9 * 4), pairs = try makeBuffer(frames * frames * numbers * 4)
        try run { commands in
            let read = try program("head end \(frames)", full: true) { b in
                let first = b.graph.reshape(b.graph.sliceTensor(b.input("x", shape, .float32), dimension: 1, start: 0, length: 1, name: nil), shape: [frames, dim].ns, name: nil)
                let x = b.norm(first, "trunk_norm", epsilon: 1e-5)
                return ["features": x, "cameras": b.linear(b.gelu(b.linear(x, "camera_branch.0", dim, dim / 2)), "camera_branch.2", dim / 2, 9)]
            }
            try read.encode(commands, inputs: ["x": (special, 0)], weights: { "camera_head." + $0 }, outputs: ["features": (features, 0), "cameras": (cameras, 0)])
        }
        for i in 0..<frames {
            try run { commands in
                let compare = try program("pairs \(frames)", full: true) { b in
                    let g = b.graph, one = g.broadcast(b.input("one", [1, dim], .float32), shape: [frames, dim].ns, name: nil)
                    var x = g.concatTensors([one, b.input("all", [frames, dim], .float32)], dimension: 1, name: nil)
                    x = g.reLU(with: b.linear(x, "rel_backbone.0", 2 * dim, dim), name: nil)
                    x = g.reLU(with: b.linear(x, "rel_backbone.2", dim, dim), name: nil)
                    return ["y": g.concatTensors([("t", 3), ("qvec", 4), ("l_params", 21), ("conf", 1)].map { b.linear(x, "fc_rel_" + $0.0, dim, $0.1) }, dimension: 1, name: nil)]
                }
                try compare.encode(commands, inputs: ["one": (features, i * dim * 4), "all": (features, 0)], weights: { "rel_head." + $0 },
                                   outputs: ["y": (pairs, i * frames * numbers * 4)])
            }
        }
        try wait()
        return (cameras.array(of: Float.self, count: frames * 9), pairs.array(of: Float.self, count: frames * frames * numbers))
    }

    /// Runs the network on photos and writes what goes in and comes out to files that `Scripts/check-vggt-mu.py` compares with the original.
    public static func dump(_ photos: PhotoSet, device: MTLDevice, weights: URL, precision: Precision, to folder: URL) throws {
        let network = try VGGTMu(device: device, weights: weights, precision: precision), infos = photos.infos
        let size = network.inputSize(width: infos[0].width, height: infos[0].height)
        var images: [PixelImage] = []
        try photos.process(Array(infos.indices), { (.crop(origin: .zero, size: [Float(infos[$0].width), Float(infos[$0].height)]), size.width, size.height) }) { images += $0.map(\.image) }
        network.keepsTokens = true
        let embeddings = try network.predict(images).embeddings
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: ["count": images.count, "width": size.width, "height": size.height]).write(to: folder.appending(path: "info.json"))
        try images.map { Data(bytes: $0.pixels.contents(), count: size.width * size.height * 4) }.reduce(Data(), +).write(to: folder.appending(path: "pixels.bin"))
        for (name, values) in [("embeddings", embeddings.flatMap { $0 }), ("special", network.raw.special), ("cameras", network.raw.cameras), ("pairs", network.raw.pairs)] {
            try values.withUnsafeBytes { Data($0) }.write(to: folder.appending(path: name + ".bin"))
        }
    }
}
