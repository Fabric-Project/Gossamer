import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import simd

/// VGGT-mu (Nordström et al., 2026), which predicts cameras like VGGT-1B with a tenth of its weights.
///
/// An image encoder (DINOv3 ViT-B) of 12 blocks, then one block that looks at one photo and one that looks at all, which run 12 times in
/// turn. A head reads the lens of each photo and how each photo lies relative to each other one, and `PoseAveraging` makes cameras of that.
public final class VGGTMu: CameraNetwork
{
    static let patch = 16, encoderDim = 768, encoderHeads = 12, encoderDepth = 12, prefixTokens = 5
    static let dim = 384, heads = 6, steps = 12, specialTokens = 17

    /// The longer side of the photos it sees. The model was trained at 256.
    private let size: Int
    var keepsTokens = false
    /// Of the last call, for checking: the special tokens if they are kept, per photo the nine numbers of its camera, and `PoseAveraging.numbers` for each pair.
    private(set) var raw: (special: [Float], cameras: [Float], pairs: [Float]) = ([], [], [])

    public init(device: MTLDevice, weights url: URL, precision: Precision = .half, size: Int = 256) throws
    {
        precondition(size > 0 && size % Self.patch == 0)
        self.size = size
        try super.init(device: device, weights: url, precision: precision)
    }

    /// Heights over widths it takes. Of other photos it sees the middle.
    static var shapes: ClosedRange<Double> { 0.5...2 }
    /// How many photos it should place at most. Its time grows with the square, while matching places more photos just as well.
    static var typicalCount: Int { 100 }

    /// The size at which it sees photos of this shape.
    func inputSize(width w: Int, height h: Int) -> (width: Int, height: Int)
    {
        let shape = min(max(Double(h) / Double(w), 0.5), 2)
        let shorter = max(1, Int((Double(size / Self.patch) * min(shape, 1 / shape)).rounded(.toNearestOrEven))) * Self.patch
        return shape >= 1 ? (shorter, size) : (size, shorter)
    }

    /// Cameras for the `chosen` images, or for all, in a space where the first of them is the origin. Also an embedding for
    /// every image; images of the same things have similar ones. All must have one `inputSize`.
    ///
    /// Embeddings take time in proportion to the number of images, cameras to the square of the number chosen.
    func predict(_ images: [PixelImage], chosen: [Int]? = nil, progress: (Double) throws -> Void = { _ in }) throws -> (
        predictions: [Prediction], embeddings: [[Float]]
    )
    {
        let chosen = chosen ?? Array(images.indices)
        guard let first = images.first, !chosen.isEmpty else
        {
            return ([], [])
        }
        guard first.width % Self.patch == 0, first.height % Self.patch == 0,
            images.allSatisfy({ $0.width == first.width && $0.height == first.height })
        else
        {
            throw GossamerError.scene("photos must all have the network's size")
        }
        timings = []
        var clock = Date()
        func lap(_ part: String)
        {
            timings.append((part, Date().timeIntervalSince(clock)))
            clock = Date()
        }
        try weights.waitUntilLoaded()
        lap("load model")
        // The encoder's work grows with the photos, the rest with the square of the chosen ones.
        let share = Double(images.count) / (Double(images.count) + Double(chosen.count) * (1 + Double(chosen.count) / 40))
        let columns = first.width / Self.patch
        let rows = first.height / Self.patch
        let (encoded, embeddings) = try encode(images, rows: rows, columns: columns) { try progress(share * $0) }
        lap("image encoder")
        let tokens = try gatherTokens(encoded, of: chosen, perFrame: rows * columns + Self.specialTokens)
        let special = try alternate(tokens, frames: chosen.count, rows: rows, columns: columns) { try progress(share + (1 - share) * $0) }
        lap("main network")
        let kept = keepsTokens ? special.array(of: Float.self, count: chosen.count * Self.specialTokens * 2 * Self.dim) : []
        let (cameras, pairs) = try readCameras(special, frames: chosen.count)
        raw = (kept, cameras, pairs)
        lap("camera head")
        let poses = PoseAveraging.solve(count: chosen.count, pairs)
        lap("average poses")
        let predictions = poses.enumerated().map { index, pose in
            Self.prediction(pose, fields: SIMD2(cameras[index * 9 + 8], cameras[index * 9 + 7]), width: first.width, height: first.height)
        }
        return (predictions, embeddings)
    }

    /// `fields` are the horizontal and vertical field of view.
    private static func prediction(_ pose: PoseAveraging.Pose, fields: SIMD2<Float>, width: Int, height: Int) -> Prediction
    {
        let rows = simd_double3x3(pose.rotation).transpose
        let size = SIMD2(Float(width), Float(height))
        let half = SIMD2(tan((max(fields.x, 0) + 0.01) / 2), tan((max(fields.y, 0) + 0.01) / 2))
        return Prediction(
            camera: Camera(
                rotation: (SIMD3<Float>(rows[0]), SIMD3<Float>(rows[1]), SIMD3<Float>(rows[2])),
                translation: SIMD3<Float>(pose.translation),
                focal: size / 2 / half, center: size / 2, width: width, height: height))
    }

    private func encode(_ images: [PixelImage], rows: Int, columns: Int, progress: (Double) throws -> Void) throws
        -> (tokens: MTLBuffer, embeddings: [[Float]])
    {
        let tokens = try makeBuffer(images.count * (rows * columns + Self.specialTokens) * Self.dim * 4)
        let classes = try makeBuffer(images.count * Self.encoderDim * 4)
        try encodeImages(images, rows: rows, columns: columns, into: tokens, classes: classes, progress: progress)
        let values = classes.contents().assumingMemoryBound(to: Float.self)
        let embeddings = images.indices.map { Array(UnsafeBufferPointer(start: values + $0 * Self.encoderDim, count: Self.encoderDim)) }
        guard embeddings.allSatisfy({ $0.allSatisfy(\.isFinite) }) else
        {
            throw GossamerError.gpu("the camera network failed on this device")
        }
        return (tokens, embeddings)
    }

    /// The tokens of the chosen photos, with the special ones filled in. The first photo gets others, for it is the origin.
    private func gatherTokens(_ encoded: MTLBuffer, of chosen: [Int], perFrame: Int) throws -> MTLBuffer
    {
        let frameFloats = perFrame * Self.dim
        let tokens = try makeBuffer(chosen.count * frameFloats * 4)
        let source = encoded.contents().assumingMemoryBound(to: Float.self)
        let target = tokens.contents().assumingMemoryBound(to: Float.self)
        let registerFloats = (Self.specialTokens - 1) * Self.dim
        let camera = try weights.floats("camera_token", shape: [1, 2, 1, Self.dim])
        let register = try weights.floats("register_token", shape: [1, 2, Self.specialTokens - 1, Self.dim])
        for (index, photo) in chosen.enumerated()
        {
            let frame = target + index * frameFloats
            let kind = index == 0 ? 0 : 1
            memcpy(frame, source + photo * frameFloats, frameFloats * 4)
            for k in 0..<Self.dim
            {
                frame[k] = camera[kind * Self.dim + k]
            }
            for k in 0..<registerFloats
            {
                frame[Self.dim + k] = register[kind * registerFloats + k]
            }
        }
        return tokens
    }

    /// Writes [images, special + patches, dim], where the special tokens are still empty, and a description of each whole photo.
    private func encodeImages(
        _ images: [PixelImage], rows: Int, columns: Int, into tokens: MTLBuffer, classes: MTLBuffer, progress: (Double) throws -> Void
    ) throws
    {
        let bytes = columns * rows * Self.patch * Self.patch * 4
        let perFrame = rows * columns + Self.prefixTokens
        let outFloats = (rows * columns + Self.specialTokens) * Self.dim
        let pixels = try makeBuffer(images.count * bytes)
        let hidden = try makeBuffer(Self.framesAtOnce * perFrame * Self.encoderDim * 4)
        for (index, image) in images.enumerated()
        {
            memcpy(pixels.contents() + index * bytes, image.pixels.contents(), bytes)
        }
        let turn = Builder.Turn(rows: rows, columns: columns, special: Self.prefixTokens)
        for start in stride(from: 0, to: images.count, by: Self.framesAtOnce)
        {
            try progress(Double(start) / Double(images.count))
            let shape = [min(Self.framesAtOnce, images.count - start), perFrame, Self.encoderDim]
            let embed = try embedding(shape, rows: rows, columns: columns)
            try run { try embed.encode($0, inputs: ["pixels": (pixels, start * bytes)], weights: { $0 }, outputs: ["y": (hidden, 0)]) }
            try runEncoder(hidden, shape, turn)
            let finish = try encoderOutput(shape)
            try run {
                try finish.encode(
                    $0, inputs: ["x": (hidden, 0)], weights: { $0 },
                    outputs: ["tokens": (tokens, start * outFloats * 4), "class": (classes, start * Self.encoderDim * 4)])
            }
        }
        try wait()
    }

    /// Turns pixels into one token per patch, after the encoder's own ones.
    private func embedding(_ shape: [Int], rows: Int, columns: Int) throws -> Program
    {
        try program("embed \(shape[0]) \(rows)") { b in
            let pixels = b.input("pixels", [shape[0], rows * Self.patch, columns * Self.patch, 4], .uInt8)
            let patches = b.patches(pixels, "encoder.patch_embed.proj", dim: shape[2], patch: Self.patch)
            let prefix = [("encoder.cls_token", 1), ("encoder.storage_tokens", 4)].map { name, count in
                b.graph.broadcast(b.full(b.weight(name, [1, count, shape[2]])), shape: [shape[0], count, shape[2]].ns, name: nil)
            }
            return ["y": b.graph.concatTensors(prefix + [b.full(patches)], dimension: 1, name: nil)]
        }
    }

    /// In the first two blocks attention scores reach 5 million before they are scaled, far more than 16 bits hold. Later ones stay below 1000.
    private func runEncoder(_ hidden: MTLBuffer, _ shape: [Int], _ turn: Builder.Turn) throws
    {
        for layer in 0..<Self.encoderDepth
        {
            try run {
                try localBlock(shape, epsilon: 1e-5, heads: Self.encoderHeads, turn: turn, full: layer < 2)
                    .encode($0, inputs: ["x": (hidden, 0)], weights: { "encoder.blocks.\(layer)." + $0 }, outputs: ["y": (hidden, 0)])
            }
        }
    }

    private func encoderOutput(_ shape: [Int]) throws -> Program
    {
        try program("finish \(shape)") { b in
            let g = b.graph
            let x = b.norm(b.input("x", shape, .float32), "encoder.norm", epsilon: 1e-5)
            let patches = g.sliceTensor(x, dimension: 1, start: Self.prefixTokens, length: shape[1] - Self.prefixTokens, name: nil)
            let projected = b.full(b.linear(b.cast(patches), "encoder_proj", shape[2], Self.dim))
            let empty = g.constant(0, shape: [shape[0], Self.specialTokens, Self.dim].ns, dataType: .float32)
            let whole = g.reshape(
                g.sliceTensor(x, dimension: 1, start: 0, length: 1, name: nil), shape: [shape[0], shape[2]].ns, name: nil)
            return [
                "tokens": g.concatTensors([empty, projected], dimension: 1, name: nil),
                "class": g.addition(whole, g.constant(0, dataType: .float32), name: nil)
            ]
        }
    }

    /// Runs the two blocks in turn, in place. Returns [frames, special, 2 * dim]: the special tokens after the last block of either kind.
    private func alternate(_ tokens: MTLBuffer, frames: Int, rows: Int, columns: Int, progress: (Double) throws -> Void) throws -> MTLBuffer
    {
        let perFrame = rows * columns + Self.specialTokens
        let dim = Self.dim
        let special = Self.specialTokens
        let scratch = try AttentionScratch(self, tokens: frames * perFrame, dim: dim)
        let result = try makeBuffer(frames * special * 2 * dim * 4)
        let source = tokens.contents().assumingMemoryBound(to: Float.self)
        let target = result.contents().assumingMemoryBound(to: Float.self)
        func keepSpecial(_ half: Int) throws
        {
            try wait()
            for f in 0..<frames
            {
                for t in 0..<special
                {
                    memcpy(target + ((f * special + t) * 2 + half) * dim, source + (f * perFrame + t) * dim, dim * 4)
                }
            }
        }
        let own = try upload(gates("frame_block."))
        let shared = try upload(gates("global_block."))
        let turn = Builder.Turn(rows: rows, columns: columns, special: special)
        for step in 0..<Self.steps
        {
            try progress(Double(step) / Double(Self.steps))
            let gate = step * 3 * dim * 4
            for start in stride(from: 0, to: frames, by: Self.framesAtOnce)
            {
                let n = min(Self.framesAtOnce, frames - start)
                let offset = start * perFrame * dim * 4
                try run {
                    try localBlock([n, perFrame, dim], epsilon: 1e-5, heads: Self.heads, normalized: true, turn: turn, isGated: true)
                        .encode(
                            $0, inputs: ["x": (tokens, offset), "gates": (own, gate)], weights: { "frame_block." + $0 },
                            outputs: ["y": (tokens, offset)])
                }
            }
            if step == Self.steps - 1
            {
                try keepSpecial(0)
            }
            try mixingBlock(
                tokens, frames: frames, perFrame: perFrame, dim: dim, prefix: "global_block.", heads: Self.heads, normalized: true,
                gates: (shared, gate), scratch: scratch)
        }
        try keepSpecial(1)
        return result
    }

    /// Factors for a block's parts at each step, [steps, 3 * dim]. They tell the block how far along it is.
    private func gates(_ prefix: String) throws -> [Float]
    {
        let hidden = 64
        let half = hidden / 2
        let out = 3 * Self.dim
        let name = prefix + "depth_scale.proj."
        let w0 = try weights.floats(name + "0.weight", shape: [hidden, 2 * hidden])
        let b0 = try weights.floats(name + "0.bias", shape: [hidden])
        let w1 = try weights.floats(name + "2.weight", shape: [out, hidden])
        let b1 = try weights.floats(name + "2.bias", shape: [out])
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
    private func readCameras(_ special: MTLBuffer, frames: Int) throws -> (cameras: [Float], pairs: [Float])
    {
        let dim = 2 * Self.dim
        let count = Self.specialTokens
        let shape = [frames, count, dim]
        let numbers = PoseAveraging.numbers
        try run { commands in
            let start = try program("head start \(frames)", full: true) { b in
                ["y": b.norm(b.input("x", shape, .float32), "token_norm", epsilon: 1e-5)]
            }
            try start.encode(commands, inputs: ["x": (special, 0)], weights: { "camera_head." + $0 }, outputs: ["y": (special, 0)])
        }
        let scratch = try AttentionScratch(self, tokens: frames * count, dim: dim, full: true)
        for layer in 0..<4
        {
            try mixingBlock(
                special, frames: frames, perFrame: count, dim: dim, prefix: "camera_head.trunk.\(layer).", heads: 16, normalized: false,
                scratch: scratch)
        }
        let features = try makeBuffer(frames * dim * 4)
        let cameras = try makeBuffer(frames * 9 * 4)
        let pairs = try makeBuffer(frames * frames * numbers * 4)
        try run { commands in
            let read = try program("head end \(frames)", full: true) { b in
                let first = b.graph.reshape(
                    b.graph.sliceTensor(b.input("x", shape, .float32), dimension: 1, start: 0, length: 1, name: nil),
                    shape: [frames, dim].ns, name: nil)
                let x = b.norm(first, "trunk_norm", epsilon: 1e-5)
                return [
                    "features": x, "cameras": b.linear(b.gelu(b.linear(x, "camera_branch.0", dim, dim / 2)), "camera_branch.2", dim / 2, 9)
                ]
            }
            try read.encode(
                commands, inputs: ["x": (special, 0)], weights: { "camera_head." + $0 },
                outputs: ["features": (features, 0), "cameras": (cameras, 0)])
        }
        for i in 0..<frames
        {
            try run { commands in
                let compare = try program("pairs \(frames)", full: true) { b in
                    let g = b.graph
                    let one = g.broadcast(b.input("one", [1, dim], .float32), shape: [frames, dim].ns, name: nil)
                    var x = g.concatTensors([one, b.input("all", [frames, dim], .float32)], dimension: 1, name: nil)
                    x = g.reLU(with: b.linear(x, "rel_backbone.0", 2 * dim, dim), name: nil)
                    x = g.reLU(with: b.linear(x, "rel_backbone.2", dim, dim), name: nil)
                    return [
                        "y": g.concatTensors(
                            [("t", 3), ("qvec", 4), ("l_params", 21), ("conf", 1)].map { b.linear(x, "fc_rel_" + $0.0, dim, $0.1) },
                            dimension: 1, name: nil)
                    ]
                }
                try compare.encode(
                    commands, inputs: ["one": (features, i * dim * 4), "all": (features, 0)], weights: { "rel_head." + $0 },
                    outputs: ["y": (pairs, i * frames * numbers * 4)])
            }
        }
        try wait()
        return (cameras.array(of: Float.self, count: frames * 9), pairs.array(of: Float.self, count: frames * frames * numbers))
    }

    /// Runs the network on photos and writes what goes in and comes out to files that `Scripts/check-vggt-mu.py` compares with the original.
    public static func dump(_ photos: PhotoSet, device: MTLDevice, weights: URL, precision: Precision, to folder: URL) throws
    {
        let network = try VGGTMu(device: device, weights: weights, precision: precision)
        let infos = photos.infos
        let size = network.inputSize(width: infos[0].width, height: infos[0].height)
        var images: [PixelImage] = []
        try photos.process(
            Array(infos.indices),
            { (.crop(origin: .zero, size: [Float(infos[$0].width), Float(infos[$0].height)]), size.width, size.height) }
        ) { images += $0.map(\.image) }
        network.keepsTokens = true
        let embeddings = try network.predict(images).embeddings
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: ["count": images.count, "width": size.width, "height": size.height]).write(
            to: folder.appending(path: "info.json"))
        try images.map { Data(bytes: $0.pixels.contents(), count: size.width * size.height * 4) }.reduce(Data(), +).write(
            to: folder.appending(path: "pixels.bin"))
        for (name, values) in [
            ("embeddings", embeddings.flatMap { $0 }), ("special", network.raw.special), ("cameras", network.raw.cameras),
            ("pairs", network.raw.pairs)
        ]
        {
            try values.withUnsafeBytes { Data($0) }.write(to: folder.appending(path: name + ".bin"))
        }
    }
}
