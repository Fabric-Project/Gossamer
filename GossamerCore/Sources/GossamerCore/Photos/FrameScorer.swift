import AVFoundation
import CoreVideo
import Metal

/// How sharp the frames of a movie are and how far the picture moves between them, measured on the GPU while the next ones are decoded.
final class FrameScorer
{
    /// Frames per command buffer, and how many of those may wait for the GPU
    private static let atOnce = 16, waiting = 3
    // These match Frames.metal.
    private static let side = 12, reach = 12, apart = 10

    /// Each frame is compared with those this many before it.
    private let spans: [Int]
    private let gpu: GPU, sharpness, shrink, stay, follow: MTLComputePipelineState, textures: CVMetalTextureCache
    /// Of a frame, of the small copy in which movement is measured, and how many patches that has
    private let size, small: SIMD2<Int>, cell: Int, patches: SIMD2<Int>
    /// Each has room for all frames that the GPU may still need. `pictures` also serve the next frame.
    private let rows, pictures, still, best: MTLBuffer
    private let rowCount, patchCount, area: Int
    private static let places = (waiting + 1) * atOnce
    private var next: [CVPixelBuffer] = [], batches: [Batch] = [], count = 0
    /// Of all frames that the GPU is done with, in order
    private(set) var scores: [Score] = []

    /// A slow picture moves by less than a pixel of the small copy from one frame to the next, which would count as nothing. So frames are
    /// also compared with one a quarter of a second earlier, and with some between if it could have moved out of reach by then.
    static func spans(rate: Double) -> [Int]
    {
        let most = min(max(Int((rate / 4).rounded()), 1), places - atOnce)
        var spans = [1]
        while spans.last! < most
        {
            spans.append(min(spans.last! * 8, most))
        }
        return spans
    }

    init(width: Int, height: Int, gpu: GPU, spans: [Int] = [1]) throws
    {
        self.gpu = gpu
        self.spans = spans
        func pipeline(_ name: String) throws -> MTLComputePipelineState
        {
            try gpu.pipeline(name, in: "Frames")
        }
        sharpness = try pipeline("sharpness")
        shrink = try pipeline("shrink")
        stay = try pipeline("stay")
        follow = try pipeline("follow")
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(nil, nil, gpu.device, nil, &cache)
        guard let cache else
        {
            throw GossamerError.gpu("no texture cache")
        }
        textures = cache
        size = SIMD2(width, height)
        cell = max(1, max(width, height) / 96)
        small = SIMD2(width / cell, height / cell)
        func along(_ length: Int) -> Int
        {
            max((length - 2 * Self.reach - Self.side) / Self.apart + 1, 0)
        }
        let fits = min(small.x, small.y) > 2 * Self.reach + Self.side
        patches = fits ? SIMD2(along(small.x), along(small.y)) : .zero
        rowCount = max((height - 1) / 2, 0)
        patchCount = patches.x * patches.y
        area = small.x * small.y
        let places = Self.places
        func buffer(_ length: Int) throws -> MTLBuffer
        {
            guard let buffer = gpu.device.makeBuffer(length: max(length * places, 16), options: .storageModeShared) else
            {
                throw GossamerError.gpu("not enough memory for the movie")
            }
            return buffer
        }
        rows = try buffer(rowCount * 4)
        pictures = try buffer(area)
        still = try buffer(patchCount * 4 * spans.count)
        best = try buffer(patchCount * 4 * spans.count)
    }

    /// Adds the next frame, of which the first plane is brightness.
    func add(_ frame: CVPixelBuffer) throws
    {
        next.append(frame)
        if next.count == Self.atOnce
        {
            try submit()
        }
    }

    /// Waits for all frames.
    func finish() throws
    {
        try submit()
        while !batches.isEmpty
        {
            try collect()
        }
    }

    private func submit() throws
    {
        guard !next.isEmpty else
        {
            return
        }
        try Interruption.check()
        if batches.count == Self.waiting
        {
            try collect()
        }
        let commands = try gpu.makeCommands()
        let frames = count..<count + next.count
        for frame in frames
        {
            memset(rows.contents() + frame % Self.places * rowCount * 4, 0, rowCount * 4)
        }
        guard let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent) else
        {
            throw GossamerError.gpu("no compute encoder")
        }
        let kept = try encode(frames, encoder)
        commands.commit()
        batches.append(Batch(commands: commands, first: count, count: next.count, frames: next, textures: kept))
        count += next.count
        next = []
    }

    /// Returns the textures, which must stay until the GPU is done.
    private func encode(_ frames: Range<Int>, _ encoder: MTLComputeCommandEncoder) throws -> [CVMetalTexture]
    {
        defer { encoder.endEncoding() }
        let kept = try zip(frames, next).map { frame, pixels in
            let texture = try makeTexture(pixels)
            encodeSharpness(encoder, texture.metal, place: frame % Self.places)
            return texture.kept
        }
        if patchCount > 0
        {
            let reached = 2 * Self.reach + 1
            encodeMovement(
                encoder, frames, stay, MTLSize(width: patches.x, height: patches.y, depth: 1), MTLSize(width: 8, height: 4, depth: 1))
            encodeMovement(
                encoder, frames, follow, MTLSize(width: reached, height: reached, depth: patchCount),
                MTLSize(width: reached, height: 5, depth: 1))
        }
        return kept
    }

    private func makeTexture(_ frame: CVPixelBuffer) throws -> (kept: CVMetalTexture, metal: MTLTexture)
    {
        var texture: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, textures, frame, nil, .r8Unorm, size.x, size.y, 0, &texture)
        guard let texture, let metal = CVMetalTextureGetTexture(texture) else
        {
            throw GossamerError.gpu("the GPU can't read the movie's frames")
        }
        return (texture, metal)
    }

    /// Also makes the small copy in which movement is measured.
    private func encodeSharpness(_ encoder: MTLComputeCommandEncoder, _ texture: MTLTexture, place: Int)
    {
        let group = MTLSize(width: 8, height: 8, depth: 1)
        encoder.setTexture(texture, index: 0)
        encoder.set(sharpness, [0: rows], offsets: [0: place * rowCount * 4])
        encoder.dispatchThreads(MTLSize(width: (size.x - 2 + 31) / 32, height: rowCount, depth: 1), threadsPerThreadgroup: group)
        encoder.set(shrink, [0: pictures], offsets: [0: place * area])
        encoder.setValue(small.x, index: 1)
        encoder.setValue(cell, index: 2)
        encoder.dispatchThreads(MTLSize(width: small.x, height: small.y, depth: 1), threadsPerThreadgroup: group)
    }

    /// Compares each frame with earlier ones, once what it needs is done.
    private func encodeMovement(
        _ encoder: MTLComputeCommandEncoder, _ frames: Range<Int>, _ pipeline: MTLComputePipelineState, _ threads: MTLSize, _ group: MTLSize
    )
    {
        encoder.memoryBarrier(scope: .buffers)
        for frame in frames
        {
            for (index, span) in spans.enumerated() where frame >= span
            {
                let place = frame % Self.places
                let result = (place * spans.count + index) * patchCount * 4
                encoder.set(
                    pipeline, [0: pictures, 1: pictures, 3: still, 4: best],
                    offsets: [0: (frame - span) % Self.places * area, 1: place * area, 3: result, 4: result])
                encoder.setValue(small.x, index: 2)
                encoder.setValue(patches.x, index: 5)
                encoder.dispatchThreads(threads, threadsPerThreadgroup: group)
            }
        }
    }

    /// Waits for the oldest batch.
    private func collect() throws
    {
        let batch = batches.removeFirst()
        try gpu.wait(for: batch.commands, "movie frames")
        for i in batch.first..<batch.first + batch.count
        {
            let place = i % Self.places
            let energy = UnsafeBufferPointer(
                start: (rows.contents() + place * rowCount * 4).assumingMemoryBound(to: UInt32.self), count: rowCount
            ).reduce(0) { $0 + Int($1) }
            scores.append(Score(movement: movement(i), sharpness: Float(energy) / Float(max(size.x * size.y / 2, 1))))
        }
    }

    /// How far the picture moved since the last frame, by the longest span over which it can't have moved out of reach
    private func movement(_ i: Int) -> Float
    {
        var pixels: Float = 0
        for (k, span) in spans.enumerated() where i >= span
        {
            if k > 0, (pixels * Float(spans[k - 1]) + 0.5) * Float(span) / Float(spans[k - 1]) > Float(Self.reach)
            {
                break
            }
            pixels = movedPixels(i % Self.places * spans.count + k) / Float(span)
        }
        return pixels / Float(small.x)
    }

    /// The middle one of how far the patches moved
    private func movedPixels(_ place: Int) -> Float
    {
        let found = UnsafeBufferPointer(
            start: (best.contents() + place * patchCount * 4).assumingMemoryBound(to: UInt32.self), count: patchCount)
        let across = 2 * Self.reach + 1
        let moves = found.filter { $0 != .max }.map { value -> Int in
            let number = Int(value & 1023) - 1
            guard number >= 0 else
            {
                return 0
            }
            let x = number % across - Self.reach
            let y = number / across - Self.reach
            return x * x + y * y
        }.sorted()
        return moves.isEmpty ? 0 : Float(moves[moves.count / 2]).squareRoot()
    }
}
