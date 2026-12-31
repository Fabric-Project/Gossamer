import Foundation
import Metal
import simd

/// Finds the features of photos on the GPU.
final class FeatureFinder
{
    private static let levels = 3, baseBlur: Float = 1.6
    /// Photos to work on together. Each takes about 70 MB at 1600 pixels.
    private static let atOnce = 4
    /// Parts along the longest side that give equally many features.
    private static let parts = 16
    /// Most points to consider per photo, before the largest are chosen.
    private static let candidates = 1 << 17
    /// Keypoints that are described side by side, and the numbers of fast memory each has. Matches `kHistogramSize` in Features.metal.
    private static let threadsPerGroup = 32, histogramSize = 128
    /// The most samples of a slanted detail. Matches `slantedDescriptors` in Features.metal.
    private static let slantedSamples = 28 * 28

    private let gpu: GPU
    /// By radius and direction, compiled when first needed
    private var blurs: [SIMD2<Int32>: MTLComputePipelineState] = [:]
    private let brightness, halve, extrema, orientations, descriptors, shapes, slantedOrientations,
        slantedDescriptors: MTLComputePipelineState

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        func pipeline(_ name: String) throws -> MTLComputePipelineState
        {
            try gpu.pipeline(name, in: "Features")
        }
        brightness = try pipeline("brightness")
        halve = try pipeline("halve")
        extrema = try pipeline("extrema")
        orientations = try pipeline("orientations")
        descriptors = try pipeline("descriptors")
        shapes = try pipeline("shapes")
        slantedOrientations = try pipeline("slantedOrientations")
        slantedDescriptors = try pipeline("slantedDescriptors")
    }

    /// At most `limit` features per photo. Large ones are the most reliable, but the largest of a photo may all sit in one
    /// busy texture. So every part of the photo first gives its largest one, then its second largest, and so on.
    /// `contrast` is the least a feature must stand out, as a share of the brightest. `slanted` recognizes surfaces from other sides, but
    /// takes several times as long. `keeps` may leave some out by where they are in which image.
    func find(
        _ images: [PixelImage], limit: Int = 8192, contrast: Float = 0.02 / 3, slanted: Bool = false,
        where keeps: ((Int, SIMD2<Float>) -> Bool)? = nil
    ) throws -> [Features]
    {
        try stride(from: 0, to: images.count, by: Self.atOnce).flatMap { start in
            try autoreleasepool {
                try findTogether(Array(images[start..<min(start + Self.atOnce, images.count)]), limit, contrast, slanted) { i, at in
                    keeps?(start + i, at) ?? true
                }
            }
        }
    }

    private func findTogether(
        _ images: [PixelImage], _ limit: Int, _ contrast: Float, _ slanted: Bool, _ keeps: (Int, SIMD2<Float>) -> Bool
    ) throws -> [Features]
    {
        // Small photos are doubled first, which finds many more small features.
        let zooms = images.map { max($0.width, $0.height) <= 1600 ? 2 : 1 }
        let octaves = zip(images, zooms).map { Self.octaves(width: $0.width * $1, height: $0.height * $1) }
        let pyramids = try octaves.enumerated().map { slot, list in
            try buffer("pyramid", slot, list.reduce(0) { $0 + Int($1.width * $1.height) } * (Self.levels + 3) * 4)
        }
        let all = try findKeypoints(images, zooms, octaves, pyramids, contrast)
        var chosen = images.indices.map { index in
            let kept = all[index].filter { keeps(index, Self.position($0) / Float(zooms[index])) }
            return Self.choose(kept, limit, longestSide: max(images[index].width, images[index].height) * zooms[index])
        }
        var forms = slanted ? try findShapes(chosen, octaves, pyramids) : []
        let angles = try chosen.indices.map { try buffer("angles", $0, chosen[$0].count * 8) }
        try describe(
            "orient features", slanted ? slantedOrientations : orientations, chosen, octaves, pyramids, forms, slanted, into: angles)
        for i in chosen.indices
        {
            let oriented = Self.oriented(chosen[i], angles[i]).prefix(limit)
            chosen[i] = oriented.map(\.keypoint)
            if slanted
            {
                forms[i] = oriented.map { forms[i][$0.place] }
            }
        }
        let bytes = try chosen.indices.map { try buffer("descriptors", $0, chosen[$0].count * Features.descriptorSize) }
        try describe(
            "describe features", slanted ? slantedDescriptors : descriptors, chosen, octaves, pyramids, forms, slanted, into: bytes)
        return images.indices.map { Self.features(images[$0], zoom: zooms[$0], chosen[$0], bytes[$0]) }
    }

    /// Per keypoint, how a round detail there would look from the side it is seen from
    private func findShapes(_ keypoints: [[Keypoint]], _ octaves: [[Octave]], _ pyramids: [MTLBuffer]) throws -> [[SIMD4<Float>]]
    {
        let found = try keypoints.indices.map { try buffer("shapes", $0, keypoints[$0].count * 16) }
        try describe("shape features", shapes, keypoints, octaves, pyramids, [], true, into: found)
        return keypoints.indices.map { found[$0].array(of: SIMD4<Float>.self, count: keypoints[$0].count) }
    }

    /// In pixels of the photo, once divided by how much it was enlarged
    private static func position(_ keypoint: Keypoint) -> SIMD2<Float>
    {
        SIMD2(keypoint.x, keypoint.y) * Float(1 << keypoint.octave) + 0.5
    }

    private func buffer(_ name: String, _ slot: Int, _ length: Int) throws -> MTLBuffer
    {
        try gpu.buffer("features.\(name).\(slot)", length: length)
    }

    /// All places that stand out, in any order
    private func findKeypoints(_ images: [PixelImage], _ zooms: [Int], _ octaves: [[Octave]], _ pyramids: [MTLBuffer], _ contrast: Float)
        throws -> [[Keypoint]]
    {
        let counts = try gpu.buffer("features.counts", length: images.count * 4)
        let found = try images.indices.map { try buffer("found", $0, Self.candidates * MemoryLayout<Keypoint>.stride) }
        try gpu.run("find features") { commands in
            try commands.clear(counts, length: images.count * 4)
            for i in images.indices
            {
                try encodePyramid(commands, images[i], zoom: zooms[i], octaves[i], pyramids[i])
                try commands.compute { encoder in
                    encoder.set(extrema, [0: pyramids[i], 3: counts, 4: found[i]], offsets: [3: i * 4])
                    encoder.setValue(Self.candidates, index: 2)
                    encoder.setConstant(contrast, index: 5)
                    for octave in octaves[i]
                    {
                        encoder.setConstant(octave, index: 1)
                        encoder.dispatchThreads(
                            MTLSize(width: Int(octave.width) - 2, height: Int(octave.height) - 2, depth: Self.levels),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
                    }
                }
            }
        }
        return images.indices.map { i in
            let count = Int(counts.contents().load(fromByteOffset: i * 4, as: UInt32.self))
            return found[i].array(of: Keypoint.self, count: min(count, Self.candidates))
        }
    }

    /// The largest ones of every part of a photo, at most `limit` in all
    private static func choose(_ all: [Keypoint], _ limit: Int, longestSide: Int) -> [Keypoint]
    {
        // The GPU finds them in any order, so break ties by position to always get the same result.
        let sorted = all.sorted { ($0.size, $0.y, $0.x) > ($1.size, $1.y, $1.x) }
        guard sorted.count > limit else
        {
            return sorted
        }
        let side = Float(longestSide) / Float(parts)
        var counts = [Int](repeating: 0, count: parts * parts)
        let turns = sorted.indices.map { k -> (turn: Int, k: Int) in
            let at = SIMD2(sorted[k].x, sorted[k].y) * Float(1 << sorted[k].octave) / side
            let part = min(Int(at.y), parts - 1) * parts + min(Int(at.x), parts - 1)
            defer { counts[part] += 1 }
            return (counts[part], k)
        }
        return turns.sorted { $0 < $1 }.prefix(limit).map { sorted[$0.k] }
    }

    /// One keypoint for each of the up to two directions that were found at every place, with the number of that place
    private static func oriented(_ keypoints: [Keypoint], _ angles: MTLBuffer) -> [(keypoint: Keypoint, place: Int)]
    {
        let angles = angles.contents().assumingMemoryBound(to: SIMD2<Float>.self)
        var result: [(keypoint: Keypoint, place: Int)] = []
        result.reserveCapacity(keypoints.count * 2)
        for (k, var keypoint) in keypoints.enumerated()
        {
            for n in 0..<2 where angles[k][n] > -50
            {
                keypoint.angle = angles[k][n]
                result.append((keypoint, k))
            }
        }
        return result
    }

    private static func features(_ image: PixelImage, zoom: Int, _ keypoints: [Keypoint], _ descriptors: MTLBuffer) -> Features
    {
        var result = Features()
        for keypoint in keypoints
        {
            let at = position(keypoint) / Float(zoom)
            result.positions.append(at)
            result.scales.append(keypoint.size / Float(zoom))
            result.colors.append(color(image, Int(at.x), Int(at.y)))
        }
        result.descriptors = descriptors.array(of: UInt8.self, count: keypoints.count * Features.descriptorSize)
        return result
    }

    private static func octaves(width: Int, height: Int) -> [Octave]
    {
        var result: [Octave] = []
        var (w, h, offset) = (width, height, 0)
        while min(w, h) >= 16
        {
            result.append(Octave(width: UInt32(w), height: UInt32(h), offset: UInt32(offset), index: UInt32(result.count)))
            offset += w * h * (levels + 3)
            w = w / 2
            h = h / 2
        }
        return result
    }

    /// The photo at ever smaller sizes, and each size at ever stronger blur.
    private func encodePyramid(_ commands: MTLCommandBuffer, _ image: PixelImage, zoom: Int, _ octaves: [Octave], _ pyramid: MTLBuffer)
        throws
    {
        guard let first = octaves.first else
        {
            return
        }
        let plane = Int(first.width * first.height) * 4
        let spare = try gpu.buffer("features.spare", length: plane)
        let start = try gpu.buffer("features.start", length: plane)
        try commands.compute { encoder in
            encoder.set(brightness, [0: image.pixels, 3: start])
            encoder.setConstant(SIMD2(UInt32(image.width), UInt32(image.height)), index: 1)
            encoder.setValue(zoom, index: 2)
            Self.dispatch(encoder, first)
            let before = 0.5 * Float(zoom) // How blurred photos are to begin with
            let sigma = (Self.baseBlur * Self.baseBlur - before * before).squareRoot()
            try encodeBlur(encoder, from: (start, 0), to: (pyramid, 0), spare: spare, first, sigma)
            for (index, octave) in octaves.enumerated()
            {
                if index > 0
                {
                    encodeHalf(encoder, pyramid, of: octaves[index - 1], into: octave)
                }
                try encodeLevels(encoder, pyramid, spare: spare, octave)
            }
        }
    }

    private static func dispatch(_ encoder: MTLComputeCommandEncoder, _ octave: Octave)
    {
        encoder.dispatchThreads(
            MTLSize(width: Int(octave.width), height: Int(octave.height), depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
    }

    /// The first level of an octave from a level of the one before that is twice as blurred
    private func encodeHalf(_ encoder: MTLComputeCommandEncoder, _ pyramid: MTLBuffer, of larger: Octave, into octave: Octave)
    {
        let source = Int(larger.offset) + Self.levels * Int(larger.width * larger.height)
        encoder.set(halve, [0: pyramid, 2: pyramid], offsets: [0: source * 4, 2: Int(octave.offset) * 4])
        encoder.setConstant(SIMD2(larger.width, larger.height), index: 1)
        Self.dispatch(encoder, octave)
    }

    /// Each level from the one before
    private func encodeLevels(_ encoder: MTLComputeCommandEncoder, _ pyramid: MTLBuffer, spare: MTLBuffer, _ octave: Octave) throws
    {
        let length = Int(octave.width * octave.height) * 4
        let base = Int(octave.offset) * 4
        for level in 1..<Self.levels + 3
        {
            let before = Self.baseBlur * exp2(Float(level - 1) / Float(Self.levels))
            let after = Self.baseBlur * exp2(Float(level) / Float(Self.levels))
            try encodeBlur(
                encoder, from: (pyramid, base + (level - 1) * length), to: (pyramid, base + level * length), spare: spare, octave,
                (after * after - before * before).squareRoot())
        }
    }

    /// First along the rows, then along the columns
    private func encodeBlur(
        _ encoder: MTLComputeCommandEncoder, from: (buffer: MTLBuffer, offset: Int), to: (buffer: MTLBuffer, offset: Int), spare: MTLBuffer,
        _ octave: Octave, _ sigma: Float
    ) throws
    {
        let radius = Int32((4 * sigma).rounded(.up))
        let kernel = (-radius...radius).map { exp(-Float($0 * $0) / (2 * sigma * sigma)) }
        let sum = kernel.reduce(0, +)
        let weights = kernel.map { $0 / sum }
        let middle = (buffer: spare, offset: 0)
        for (input, output, isUpright) in [(from, middle, false), (middle, to, true)]
        {
            encoder.set(
                try blur(radius: radius, isUpright: isUpright), [0: input.buffer, 3: output.buffer],
                offsets: [0: input.offset, 3: output.offset])
            encoder.setConstant(SIMD2(octave.width, octave.height), index: 1)
            encoder.setBytes(weights, length: weights.count * 4, index: 2)
            Self.dispatch(encoder, octave)
        }
    }

    private func blur(radius: Int32, isUpright: Bool) throws -> MTLComputePipelineState
    {
        let key = SIMD2(radius, isUpright ? 1 : 0)
        if let pipeline = blurs[key]
        {
            return pipeline
        }
        let constants = MTLFunctionConstantValues()
        withUnsafeBytes(of: radius) { constants.setConstantValue($0.baseAddress!, type: .int, index: 0) }
        withUnsafeBytes(of: isUpright) { constants.setConstantValue($0.baseAddress!, type: .bool, index: 1) }
        let pipeline = try gpu.pipeline("blur", in: "Features", constants: constants)
        blurs[key] = pipeline
        return pipeline
    }

    /// Runs `pipeline` for every keypoint of every photo. A whole thread group takes each slanted one, and a single thread each other one.
    private func describe(
        _ stage: String, _ pipeline: MTLComputePipelineState, _ keypoints: [[Keypoint]], _ octaves: [[Octave]], _ pyramids: [MTLBuffer],
        _ shapes: [[SIMD4<Float>]], _ slanted: Bool, into output: [MTLBuffer]
    ) throws
    {
        try gpu.run(stage) { commands in
            try commands.compute { encoder in
                for i in keypoints.indices where !keypoints[i].isEmpty
                {
                    encoder.set(pipeline, [0: pyramids[i], 2: try gpu.upload(keypoints[i], as: "features.keypoints.\(i)"), 3: output[i]])
                    encoder.setBytes(octaves[i], length: octaves[i].count * MemoryLayout<Octave>.stride, index: 1)
                    encoder.setValue(octaves[i].count, index: 4)
                    if !shapes.isEmpty
                    {
                        encoder.setBuffer(try gpu.upload(shapes[i], as: "features.forms.\(i)"), offset: 0, index: 5)
                    }
                    let histograms = Self.threadsPerGroup * Self.histogramSize * 4
                    if slanted
                    {
                        encoder.setThreadgroupMemoryLength(Self.slantedSamples * 4, index: 0)
                        encoder.setThreadgroupMemoryLength(histograms, index: 1)
                        encoder.dispatch(groups: keypoints[i].count, threads: Self.threadsPerGroup)
                        continue
                    }
                    encoder.setThreadgroupMemoryLength(histograms, index: 0)
                    encoder.setBuffer(try gpu.upload(Self.orderBySize(keypoints[i]), as: "features.order.\(i)"), offset: 0, index: 6)
                    encoder.dispatchThreads(
                        MTLSize(width: keypoints[i].count, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: Self.threadsPerGroup, height: 1, depth: 1))
                }
            }
        }
    }

    /// The numbers of the keypoints, those that cover similarly many pixels together. Threads that run side by side take as long as the slowest.
    private static func orderBySize(_ keypoints: [Keypoint]) -> [UInt32]
    {
        // Positive floats sort like their bits, and plain numbers sort several times faster than with a closure.
        keypoints.enumerated().map { UInt64($1.blur.bitPattern) << 32 | UInt64($0) }.sorted().map { UInt32(truncatingIfNeeded: $0) }
    }

    /// Mean of 3 x 3 pixels, which has less noise than one.
    private static func color(_ image: PixelImage, _ x: Int, _ y: Int) -> SIMD3<UInt8>
    {
        let pixels = image.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        var sum = SIMD4<UInt32>.zero
        var count: UInt32 = 0
        for v in max(y - 1, 0)...min(max(y, 0) + 1, image.height - 1)
        {
            for u in max(x - 1, 0)...min(max(x, 0) + 1, image.width - 1)
            {
                sum &+= SIMD4<UInt32>(truncatingIfNeeded: pixels[v * image.width + u])
                count += 1
            }
        }
        return SIMD3(UInt8(sum.x / count), UInt8(sum.y / count), UInt8(sum.z / count))
    }
}
