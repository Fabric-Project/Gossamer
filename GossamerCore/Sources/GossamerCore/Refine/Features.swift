import Foundation
import Metal
import simd

/// Points in a photo that can be found again in other photos, at sub-pixel precision (SIFT, Lowe 2004), with
/// square-rooted descriptors (Arandjelovic and Zisserman, 2012). `FeatureFinder` finds them.
struct Features: Sendable {
    static let descriptorSize = 128

    /// In pixels of the photo, where pixel centers sit at +0.5.
    var positions: [SIMD2<Float>] = []
    var scales: [Float] = []
    var colors: [SIMD3<UInt8>] = []
    /// 128 bytes per feature, 512 times a unit vector.
    var descriptors: [UInt8] = []

    var count: Int { positions.count }
}

extension PixelImage {
    /// Whether 9 x 9 pixels around `at` have another color on average than in `other`.
    func differs(from other: PixelImage, at: SIMD2<Float>, by limit: Int32 = 10) -> Bool {
        let a = pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self), b = other.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        let x = min(max(Int(at.x), 4), width - 5), y = min(max(Int(at.y), 4), height - 5)
        var sum = SIMD4<Int32>.zero
        for v in y - 4...y + 4 { for u in x - 4...x + 4 { sum &+= SIMD4<Int32>(truncatingIfNeeded: a[v * width + u]) &- SIMD4<Int32>(truncatingIfNeeded: b[v * width + u]) } }
        return max(abs(sum.x), abs(sum.y), abs(sum.z)) > limit * 81
    }
}

/// Finds the features of photos on the GPU.
final class FeatureFinder {
    /// Matches `Keypoint` in Features.metal.
    private struct Keypoint {
        var x, y: Float
        /// In pixels of the octave.
        var blur: Float
        var angle: Float
        var octave: UInt32
        /// Of the blurred image to read.
        var level: UInt32

        var size: Float { blur * Float(1 << octave) }
    }

    /// Matches `Octave` in Features.metal: where the blurred versions of one image size are.
    private struct Octave { var width, height, offset, index: UInt32 }

    private static let levels = 3, baseBlur: Float = 1.6
    /// Photos to work on together. Each takes about 70 MB at 1600 pixels.
    private static let atOnce = 4
    /// Parts along the longest side that give equally many features.
    private static let parts = 16
    /// Most points to consider per photo, before the largest are chosen.
    private static let candidates = 1 << 17

    private let gpu: GPU
    private let brightness, blur, halve, extrema, orientations, descriptors, shapes, slantedOrientations, slantedDescriptors: MTLComputePipelineState

    init(gpu: GPU) throws {
        self.gpu = gpu
        func pipeline(_ name: String) throws -> MTLComputePipelineState { try gpu.pipeline(name, in: "Features") }
        (brightness, blur, halve) = (try pipeline("brightness"), try pipeline("blur"), try pipeline("halve"))
        (extrema, orientations, descriptors) = (try pipeline("extrema"), try pipeline("orientations"), try pipeline("descriptors"))
        (shapes, slantedOrientations, slantedDescriptors) = (try pipeline("shapes"), try pipeline("slantedOrientations"), try pipeline("slantedDescriptors"))
    }

    /// At most `limit` features per photo. Large ones are the most reliable, but the largest of a photo may all sit in one
    /// busy texture. So every part of the photo first gives its largest one, then its second largest, and so on.
    /// `contrast` is the least a feature must stand out, as a share of the brightest. `slanted` recognizes surfaces from other sides, but
    /// takes several times as long. `keeps` may leave some out by where they are in which image.
    func find(_ images: [PixelImage], limit: Int = 8192, contrast: Float = 0.02 / 3, slanted: Bool = false, where keeps: ((Int, SIMD2<Float>) -> Bool)? = nil) throws -> [Features] {
        try stride(from: 0, to: images.count, by: Self.atOnce).flatMap { start in
            try autoreleasepool { try findTogether(Array(images[start..<min(start + Self.atOnce, images.count)]), limit, contrast, slanted) { i, at in keeps?(start + i, at) ?? true } }
        }
    }

    private func findTogether(_ images: [PixelImage], _ limit: Int, _ contrast: Float, _ slanted: Bool, _ keeps: (Int, SIMD2<Float>) -> Bool) throws -> [Features] {
        // Small photos are doubled first, which finds many more small features.
        let zooms = images.map { max($0.width, $0.height) <= 1600 ? 2 : 1 }
        let octaves = zip(images, zooms).map { Self.octaves(width: $0.width * $1, height: $0.height * $1) }
        let keypointSize = MemoryLayout<Keypoint>.stride
        func buffer(_ name: String, _ slot: Int, _ length: Int) throws -> MTLBuffer { try gpu.buffer("features.\(name).\(slot)", length: length) }
        let counts = try gpu.buffer("features.counts", length: images.count * 4)
        let pyramids = try octaves.enumerated().map { slot, list in
            try buffer("pyramid", slot, list.reduce(0) { $0 + Int($1.width * $1.height) } * (Self.levels + 3) * 4)
        }
        let found = try images.indices.map { try buffer("found", $0, Self.candidates * keypointSize) }

        try gpu.run("find features") { commands in
            try commands.clear(counts, length: images.count * 4)
            for i in images.indices {
                try encodePyramid(commands, images[i], zoom: zooms[i], octaves[i], pyramids[i])
                try commands.compute { encoder in
                    var most = UInt32(Self.candidates), peak = contrast
                    encoder.set(extrema, [0: pyramids[i], 3: counts, 4: found[i]], offsets: [3: i * 4])
                    encoder.setBytes(&most, length: 4, index: 2)
                    encoder.setBytes(&peak, length: 4, index: 5)
                    for var octave in octaves[i] {
                        encoder.setBytes(&octave, length: MemoryLayout<Octave>.stride, index: 1)
                        encoder.dispatchThreads(MTLSize(width: Int(octave.width) - 2, height: Int(octave.height) - 2, depth: Self.levels),
                                                threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
                    }
                }
            }
        }

        var chosen = images.indices.map { i -> [Keypoint] in
            let all = found[i].array(of: Keypoint.self, count: min(Int(counts.contents().load(fromByteOffset: i * 4, as: UInt32.self)), Self.candidates))
            // The GPU finds them in any order, so break ties by position to always get the same result.
            let sorted = all.filter { keeps(i, (SIMD2($0.x, $0.y) * Float(1 << $0.octave) + 0.5) / Float(zooms[i])) }.sorted { ($0.size, $0.y, $0.x) > ($1.size, $1.y, $1.x) }
            guard sorted.count > limit else { return sorted }
            let side = Float(max(images[i].width, images[i].height) * zooms[i]) / Float(Self.parts)
            var counts = [Int](repeating: 0, count: Self.parts * Self.parts)
            let turns = sorted.indices.map { k -> (turn: Int, k: Int) in
                let at = SIMD2(sorted[k].x, sorted[k].y) * Float(1 << sorted[k].octave) / side
                let part = min(Int(at.y), Self.parts - 1) * Self.parts + min(Int(at.x), Self.parts - 1)
                defer { counts[part] += 1 }
                return (counts[part], k)
            }
            return turns.sorted { $0 < $1 }.prefix(limit).map { sorted[$0.k] }
        }
        let angles = try chosen.indices.map { try buffer("angles", $0, chosen[$0].count * 8) }
        var forms: [[SIMD4<Float>]] = []
        if slanted {
            let found = try chosen.indices.map { try buffer("shapes", $0, chosen[$0].count * 16) }
            try describe("shape features", shapes, chosen, octaves, pyramids, into: found)
            forms = chosen.indices.map { found[$0].array(of: SIMD4<Float>.self, count: chosen[$0].count) }
        }
        try describe("orient features", slanted ? slantedOrientations : orientations, chosen, octaves, pyramids, forms, into: angles)
        for i in chosen.indices {
            let own = angles[i].contents().assumingMemoryBound(to: SIMD2<Float>.self)
            var oriented: [Keypoint] = [], shapesOf: [SIMD4<Float>] = []
            oriented.reserveCapacity(chosen[i].count * 2)
            for (k, var keypoint) in chosen[i].enumerated() {
                for n in 0..<2 where own[k][n] > -50 { keypoint.angle = own[k][n]; oriented.append(keypoint); if slanted { shapesOf.append(forms[i][k]) } }
            }
            chosen[i] = Array(oriented.prefix(limit))
            if slanted { forms[i] = Array(shapesOf.prefix(limit)) }
        }
        let bytes = try chosen.indices.map { try buffer("descriptors", $0, chosen[$0].count * Features.descriptorSize) }
        try describe("describe features", slanted ? slantedDescriptors : descriptors, chosen, octaves, pyramids, forms, into: bytes)

        return images.indices.map { i in
            var result = Features()
            for k in chosen[i] {
                let unit = Float(1 << k.octave), at = SIMD2(k.x * unit + 0.5, k.y * unit + 0.5) / Float(zooms[i])
                result.positions.append(at)
                result.scales.append(k.size / Float(zooms[i]))
                result.colors.append(Self.color(images[i], Int(at.x), Int(at.y)))
            }
            result.descriptors = bytes[i].array(of: UInt8.self, count: chosen[i].count * Features.descriptorSize)
            return result
        }
    }

    private static func octaves(width: Int, height: Int) -> [Octave] {
        var result: [Octave] = [], (w, h, offset) = (width, height, 0)
        while min(w, h) >= 16 {
            result.append(Octave(width: UInt32(w), height: UInt32(h), offset: UInt32(offset), index: UInt32(result.count)))
            offset += w * h * (levels + 3)
            (w, h) = (w / 2, h / 2)
        }
        return result
    }

    /// The photo at ever smaller sizes, and each size at ever stronger blur.
    private func encodePyramid(_ commands: MTLCommandBuffer, _ image: PixelImage, zoom: Int, _ octaves: [Octave], _ pyramid: MTLBuffer) throws {
        guard let first = octaves.first else { return }
        let plane = Int(first.width * first.height) * 4
        let spare = try gpu.buffer("features.spare", length: plane), start = try gpu.buffer("features.start", length: plane)
        try commands.compute { encoder in
            func dispatch(_ width: UInt32, _ height: UInt32) {
                encoder.dispatchThreads(MTLSize(width: Int(width), height: Int(height), depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
            }
            func encodeBlur(_ from: MTLBuffer, _ fromOffset: Int, _ toOffset: Int, _ octave: Octave, _ sigma: Float) {
                var radius = Int32((4 * sigma).rounded(.up)), size = SIMD2(octave.width, octave.height)
                let kernel = (-radius...radius).map { exp(-Float($0 * $0) / (2 * sigma * sigma)) }, sum = kernel.reduce(0, +)
                let weights = kernel.map { $0 / sum }
                for (input, inputOffset, output, outputOffset, var direction) in
                    [(from, fromOffset, spare, 0, SIMD2<Int32>(1, 0)), (spare, 0, pyramid, toOffset, SIMD2<Int32>(0, 1))] {
                    encoder.set(blur, [0: input, 5: output], offsets: [0: inputOffset, 5: outputOffset])
                    encoder.setBytes(&size, length: 8, index: 1)
                    encoder.setBytes(&radius, length: 4, index: 2)
                    encoder.setBytes(weights, length: weights.count * 4, index: 3)
                    encoder.setBytes(&direction, length: 8, index: 4)
                    dispatch(octave.width, octave.height)
                }
            }

            var size = SIMD2(UInt32(image.width), UInt32(image.height)), scale = UInt32(zoom)
            encoder.set(brightness, [0: image.pixels, 3: start])
            encoder.setBytes(&size, length: 8, index: 1)
            encoder.setBytes(&scale, length: 4, index: 2)
            dispatch(first.width, first.height)
            let before = 0.5 * Float(zoom) // How blurred photos are to begin with
            encodeBlur(start, 0, 0, first, (Self.baseBlur * Self.baseBlur - before * before).squareRoot())
            for (o, octave) in octaves.enumerated() {
                let length = Int(octave.width * octave.height) * 4, base = Int(octave.offset) * 4
                if o > 0 {
                    let larger = octaves[o - 1]
                    var size = SIMD2(larger.width, larger.height)
                    encoder.set(halve, [0: pyramid, 2: pyramid],
                                offsets: [0: (Int(larger.offset) + Self.levels * Int(larger.width * larger.height)) * 4, 2: base])
                    encoder.setBytes(&size, length: 8, index: 1)
                    dispatch(octave.width, octave.height)
                }
                for s in 1..<Self.levels + 3 {
                    let before = Self.baseBlur * exp2(Float(s - 1) / Float(Self.levels)), after = Self.baseBlur * exp2(Float(s) / Float(Self.levels))
                    encodeBlur(pyramid, base + (s - 1) * length, base + s * length, octave, (after * after - before * before).squareRoot())
                }
            }
        }
    }

    /// Runs `pipeline` for every keypoint of every photo.
    private func describe(_ stage: String, _ pipeline: MTLComputePipelineState, _ keypoints: [[Keypoint]], _ octaves: [[Octave]], _ pyramids: [MTLBuffer],
                          _ shapes: [[SIMD4<Float>]] = [], into output: [MTLBuffer]) throws {
        try gpu.run(stage) { commands in
            try commands.compute { encoder in
                for i in keypoints.indices where !keypoints[i].isEmpty {
                    encoder.set(pipeline, [0: pyramids[i], 2: try gpu.upload(keypoints[i], as: "features.keypoints.\(i)"), 3: output[i]])
                    encoder.setBytes(octaves[i], length: octaves[i].count * MemoryLayout<Octave>.stride, index: 1)
                    var count = UInt32(octaves[i].count)
                    encoder.setBytes(&count, length: 4, index: 4)
                    if !shapes.isEmpty { encoder.setBuffer(try gpu.upload(shapes[i], as: "features.forms.\(i)"), offset: 0, index: 5) }
                    encoder.dispatch(threads: keypoints[i].count)
                }
            }
        }
    }

    /// Mean of 3 x 3 pixels, which has less noise than one.
    private static func color(_ image: PixelImage, _ x: Int, _ y: Int) -> SIMD3<UInt8> {
        let pixels = image.pixels.contents().assumingMemoryBound(to: SIMD4<UInt8>.self)
        var sum = SIMD4<UInt32>.zero, count: UInt32 = 0
        for v in max(y - 1, 0)...min(max(y, 0) + 1, image.height - 1) { for u in max(x - 1, 0)...min(max(x, 0) + 1, image.width - 1) {
            sum &+= SIMD4<UInt32>(truncatingIfNeeded: pixels[v * image.width + u])
            count += 1
        } }
        return SIMD3(UInt8(sum.x / count), UInt8(sum.y / count), UInt8(sum.z / count))
    }
}
