import Metal
import simd

/// Forward and backward splatting of one view.
///
/// 1. Project every splat, and sort splats front to back.
/// 2. Write one (tile, splat) pair per touched tile, in depth order, then sort the pairs by tile.
///    The sort is stable, so each tile's list stays in depth order.
/// 3. Blend each tile, or run the backward pass over the same lists.
public final class Rasterizer {
    /// Matches `Uniforms` in Rasterizer.metal.
    private struct Uniforms {
        var row0, row1, row2: SIMD4<Float>
        var focal, center: SIMD2<Float>
        var size, tiles: SIMD2<UInt32>
        var background: SIMD4<Float>
        var minAlpha, stopTransmittance: Float
        var splatCount, pairCount: UInt32
    }

    private struct TileLists {
        var uniforms: Uniforms
        var splats, projected, splatPairs, pairIds, pairSplats, ranges: MTLBuffer
        var tileCount: Int { Int(uniforms.tiles.x * uniforms.tiles.y) }
    }

    private static let sumFloats = 9
    private static let projectedStride = 9 * 4

    private let gpu: GPU
    private let primitives: Primitives
    private let project, count, emit, findRanges, renderTiles: MTLComputePipelineState
    private let backwardTiles, backwardSplats: [Accumulation: MTLComputePipelineState]

    /// GPU time of each stage of the last call.
    public var timings: [(stage: String, seconds: Double)] { gpu.timings }
    /// Number of (tile, splat) pairs in the last call.
    public private(set) var pairCount = 0

    public init(device: MTLDevice) throws {
        let gpu = try GPU(device: device)
        self.gpu = gpu
        primitives = try Primitives(gpu: gpu)
        // Function constants must have a value even where a kernel ignores them.
        func constants(_ accumulation: Accumulation) -> MTLFunctionConstantValues {
            let values = MTLFunctionConstantValues()
            var atomic = accumulation == .atomic
            values.setConstantValue(&atomic, type: .bool, index: 0)
            return values
        }
        func make(_ name: String, _ accumulation: Accumulation = .records) throws -> MTLComputePipelineState {
            try gpu.pipeline(name, in: "Rasterizer", constants: constants(accumulation))
        }
        project = try make("projectSplats")
        count = try make("countPairs")
        emit = try make("emitPairs")
        findRanges = try make("findTileRanges")
        renderTiles = try make("renderTiles")
        backwardTiles = try Dictionary(uniqueKeysWithValues: Accumulation.allCases.map { ($0, try make("backwardTiles", $0)) })
        backwardSplats = try Dictionary(uniqueKeysWithValues: Accumulation.allCases.map { ($0, try make("backwardSplats", $0)) })
    }

    /// Row-major pixels: RGB, and the transmittance left over for the background in w.
    public func render(_ splats: [Splat], camera: Camera, settings: RenderSettings) throws -> [SIMD4<Float>] {
        gpu.resetTimings()
        let lists = try buildTileLists(splats, camera: camera, settings: settings)
        return try renderImage(lists).array(of: SIMD4<Float>.self, count: camera.width * camera.height)
    }

    /// Gradient of a loss for every splat parameter, laid out like `Splat.floats`.
    /// `imageGradient` turns the rendered image into dL/dRGB per pixel.
    public func gradients(_ splats: [Splat], camera: Camera, settings: RenderSettings, accumulation: Accumulation,
                          imageGradient: ([SIMD4<Float>]) -> [SIMD4<Float>]) throws -> [Float] {
        gpu.resetTimings()
        let lists = try buildTileLists(splats, camera: camera, settings: settings)
        let image = try renderImage(lists)
        let pixelGradient = imageGradient(image.array(of: SIMD4<Float>.self, count: camera.width * camera.height))
        precondition(pixelGradient.count == camera.width * camera.height, "imageGradient must return one value per pixel")
        let gradientImage = try gpu.upload(pixelGradient, as: "imageGradient")

        let records = accumulation == .atomic ? splats.count : pairCount
        let sums = try gpu.buffer("sums", length: records * Self.sumFloats * 4)
        let output = try gpu.buffer("gradients", length: splats.count * Splat.floatCount * 4)
        var uniforms = lists.uniforms
        try gpu.run("clear sums") { try $0.clear(sums, length: records * Self.sumFloats * 4) }
        try gpu.run("backward tiles") {
            try $0.compute { encoder in
                encoder.set(backwardTiles[accumulation]!, [1: lists.projected, 2: lists.ranges, 3: lists.pairIds,
                                                           4: lists.pairSplats, 5: image, 6: gradientImage,
                                                           7: sums, 8: sums])
                encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
                encoder.dispatch(groups: lists.tileCount, threads: 32)
            }
        }
        try gpu.run("backward splats") {
            try $0.compute { encoder in
                encoder.set(backwardSplats[accumulation]!, [1: lists.splats, 2: lists.projected, 3: lists.splatPairs,
                                                            4: sums, 5: output])
                encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
                encoder.dispatch(threads: splats.count)
            }
        }
        return output.array(of: Float.self, count: splats.count * Splat.floatCount)
    }

    private func renderImage(_ lists: TileLists) throws -> MTLBuffer {
        var uniforms = lists.uniforms
        let image = try gpu.buffer("image", length: Int(uniforms.size.x * uniforms.size.y) * 16)
        try gpu.run("render tiles") {
            try $0.compute { encoder in
                encoder.set(renderTiles, [1: lists.projected, 2: lists.ranges, 3: lists.pairIds,
                                          4: lists.pairSplats, 5: image])
                encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
                encoder.dispatch(groups: lists.tileCount, threads: 32)
            }
        }
        return image
    }

    private func buildTileLists(_ splats: [Splat], camera: Camera, settings: RenderSettings) throws -> TileLists {
        let n = splats.count
        let tiles = SIMD2((camera.width + 15) / 16, (camera.height + 7) / 8)
        let tileCount = tiles.x * tiles.y
        var uniforms = Uniforms(
            row0: SIMD4(camera.rotation.0, camera.translation.x), row1: SIMD4(camera.rotation.1, camera.translation.y),
            row2: SIMD4(camera.rotation.2, camera.translation.z), focal: camera.focal, center: camera.center,
            size: SIMD2(UInt32(camera.width), UInt32(camera.height)), tiles: SIMD2(UInt32(tiles.x), UInt32(tiles.y)),
            background: SIMD4(settings.background, 0), minAlpha: settings.minAlpha,
            stopTransmittance: settings.stopTransmittance, splatCount: UInt32(n), pairCount: 0)
        func bind(_ encoder: MTLComputeCommandEncoder) {
            encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
        }

        let input = try gpu.buffer("splats", length: n * Splat.floatCount * 4)
        let floats = input.contents().bindMemory(to: Float.self, capacity: n * Splat.floatCount)
        for (i, splat) in splats.enumerated() {
            for (k, value) in splat.floats.enumerated() { floats[i * Splat.floatCount + k] = value }
        }
        let projected = try gpu.buffer("projected", length: n * Self.projectedStride)
        let rects = try gpu.buffer("tileRects", length: n * 8)
        let depths = try gpu.buffer("depthKeys", length: n * 4)
        var order = try gpu.buffer("order", length: n * 4)
        let offsets = try gpu.buffer("offsets", length: (n + 1) * 4)

        try gpu.run("project") {
            try $0.compute { encoder in
                encoder.set(project, [1: input, 2: projected, 3: rects, 4: depths, 5: order])
                bind(encoder)
                encoder.dispatch(threads: n)
            }
        }
        try gpu.run("sort splats") {
            try $0.compute { order = try primitives.encodeSort($0, keys: depths, values: order, count: n, bits: 32).values }
        }
        try gpu.run("count pairs") {
            try $0.compute { encoder in
                encoder.set(count, [1: order, 2: rects, 3: offsets])
                bind(encoder)
                encoder.dispatch(threads: n + 1) // The extra entry ends up holding the total.
                try primitives.encodeExclusiveSum(encoder, offsets, into: offsets, count: n + 1)
            }
        }
        pairCount = Int(offsets.contents().load(fromByteOffset: n * 4, as: UInt32.self))
        uniforms.pairCount = UInt32(pairCount)

        var keys = try gpu.buffer("tileKeys", length: pairCount * 4)
        var pairIds = try gpu.buffer("pairIds", length: pairCount * 4)
        let pairSplats = try gpu.buffer("pairSplats", length: pairCount * 4)
        let splatPairs = try gpu.buffer("splatPairs", length: n * 8)
        let ranges = try gpu.buffer("ranges", length: tileCount * 8)
        try gpu.run("emit pairs") {
            try $0.compute { encoder in
                encoder.set(emit, [1: order, 2: rects, 3: offsets, 4: keys, 5: pairIds, 6: pairSplats, 7: splatPairs])
                bind(encoder)
                encoder.dispatch(threads: n)
            }
        }
        try gpu.run("sort pairs") {
            try $0.compute {
                (keys, pairIds) = try primitives.encodeSort($0, keys: keys, values: pairIds, count: pairCount,
                                                            bits: max(1, Int.bitWidth - (tileCount - 1).leadingZeroBitCount))
            }
        }
        try gpu.run("tile ranges") {
            try $0.clear(ranges, length: tileCount * 8)
            try $0.compute { encoder in
                encoder.set(findRanges, [1: keys, 2: ranges])
                bind(encoder)
                encoder.dispatch(threads: pairCount)
            }
        }
        return TileLists(uniforms: uniforms, splats: input, projected: projected, splatPairs: splatPairs,
                         pairIds: pairIds, pairSplats: pairSplats, ranges: ranges)
    }
}
