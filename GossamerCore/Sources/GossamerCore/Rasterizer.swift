import Metal
import simd

/// Matches `Uniforms` in Common.metal.
struct ViewUniforms {
    var row0, row1, row2: SIMD4<Float>
    var focal, center: SIMD2<Float>
    var size, tiles: SIMD2<UInt32>
    var background, eye: SIMD4<Float>
    var minAlpha, stopTransmittance, coverage: Float
    var splatCount, pairCount, degree: UInt32
    var sliceLength: UInt32
    var time: Float
    var nearness: Float

    init(_ camera: Camera, settings: RenderSettings, splatCount: Int, degree: Int) {
        (row0, row1, row2) = (SIMD4(camera.rotation.0, camera.translation.x), SIMD4(camera.rotation.1, camera.translation.y),
                              SIMD4(camera.rotation.2, camera.translation.z))
        (focal, center) = (camera.focal, camera.center)
        size = SIMD2(UInt32(camera.width), UInt32(camera.height))
        tiles = (size &+ SIMD2(15, 7)) / SIMD2(16, 8)
        (background, eye) = (SIMD4(settings.background, 0), SIMD4(camera.position, 0))
        (minAlpha, stopTransmittance, coverage) = (settings.minAlpha, settings.stopTransmittance, settings.coverage)
        sliceLength = UInt32(settings.sliceLength)
        (time, nearness) = (camera.time, settings.nearness)
        (self.splatCount, pairCount, self.degree) = (UInt32(splatCount), 0, UInt32(degree))
    }

    var tileCount: Int { Int(tiles.x * tiles.y) }
    /// At most this many slices exist, since only lists longer than a slice are cut.
    var sliceLimit: Int { 2 * Int(pairCount) / Int(sliceLength) }
    var pixelCount: Int { Int(size.x * size.y) }
}

/// Forward and backward splatting. For each view:
///
/// 1. Project every splat, sort splats front to back, and count the tiles each one touches.
/// 2. Write one (tile, splat) pair per touched tile, in depth order, then sort the pairs by tile.
///    The sort is stable, so each tile's list stays in depth order.
/// 3. Blend each tile, or run the backward pass over the same lists. Long lists are cut into slices that run in parallel.
///
/// The CPU sizes the pair buffers between 1 and 2. Views of one batch keep their results in separate slots.
public final class Rasterizer {
    static let sumStride = 12 * 4
    static let projectedStride = 9 * 4

    struct Pass {
        var uniforms: ViewUniforms
        var slot: Int
        var order, offsets, visible: MTLBuffer
        var pairSplats, ranges, slices, sliceOffsets, sliceStates: MTLBuffer?

        func projectedOffset() -> Int { slot * Int(uniforms.splatCount) * Rasterizer.projectedStride }
        func sumOffset() -> Int { slot * Int(uniforms.splatCount) * Rasterizer.sumStride }
    }

    let gpu: GPU
    private let primitives: Primitives
    private let project, count, emit, findRanges, countSlices, cutSlices, joinSlices, renderTiles, backward, backwardStatistics, writeGradients: MTLComputePipelineState

    /// GPU time of each stage of the last call.
    public var timings: [(stage: String, seconds: Double)] { gpu.timings }
    /// Number of (tile, splat) pairs in the last call.
    public private(set) var pairCount = 0

    public convenience init(device: MTLDevice) throws { try self.init(gpu: GPU(device: device)) }

    init(gpu: GPU) throws {
        self.gpu = gpu
        primitives = try Primitives(gpu: gpu)
        func make(_ name: String, statistics: Bool = false) throws -> MTLComputePipelineState {
            let values = MTLFunctionConstantValues()
            var statistics = statistics
            values.setConstantValue(&statistics, type: .bool, index: 0)
            return try gpu.pipeline(name, in: "Rasterizer", constants: values)
        }
        project = try make("projectSplats")
        count = try make("countPairs")
        emit = try make("emitPairs")
        findRanges = try make("findTileRanges")
        countSlices = try make("countSlices")
        cutSlices = try make("cutSlices")
        joinSlices = try make("joinSlices")
        renderTiles = try make("renderTiles")
        backward = try make("backwardTiles")
        backwardStatistics = try make("backwardTiles", statistics: true)
        writeGradients = try make("writeGradients")
    }

    /// Row-major pixels: RGB, and the transmittance left over for the background in w.
    /// `rest` holds 15 RGB harmonics coefficients per splat, or nil for colors that do not depend on direction.
    public func render(_ splats: [Splat], rest: [Float]? = nil, motion: [Motion]? = nil, camera: Camera, settings: RenderSettings) throws -> [SIMD4<Float>] {
        let model = try SplatModel(device: gpu.device, geometry: splats.flatMap(\.floats), rest: rest, motion: motion)
        gpu.resetTimings()
        let (_, image) = try render(model, camera: camera, degree: rest == nil ? 0 : 3, settings: settings)
        return image.array(of: SIMD4<Float>.self, count: camera.width * camera.height)
    }

    /// Gradient of a loss for every splat parameter: 14 floats like `Splat.floats`, 45 harmonics coefficients, then 5 of `Motion`.
    /// `imageGradient` turns the rendered image into dL/dRGB per pixel.
    public func gradients(_ splats: [Splat], rest: [Float]? = nil, motion: [Motion]? = nil, camera: Camera, settings: RenderSettings,
                          imageGradient: ([SIMD4<Float>]) -> [SIMD4<Float>]) throws -> [Float] {
        let model = try SplatModel(device: gpu.device, geometry: splats.flatMap(\.floats), rest: rest, motion: motion)
        gpu.resetTimings()
        let (pass, image) = try render(model, camera: camera, degree: rest == nil ? 0 : 3, settings: settings)
        let pixels = camera.width * camera.height
        let pixelGradient = imageGradient(image.array(of: SIMD4<Float>.self, count: pixels))
        precondition(pixelGradient.count == pixels, "imageGradient must return one value per pixel")
        let sums = try encodeBackward(pass, image: image, imageGradient: gpu.upload(pixelGradient, as: "imageGradient"),
                                      slots: 1, statistics: false)
        let floats = splats.count * (Splat.floatCount + SplatModel.restCount + Motion.floatCount)
        let output = try gpu.buffer("gradients", length: floats * 4)
        var uniforms = pass.uniforms
        try gpu.run("write gradients") {
            try $0.compute { encoder in
                encoder.set(writeGradients, [1: model.geometry, 2: model.rest, 3: try projected(pass), 4: sums, 5: output, 6: model.motion])
                encoder.setBytes(&uniforms, length: MemoryLayout<ViewUniforms>.stride, index: 0)
                encoder.dispatch(threads: splats.count)
            }
        }
        return output.array(of: Float.self, count: floats)
    }

    /// Renders one view and waits for it.
    func render(_ model: SplatModel, camera: Camera, degree: Int, settings: RenderSettings) throws -> (Pass, MTLBuffer) {
        var pass = try encodeProjection(model, camera: camera, degree: degree, settings: settings, slot: 0, slots: 1)
        try gpu.commit(wait: true)
        let image = try encodeRender(&pass)
        try gpu.commit(wait: true)
        return (pass, image)
    }

    func projected(_ pass: Pass) throws -> MTLBuffer {
        try gpu.buffer("projected", length: (pass.slot + 1) * Int(pass.uniforms.splatCount) * Self.projectedStride)
    }

    func sums(_ pass: Pass) throws -> MTLBuffer {
        try gpu.buffer("sums", length: (pass.slot + 1) * Int(pass.uniforms.splatCount) * Self.sumStride)
    }

    /// Step 1. `encodeRender` needs its results on the CPU, so commit and wait in between.
    func encodeProjection(_ model: SplatModel, camera: Camera, degree: Int, settings: RenderSettings,
                          slot: Int, slots: Int) throws -> Pass {
        let n = model.count
        var uniforms = ViewUniforms(camera, settings: settings, splatCount: n, degree: degree)
        func bind(_ encoder: MTLComputeCommandEncoder) {
            encoder.setBytes(&uniforms, length: MemoryLayout<ViewUniforms>.stride, index: 0)
        }
        let projected = try gpu.buffer("projected", length: slots * n * Self.projectedStride)
        let tileCounts = try gpu.buffer("tileCounts.\(slot)", length: n * 4)
        let depths = try gpu.buffer("depthKeys.\(slot)", length: n * 4)
        let order = try gpu.buffer("order.\(slot)", length: n * 4)
        let offsets = try gpu.buffer("offsets.\(slot)", length: (n + 1) * 4)
        let visible = try gpu.buffer("visible.\(slot)", length: 4)
        var pass = Pass(uniforms: uniforms, slot: slot, order: order, offsets: offsets, visible: visible)

        try gpu.run("project") {
            try $0.clear(visible, length: 4)
            try $0.compute { encoder in
                encoder.set(project, [1: model.geometry, 2: projected, 3: tileCounts, 4: depths, 5: order, 6: model.rest, 7: visible, 8: model.motion],
                            offsets: [2: pass.projectedOffset()])
                bind(encoder)
                encoder.dispatch(threads: n)
            }
        }
        try gpu.run("sort splats") {
            try $0.compute { pass.order = try primitives.encodeSort($0, keys: depths, values: order, count: n, bits: 32).values }
        }
        try gpu.run("count pairs") {
            try $0.compute { encoder in
                encoder.set(count, [1: pass.order, 2: tileCounts, 3: offsets])
                bind(encoder)
                encoder.dispatch(threads: n + 1) // The extra entry ends up holding the total.
                try primitives.encodeExclusiveSum(encoder, offsets, into: offsets, count: n + 1)
            }
        }
        return pass
    }

    /// Steps 2 and 3. Returns the image: RGB, and transmittance in w.
    func encodeRender(_ pass: inout Pass) throws -> MTLBuffer {
        let n = Int(pass.uniforms.splatCount), tileCount = pass.uniforms.tileCount
        pairCount = Int(pass.offsets.contents().load(fromByteOffset: n * 4, as: UInt32.self))
        pass.uniforms.pairCount = UInt32(pairCount)
        var uniforms = pass.uniforms
        func bind(_ encoder: MTLComputeCommandEncoder) {
            encoder.setBytes(&uniforms, length: MemoryLayout<ViewUniforms>.stride, index: 0)
        }
        let projected = try projected(pass)
        var keys = try gpu.buffer("tileKeys", length: pairCount * 4)
        var pairSplats = try gpu.buffer("pairSplats", length: pairCount * 4)
        let ranges = try gpu.buffer("ranges", length: (tileCount + 1) * 8)
        let image = try gpu.buffer("image", length: pass.uniforms.pixelCount * 16)
        let pairCount = pairCount, projectedOffset = pass.projectedOffset()
        try gpu.run("emit pairs") {
            try $0.compute { encoder in
                encoder.set(emit, [1: pass.order, 2: projected, 3: pass.offsets, 4: keys, 5: pairSplats], offsets: [2: projectedOffset])
                bind(encoder)
                encoder.dispatch(threads: n)
            }
        }
        try gpu.run("sort pairs") {
            try $0.compute {
                (keys, pairSplats) = try primitives.encodeSort($0, keys: keys, values: pairSplats, count: pairCount,
                                                               bits: Int.bitWidth - tileCount.leadingZeroBitCount)
            }
        }
        try gpu.run("tile ranges") {
            try $0.clear(ranges, length: (tileCount + 1) * 8)
            try $0.compute { encoder in
                encoder.set(findRanges, [1: keys, 2: ranges])
                bind(encoder)
                encoder.dispatch(threads: pairCount)
            }
        }
        let sliceLimit = pass.uniforms.sliceLimit
        let slices = try gpu.buffer("slices", length: sliceLimit * 12)
        let sliceOffsets = try gpu.buffer("sliceOffsets", length: (tileCount + 1) * 4)
        let sliceStates = try gpu.buffer("sliceStates", length: sliceLimit * 128 * 16)
        try gpu.run("cut slices") {
            try $0.compute { encoder in
                encoder.set(countSlices, [1: ranges, 2: sliceOffsets])
                bind(encoder)
                encoder.dispatch(threads: tileCount + 1)
                try primitives.encodeExclusiveSum(encoder, sliceOffsets, into: sliceOffsets, count: tileCount + 1)
                encoder.set(cutSlices, [1: ranges, 2: sliceOffsets, 3: slices])
                bind(encoder)
                encoder.dispatch(threads: tileCount)
            }
        }
        try gpu.run("render tiles") {
            try $0.compute { encoder in
                encoder.set(renderTiles, [1: projected, 2: ranges, 3: pairSplats, 4: image, 5: slices, 6: sliceOffsets, 7: sliceStates],
                            offsets: [1: projectedOffset])
                bind(encoder)
                encoder.dispatch(groups: tileCount + sliceLimit, threads: 32)
                encoder.set(joinSlices, [1: sliceOffsets, 2: sliceStates, 3: image])
                encoder.dispatch(groups: tileCount, threads: 32)
            }
        }
        (pass.pairSplats, pass.ranges, pass.slices, pass.sliceOffsets, pass.sliceStates) = (pairSplats, ranges, slices, sliceOffsets, sliceStates)
        return image
    }

    /// Fills this view's slot of the returned buffer with one `Sums` record per splat.
    func encodeBackward(_ pass: Pass, image: MTLBuffer, imageGradient: MTLBuffer, slots: Int, statistics: Bool) throws -> MTLBuffer {
        let n = Int(pass.uniforms.splatCount)
        let sums = try gpu.buffer("sums", length: slots * n * Self.sumStride)
        let projected = try projected(pass)
        var uniforms = pass.uniforms
        try gpu.run("backward tiles") {
            try $0.clear(sums, offset: pass.sumOffset(), length: n * Self.sumStride)
            try $0.compute { encoder in
                encoder.set(statistics ? backwardStatistics : backward,
                            [1: projected, 2: pass.ranges!, 3: pass.pairSplats!, 4: image, 5: imageGradient, 6: sums,
                             7: pass.slices!, 8: pass.sliceOffsets!, 9: pass.sliceStates!],
                            offsets: [1: pass.projectedOffset(), 6: pass.sumOffset()])
                encoder.setBytes(&uniforms, length: MemoryLayout<ViewUniforms>.stride, index: 0)
                encoder.dispatch(groups: uniforms.tileCount + uniforms.sliceLimit, threads: 32)
            }
        }
        return sums
    }
}
