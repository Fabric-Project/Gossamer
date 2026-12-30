import Metal
import simd

/// Forward and backward splatting. For each view:
///
/// 1. Project every splat, sort splats front to back, and count the tiles each one touches.
/// 2. Write one (tile, splat) pair per touched tile, in depth order, then sort the pairs by tile.
///    The sort is stable, so each tile's list stays in depth order.
/// 3. Blend each tile, or run the backward pass over the same lists. Long lists are cut into slices that run in parallel.
///
/// The CPU sizes the pair buffers between 1 and 2. Views of one batch keep their results in separate slots, and take step 3 side by
/// side: a view alone leaves the GPU partly idle while its last tiles finish.
public final class Rasterizer
{
    static let sumStride = 12 * 4
    static let projectedStride = 7 * 4
    private static let boxStride = 7 * 4, splatsPerBox = 32

    let gpu: GPU
    private let primitives: Primitives
    private var projections: [Projection: MTLComputePipelineState] = [:]
    private let box, count, emit, findRanges, countSlices, cutSlices, joinSlices, renderTiles, backward, backwardStatistics,
        writeGradients: MTLComputePipelineState

    /// GPU time of each stage of the last call.
    public var timings: [(stage: String, seconds: Double)] { gpu.timings }
    /// Number of (tile, splat) pairs in the last call, of all its views.
    public private(set) var pairCount = 0

    public convenience init(device: MTLDevice) throws
    {
        try self.init(gpu: GPU(device: device))
    }

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        primitives = try Primitives(gpu: gpu)
        func make(_ name: String, statistics: Bool = false) throws -> MTLComputePipelineState
        {
            let values = MTLFunctionConstantValues()
            var statistics = statistics
            values.setConstantValue(&statistics, type: .bool, index: 0)
            return try gpu.pipeline(name, in: "Rasterizer", constants: values)
        }
        box = try make("boxSplats")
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

    /// What projecting has to do. Each kind has its own shader.
    private struct Projection: Hashable
    {
        let moves: Bool
        let degree: Int
    }

    private func pipeline(_ projection: Projection) throws -> MTLComputePipelineState
    {
        if let pipeline = projections[projection]
        {
            return pipeline
        }
        let constants = MTLFunctionConstantValues()
        var (moves, degree) = (projection.moves, UInt32(projection.degree))
        constants.setConstantValue(&moves, type: .bool, index: 1)
        constants.setConstantValue(&degree, type: .uint, index: 2)
        let pipeline = try gpu.pipeline("projectSplats", in: "Rasterizer", constants: constants)
        projections[projection] = pipeline
        return pipeline
    }

    /// Row-major pixels: RGB, and the transmittance left over for the background in w.
    /// `rest` holds 15 RGB harmonics coefficients per splat, or nil for colors that do not depend on direction.
    public func render(_ splats: [Splat], rest: [Float]? = nil, motion: [Motion]? = nil, camera: Camera, settings: RenderSettings) throws
        -> [SIMD4<Float>]
    {
        let model = try SplatModel(device: gpu.device, geometry: splats.flatMap(\.floats), rest: rest, motion: motion)
        gpu.resetTimings()
        let (_, image) = try render(model, camera: camera, degree: rest == nil ? 0 : 3, settings: settings)
        return image.array(of: SIMD4<Float>.self, count: camera.width * camera.height)
    }

    /// Gradient of a loss for every splat parameter: 14 floats like `Splat.floats`, 45 harmonics coefficients, then 5 of `Motion`.
    /// `imageGradient` turns the rendered image into dL/dRGB per pixel.
    public func gradients(
        _ splats: [Splat], rest: [Float]? = nil, motion: [Motion]? = nil, camera: Camera, settings: RenderSettings,
        imageGradient: ([SIMD4<Float>]) -> [SIMD4<Float>]
    ) throws -> [Float]
    {
        let model = try SplatModel(device: gpu.device, geometry: splats.flatMap(\.floats), rest: rest, motion: motion)
        gpu.resetTimings()
        let (pass, image) = try render(model, camera: camera, degree: rest == nil ? 0 : 3, settings: settings)
        let pixels = camera.width * camera.height
        let pixelGradient = imageGradient(image.array(of: SIMD4<Float>.self, count: pixels))
        precondition(pixelGradient.count == pixels, "imageGradient must return one value per pixel")
        let sums = try encodeBackward([pass], imageGradients: [gpu.upload(pixelGradient, as: "imageGradient")])
        let floats = splats.count * (Splat.floatCount + SplatModel.restCount + Motion.floatCount)
        let output = try gpu.buffer("gradients", length: floats * 4)
        var uniforms = pass.uniforms
        try gpu.run("write gradients") {
            try $0.compute { encoder in
                encoder.set(
                    writeGradients, [1: model.geometry, 2: model.rest, 3: try projected(pass), 4: sums, 5: output, 6: model.motion])
                encoder.setBytes(&uniforms, length: MemoryLayout<ViewUniforms>.stride, index: 0)
                encoder.dispatch(threads: splats.count)
            }
        }
        return output.array(of: Float.self, count: floats)
    }

    /// Renders one view and waits for it.
    func render(_ model: SplatModel, camera: Camera, degree: Int, settings: RenderSettings) throws -> (Pass, MTLBuffer)
    {
        var passes = [try encodeProjection(model, camera: camera, degree: degree, settings: settings, slot: 0, slots: 1)]
        try gpu.commit(wait: true)
        let images = try encodeRender(&passes)
        try gpu.commit(wait: true)
        return (passes[0], images[0])
    }

    func projected(_ pass: Pass) throws -> MTLBuffer
    {
        try gpu.buffer("projected", length: (pass.slot + 1) * Int(pass.uniforms.splatCount) * Self.projectedStride)
    }

    func sums(_ pass: Pass) throws -> MTLBuffer
    {
        try gpu.buffer("sums", length: (pass.slot + 1) * Int(pass.uniforms.splatCount) * Self.sumStride)
    }

    /// Step 1. `encodeRender` needs its results on the CPU, so commit and wait in between.
    func encodeProjection(
        _ model: SplatModel, camera: Camera, degree: Int, settings: RenderSettings,
        slot: Int, slots: Int
    ) throws -> Pass
    {
        let n = model.count
        var uniforms = ViewUniforms(camera, settings: settings, splatCount: n, degree: degree)
        func bind(_ encoder: MTLComputeCommandEncoder)
        {
            encoder.setBytes(&uniforms, length: MemoryLayout<ViewUniforms>.stride, index: 0)
        }
        let projected = try gpu.buffer("projected", length: slots * n * Self.projectedStride)
        let tileCounts = try gpu.buffer("tileCounts.\(slot)", length: n * 4)
        let depths = try gpu.buffer("depthKeys.\(slot)", length: n * 4)
        let order = try gpu.buffer("order.\(slot)", length: n * 4)
        let offsets = try gpu.buffer("offsets.\(slot)", length: (n + 1) * 4)
        let visible = try gpu.buffer("visible.\(slot)", length: 4)
        var pass = Pass(uniforms: uniforms, slot: slot, order: order, offsets: offsets, visible: visible)
        let project = try pipeline(Projection(moves: model.moves, degree: degree))
        let boxes = try boxes(of: model)

        try gpu.run("project") {
            try $0.clear(visible, length: 4)
            try $0.compute { encoder in
                encoder.set(
                    project,
                    [
                        1: model.geometry, 2: projected, 3: tileCounts, 4: depths, 5: order, 6: model.rest, 7: visible, 8: model.motion,
                        9: boxes
                    ],
                    offsets: [2: pass.projectedOffset()])
                bind(encoder)
                encoder.dispatch(threads: n)
            }
        }
        // Views see under half of the splats, so only those go on from here.
        var plan = try primitives.makePlan()
        let sort = primitives.planSort(&plan, most: n)
        let entries = plan.add(most: n, plus: 1, block: 64)
        let sums = plan.addSum(most: n, plus: 1)
        try gpu.run("sort splats") {
            try $0.compute {
                plan.encode($0, primitives.planWork, counted: visible)
                pass.order = try primitives.encodeSort($0, keys: depths, values: order, count: n, kept: sort)
            }
        }
        try gpu.run("count pairs") {
            try $0.compute { encoder in
                encoder.set(count, [1: pass.order, 2: tileCounts, 3: offsets])
                entries.dispatch(encoder, threads: 64, countIndex: 4)
                try primitives.encodeExclusiveSum(encoder, offsets, into: offsets, sums[...])
            }
        }
        return pass
    }

    private func boxes(of model: SplatModel) throws -> MTLBuffer
    {
        if let boxes = model.boxes
        {
            return boxes
        }
        let length = (model.count / Self.splatsPerBox + 1) * Self.boxStride
        guard let boxes = gpu.device.makeBuffer(length: length, options: .storageModeShared) else
        {
            throw GossamerError.gpu("cannot allocate \(length) bytes for boxes")
        }
        try gpu.run("box splats") {
            try $0.compute { encoder in
                encoder.set(box, [0: model.geometry, 1: model.motion, 2: boxes])
                encoder.dispatch(threads: model.count)
            }
        }
        model.boxes = boxes
        return boxes
    }

    /// Steps 2 and 3 for all views of a batch. Returns the images: RGB, and transmittance in w.
    func encodeRender(_ passes: inout [Pass]) throws -> [MTLBuffer]
    {
        pairCount = 0
        for index in passes.indices
        {
            try encodeLists(&passes[index])
            pairCount += Int(passes[index].uniforms.pairCount)
        }
        try encodeTiles(passes)
        return passes.map { $0.image! }
    }

    /// Which splats each tile and slice blends, and room for what comes out
    private func encodeLists(_ pass: inout Pass) throws
    {
        pass.uniforms.pairCount = pass.offsets.contents().load(fromByteOffset: pass.visibleCount * 4, as: UInt32.self)
        try encodePairs(&pass, try projected(pass))
        try encodeSlices(&pass)
        pass.image = try gpu.buffer("image.\(pass.slot)", length: pass.uniforms.pixelCount * 16)
    }

    /// Every pair of a splat and a tile it covers, sorted by tile
    private func encodePairs(_ pass: inout Pass, _ projected: MTLBuffer) throws
    {
        let uniforms = pass.uniforms
        let tileCount = uniforms.tileCount
        let pairCount = Int(uniforms.pairCount)
        var keys = try gpu.buffer("tileKeys", length: pairCount * 4) // Views take turns with it, as nothing needs it after the ranges.
        var pairSplats = try gpu.buffer("pairSplats.\(pass.slot)", length: pairCount * 4)
        let ranges = try gpu.buffer("ranges.\(pass.slot)", length: (tileCount + 1) * 8)
        let visibleCount = pass.visibleCount
        let (order, offsets, projectedOffset) = (pass.order, pass.offsets, pass.projectedOffset())
        try gpu.run("emit pairs") {
            try $0.compute { encoder in
                encoder.set(emit, [1: order, 2: projected, 3: offsets, 4: keys, 5: pairSplats], offsets: [2: projectedOffset])
                encoder.setConstant(uniforms, index: 0)
                encoder.dispatch(threads: visibleCount)
            }
        }
        try gpu.run("sort pairs") {
            try $0.compute {
                (keys, pairSplats) = try primitives.encodeSort(
                    $0, keys: keys, values: pairSplats, count: pairCount, bits: Int.bitWidth - tileCount.leadingZeroBitCount)
            }
        }
        try gpu.run("tile ranges") {
            try $0.clear(ranges, length: (tileCount + 1) * 8)
            try $0.compute { encoder in
                encoder.set(findRanges, [1: keys, 2: ranges])
                encoder.setConstant(uniforms, index: 0)
                encoder.dispatch(threads: pairCount)
            }
        }
        pass.pairSplats = pairSplats
        pass.ranges = ranges
    }

    /// Cuts the work of tiles with many splats into pieces that can be done at once.
    private func encodeSlices(_ pass: inout Pass) throws
    {
        let uniforms = pass.uniforms
        let tileCount = uniforms.tileCount
        let ranges = pass.ranges!
        let slices = try gpu.buffer("slices.\(pass.slot)", length: uniforms.sliceLimit * 12)
        let sliceOffsets = try gpu.buffer("sliceOffsets.\(pass.slot)", length: (tileCount + 1) * 4)
        pass.slices = slices
        pass.sliceOffsets = sliceOffsets
        pass.sliceStates = try gpu.buffer("sliceStates.\(pass.slot)", length: uniforms.sliceLimit * 128 * 16)
        try gpu.run("cut slices") {
            try $0.compute { encoder in
                encoder.set(countSlices, [1: ranges, 2: sliceOffsets])
                encoder.setConstant(uniforms, index: 0)
                encoder.dispatch(threads: tileCount + 1)
                try primitives.encodeExclusiveSum(encoder, sliceOffsets, into: sliceOffsets, count: tileCount + 1)
                encoder.set(cutSlices, [1: ranges, 2: sliceOffsets, 3: slices])
                encoder.setConstant(uniforms, index: 0)
                encoder.dispatch(threads: tileCount)
            }
        }
    }

    private func encodeTiles(_ passes: [Pass]) throws
    {
        try gpu.run("render tiles") {
            try $0.compute(.concurrent) { encoder in
                for pass in passes
                {
                    encoder.set(
                        renderTiles,
                        [
                            1: try projected(pass), 2: pass.ranges!, 3: pass.pairSplats!, 4: pass.image!, 5: pass.slices!,
                            6: pass.sliceOffsets!, 7: pass.sliceStates!
                        ], offsets: [1: pass.projectedOffset()])
                    encoder.setConstant(pass.uniforms, index: 0)
                    encoder.dispatch(groups: pass.uniforms.tileCount + pass.uniforms.sliceLimit, threads: 32)
                }
                encoder.memoryBarrier(scope: .buffers)
                for pass in passes
                {
                    encoder.set(joinSlices, [1: pass.sliceOffsets!, 2: pass.sliceStates!, 3: pass.image!])
                    encoder.setConstant(pass.uniforms, index: 0)
                    encoder.dispatch(groups: pass.uniforms.tileCount, threads: 32)
                }
            }
        }
    }

    /// For all views of a batch, in the order of their slots. Fills each one's slot of the returned buffer with one `Sums` record per splat.
    func encodeBackward(_ passes: [Pass], imageGradients: [MTLBuffer]) throws -> MTLBuffer
    {
        let length = passes.count * Int(passes[0].uniforms.splatCount) * Self.sumStride
        let sums = try gpu.buffer("sums", length: length)
        try gpu.run("backward tiles") {
            try $0.clear(sums, length: length)
            try $0.compute(.concurrent) { encoder in
                for (pass, imageGradient) in zip(passes, imageGradients)
                {
                    encoder.set(
                        pass.collectsStatistics ? backwardStatistics : backward,
                        [
                            1: try projected(pass), 2: pass.ranges!, 3: pass.pairSplats!, 4: pass.image!, 5: imageGradient, 6: sums,
                            7: pass.slices!, 8: pass.sliceOffsets!, 9: pass.sliceStates!
                        ],
                        offsets: [1: pass.projectedOffset(), 6: pass.sumOffset()])
                    encoder.setConstant(pass.uniforms, index: 0)
                    encoder.dispatch(groups: pass.uniforms.tileCount + pass.uniforms.sliceLimit, threads: 32)
                }
            }
        }
        return sums
    }
}
