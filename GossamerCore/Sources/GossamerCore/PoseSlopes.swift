import Metal
import simd

/// Adds up how the loss changes with the pose of each view, from the same sums that `Optimizer` uses.
final class PoseSlopes
{
    private static let mostViews = 16
    private let gpu: GPU
    private let pipeline: MTLComputePipelineState

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        pipeline = try gpu.pipeline("poseSlopes", in: "Poses")
    }

    private func sums() throws -> MTLBuffer
    {
        try gpu.buffer("poseSlopes", length: Self.mostViews * 32)
    }

    /// Of some views whose backward passes have been encoded, before the optimizer changes the splats. `pivots` are what the world turns around.
    /// Looks only at one in `interval` splats, from the `first`. Six numbers per camera need no more, if the next step looks at others.
    func encode(_ model: SplatModel, passes: [Rasterizer.Pass], rasterizer: Rasterizer, pivots: [SIMD3<Double>], every interval: Int = 1, from first: Int = 0)
        throws
    {
        precondition(passes.count == pivots.count && passes.count <= Self.mostViews)
        var views = passes.map(\.uniforms)
        var centers = pivots.map { SIMD4<Float>(SIMD3<Float>($0), 0) }
        // Also holds depth's view, which doesn't count.
        let projected = try rasterizer.projected(passes.last!)
        let gradients = try rasterizer.sums(passes.last!)
        let result = try sums()
        try gpu.run("pose slopes") { commands in
            try commands.clear(result, length: Self.mostViews * 32)
            try commands.compute { encoder in
                encoder.set(pipeline, [2: model.geometry, 3: model.rest, 4: projected, 5: gradients, 6: model.motion, 7: result])
                encoder.setBytes(&views, length: MemoryLayout<ViewUniforms>.stride * views.count, index: 0)
                encoder.setBytes(&centers, length: 16 * centers.count, index: 1)
                encoder.setValue(passes.count, index: 8)
                encoder.setValue(SIMD2(UInt32(interval), UInt32(first)), index: 9)
                encoder.dispatch(threads: (model.count - first + interval - 1) / interval)
            }
        }
    }

    /// What the last `encode` found for its first `count` views. The GPU must be done with it.
    func read(_ count: Int) throws -> [CameraPoses.Slope]
    {
        let values = try sums().contents().assumingMemoryBound(to: SIMD4<Float>.self)
        func three(_ i: Int) -> SIMD3<Double>
        {
            SIMD3(Double(values[i].x), Double(values[i].y), Double(values[i].z))
        }
        return (0..<count).map { CameraPoses.Slope(turn: three(2 * $0), move: three(2 * $0 + 1)) }
    }
}
