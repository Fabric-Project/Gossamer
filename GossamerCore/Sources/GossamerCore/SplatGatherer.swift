import Metal

/// Moves what is known about splats to their new places on the GPU, which takes a fraction of the time that all CPU cores need.
///
/// Moves run one after another, so the old buffer of one may be the new buffer of a later one. The CPU must leave all of them alone until `wait`.
final class SplatGatherer
{
    /// What new splats start with
    enum Children
    {
        case zero, parent
    }

    private struct Uniforms
    {
        var survivors, words, isInherited: UInt32
    }

    private let gpu: GPU
    private let pipeline: MTLComputePipelineState

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        pipeline = try gpu.pipeline("gatherSplats", in: "Rebuild")
    }

    /// Which splats go where, for all moves until the next plan
    func load(_ plan: TrainingState.RebuildPlan) throws -> Load
    {
        Load(
            gatherer: self, count: plan.order.count, survivorCount: plan.survivors.count, order: try gpu.upload(plan.order, as: "gather order"),
            survivors: try gpu.upload(plan.survivors, as: "gather survivors"),
            parents: try gpu.upload(plan.children.map(\.parent), as: "gather parents"))
    }

    struct Load
    {
        fileprivate let gatherer: SplatGatherer
        fileprivate let count, survivorCount: Int
        fileprivate let order, survivors, parents: MTLBuffer

        /// `stride` is in bytes, 4 at least.
        func move(_ from: MTLBuffer, to: MTLBuffer, stride: Int, children: Children) throws
        {
            precondition(stride % 4 == 0)
            let uniforms = Uniforms(
                survivors: UInt32(survivorCount), words: UInt32(stride / 4), isInherited: children == .parent ? 1 : 0)
            try gatherer.gpu.run("gather splats") {
                try $0.compute { encoder in
                    encoder.set(gatherer.pipeline, [1: order, 2: survivors, 3: parents, 4: from, 5: to])
                    encoder.setConstant(uniforms, index: 0)
                    encoder.dispatch(threads: count)
                }
            }
        }

        func wait() throws
        {
            try gatherer.gpu.commit(wait: true)
        }
    }
}
