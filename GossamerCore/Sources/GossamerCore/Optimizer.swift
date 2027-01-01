import Foundation
import Metal

final class Optimizer
{
    static let beta1 = 0.6, beta2 = 0.9985

    private let gpu: GPU
    /// What a step has to do. Each kind has its own shader.
    private struct Kind: Hashable
    {
        let moves: Bool
        let collectsStatistics: Bool
        let degree: Int
        let learnsTiming: Bool
    }

    private var steps: [Kind: MTLComputePipelineState] = [:]
    private let averages: MTLComputePipelineState

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        averages = try gpu.pipeline("updateAverages", in: "Optimizer")
    }

    private func adam(_ kind: Kind) throws -> MTLComputePipelineState
    {
        if let pipeline = steps[kind]
        {
            return pipeline
        }
        let constants = MTLFunctionConstantValues()
        var (moves, collectsStatistics, degree) = (kind.moves, kind.collectsStatistics, UInt32(kind.degree))
        var learnsTiming = kind.learnsTiming
        constants.setConstantValue(&moves, type: .bool, index: 0)
        constants.setConstantValue(&collectsStatistics, type: .bool, index: 1)
        constants.setConstantValue(&degree, type: .uint, index: 2)
        constants.setConstantValue(&learnsTiming, type: .bool, index: 3)
        let pipeline = try gpu.pipeline("adamStep", in: "Optimizer", constants: constants)
        steps[kind] = pipeline
        return pipeline
    }

    /// One update from the summed gradients of a batch, whose backward passes have been encoded. `step` starts at 1. Adds to `timeSlopes`, one
    /// float per view, how the loss changes with the time of each.
    func encodeStep(
        _ state: TrainingState, passes: [Rasterizer.Pass], rasterizer: Rasterizer, step: Int, rates: LearningRates,
        penalties: Penalties, collectsStatistics: Bool, timeSlopes: MTLBuffer? = nil
    ) throws
    {
        var uniforms = Uniforms(
            beta1: Float(Self.beta1), beta2: Float(Self.beta2), epsilon: 1e-8,
            correction1: Float(1 / (1 - pow(Self.beta1, Double(step)))),
            correction2: Float(1 / (1 - pow(Self.beta2, Double(step))).squareRoot()),
            positionRate: rates.position, scaleRate: rates.scale, rotationRate: rates.rotation, opacityRate: rates.opacity,
            dcRate: rates.dc, restRate: rates.rest, velocityRate: rates.velocity, timeRate: rates.time, durationRate: rates.duration,
            shortestLogDuration: log(state.durations.lowerBound), longestLogDuration: log(state.durations.upperBound),
            scalePenalty: penalties.scale, entropyPenalty: penalties.entropy, fade: penalties.fade,
            longestLogScale: log(state.longestScale),
            views: UInt32(passes.count))
        var views = passes.map(\.uniforms)
        let adam = try adam(
            Kind(
                moves: state.model.moves, collectsStatistics: collectsStatistics, degree: Int(passes[0].uniforms.degree),
                learnsTiming: state.model.moves && timeSlopes != nil))
        let visible = try gpu.buffer("visibleCounts", length: 16 * 4)
        let projected = try rasterizer.projected(passes.last!)
        let sums = try rasterizer.sums(passes.last!)
        try gpu.run("optimizer step") { commands in
            for (k, pass) in passes.enumerated()
            {
                try commands.copy(pass.visible, to: visible, at: k * 4, length: 4)
            }
            try commands.compute { encoder in
                encoder.set(
                    adam,
                    [
                        2: state.model.geometry, 3: state.model.rest, 4: state.moments, 5: state.squares,
                        6: state.restMoments, 7: state.restSquares, 8: state.statistics, 9: projected, 10: sums, 11: visible,
                        12: state.model.motion, 13: state.motionMoments, 14: state.motionSquares, 15: state.model.boxes!
                    ])
                encoder.setBuffer(timeSlopes, offset: 0, index: 16)
                encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
                encoder.setBytes(&views, length: MemoryLayout<ViewUniforms>.stride * views.count, index: 1)
                encoder.dispatch(threads: state.model.count)
            }
        }
    }

    func encodeAverages(_ model: SplatModel, into buffer: MTLBuffer, decay: Float) throws
    {
        var decay = decay
        try gpu.run("average") {
            try $0.compute { encoder in
                encoder.set(averages, [0: model.geometry, 1: buffer])
                encoder.setBytes(&decay, length: 4, index: 2)
                encoder.dispatch(threads: model.count)
            }
        }
    }
}
