import Foundation
import Metal

struct LearningRates {
    var position, scale, rotation, opacity, dc, rest: Float
    var velocity: Float = 0, time: Float = 0, duration: Float = 0
}

struct Penalties {
    /// Weight of the summed splat extents.
    var scale: Float = 0
    /// Weight of the opacity entropy, which pushes splats toward fully opaque or fully transparent.
    var entropy: Float = 0
    /// Multiplies the opacity of a splat for every view that sees it, after the update.
    var fade: Float = 1
}

final class Optimizer {
    static let beta1 = 0.6, beta2 = 0.9985

    private struct Uniforms {
        var beta1, beta2, epsilon, correction1, correction2: Float
        var positionRate, scaleRate, rotationRate, opacityRate, dcRate, restRate: Float
        var velocityRate, timeRate, durationRate, shortestLogDuration, longestLogDuration: Float
        var scalePenalty, entropyPenalty: Float
        var fade, longestLogScale: Float
        var views, collectsStatistics: UInt32
    }

    private let gpu: GPU
    private let adam, averages: MTLComputePipelineState

    init(gpu: GPU) throws {
        self.gpu = gpu
        adam = try gpu.pipeline("adamStep", in: "Optimizer")
        averages = try gpu.pipeline("updateAverages", in: "Optimizer")
    }

    /// One update from the summed gradients of a batch, whose backward passes have been encoded. `step` starts at 1.
    func encodeStep(_ state: TrainingState, passes: [Rasterizer.Pass], rasterizer: Rasterizer, step: Int, rates: LearningRates,
                    penalties: Penalties, collectsStatistics: Bool) throws {
        var uniforms = Uniforms(
            beta1: Float(Self.beta1), beta2: Float(Self.beta2), epsilon: 1e-8,
            correction1: Float(1 / (1 - pow(Self.beta1, Double(step)))),
            correction2: Float(1 / (1 - pow(Self.beta2, Double(step))).squareRoot()),
            positionRate: rates.position, scaleRate: rates.scale, rotationRate: rates.rotation, opacityRate: rates.opacity,
            dcRate: rates.dc, restRate: rates.rest, velocityRate: rates.velocity, timeRate: rates.time, durationRate: rates.duration,
            shortestLogDuration: log(state.durations.lowerBound), longestLogDuration: log(state.durations.upperBound), scalePenalty: penalties.scale, entropyPenalty: penalties.entropy, fade: penalties.fade, longestLogScale: log(state.longestScale),
            views: UInt32(passes.count), collectsStatistics: collectsStatistics ? 1 : 0)
        var views = passes.map(\.uniforms)
        let visible = try gpu.buffer("visibleCounts", length: 16 * 4)
        let projected = try rasterizer.projected(passes.last!), sums = try rasterizer.sums(passes.last!)
        try gpu.run("optimizer step") { commands in
            for (k, pass) in passes.enumerated() { try commands.copy(pass.visible, to: visible, at: k * 4, length: 4) }
            try commands.compute { encoder in
                encoder.set(adam, [2: state.model.geometry, 3: state.model.rest, 4: state.moments, 5: state.squares,
                                   6: state.restMoments, 7: state.restSquares, 8: state.statistics, 9: projected, 10: sums, 11: visible,
                                   12: state.model.motion, 13: state.motionMoments, 14: state.motionSquares])
                encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
                encoder.setBytes(&views, length: MemoryLayout<ViewUniforms>.stride * views.count, index: 1)
                encoder.dispatch(threads: state.model.count)
            }
        }
    }

    func encodeAverages(_ model: SplatModel, into buffer: MTLBuffer, decay: Float) throws {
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
