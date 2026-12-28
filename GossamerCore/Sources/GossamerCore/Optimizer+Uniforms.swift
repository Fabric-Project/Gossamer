import Foundation
import Metal

extension Optimizer
{
    struct Uniforms
    {
        var beta1, beta2, epsilon, correction1, correction2: Float
        var positionRate, scaleRate, rotationRate, opacityRate, dcRate, restRate: Float
        var scalePenalty, entropyPenalty: Float
        var views, collectsStatistics: UInt32
    }
}
