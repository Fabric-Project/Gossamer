import Metal

public struct LossWeights: Equatable, Sendable {
    public var l1, l2, dssim: Float
    public init(l1: Float, l2: Float, dssim: Float) { (self.l1, self.l2, self.dssim) = (l1, l2, dssim) }
}

final class Loss {
    private struct Uniforms {
        var size: SIMD2<UInt32>
        var l1, l2, dssim: Float
    }

    private let gpu: GPU
    private let windows, gradient, depth: MTLComputePipelineState

    init(gpu: GPU) throws {
        self.gpu = gpu
        windows = try gpu.pipeline("lossWindows", in: "Loss")
        gradient = try gpu.pipeline("lossGradient", in: "Loss")
        depth = try gpu.pipeline("depthLossGradient", in: "Loss")
    }

    /// For a picture made with `RenderSettings.nearness`. `target` holds two halves per pixel: the right nearness, and 0 if that is unknown, 1 for the room or 2 for people.
    func encodeDepthGradient(image: MTLBuffer, target: MTLBuffer, pixels: Int, weight: Float) throws -> MTLBuffer {
        var uniforms = SIMD2(weight / Float(pixels), 0.01), output = try gpu.buffer("lossGradient", length: pixels * 16)
        try gpu.run("loss") {
            try $0.compute { encoder in
                encoder.setBytes(&uniforms, length: 8, index: 0)
                encoder.set(depth, [1: image, 2: target, 3: output])
                encoder.dispatch(threads: pixels)
            }
        }
        return output
    }

    /// `image` holds one float4 per pixel and `target` RGBA8. Returns dL/dRGB, one float4 per pixel.
    func encodeGradient(image: MTLBuffer, target: MTLBuffer, width: Int, height: Int, weights: LossWeights) throws -> MTLBuffer {
        var uniforms = Uniforms(size: [UInt32(width), UInt32(height)], l1: weights.l1, l2: weights.l2, dssim: weights.dssim)
        let pixels = width * height
        let scratch = try gpu.buffer("lossWindows", length: pixels * 36)
        let output = try gpu.buffer("lossGradient", length: pixels * 16)
        try gpu.run("loss") {
            try $0.compute { encoder in
                encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
                encoder.set(windows, [1: image, 2: target, 3: scratch])
                encoder.dispatch(threads: pixels)
                encoder.set(gradient, [1: image, 2: target, 3: scratch, 4: output])
                encoder.dispatch(threads: pixels)
            }
        }
        return output
    }
}
