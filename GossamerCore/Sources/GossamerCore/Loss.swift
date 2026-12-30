import Metal

final class Loss
{
    private let gpu: GPU
    private let gradient, depth: MTLComputePipelineState
    /// Parts of the sum of all losses
    private let totals: MTLBuffer
    private static let totalCount = 4096
    /// These match Loss.metal: the sides of a block of pixels, also with the border it needs of its neighbors, and bytes per pixel there.
    private static let block = 16, windowSide = 18, fetchedSide = 20, windowStride = 36, fetchedStride = 16

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        guard let totals = gpu.device.makeBuffer(length: Self.totalCount * 4, options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory")
        }
        self.totals = totals
        memset(totals.contents(), 0, totals.length)
        gradient = try gpu.pipeline("lossGradient", in: "Loss")
        guard gradient.maxTotalThreadsPerThreadgroup >= Self.block * Self.block else
        {
            throw GossamerError.gpu("this GPU runs too few threads together for the loss")
        }
        depth = try gpu.pipeline("depthLossGradient", in: "Loss")
    }

    /// For a picture made with `RenderSettings.nearness`. `target` holds two halves per pixel: the right nearness, and 0 if that is unknown, 1 for the room or 2 for people.
    func encodeDepthGradient(image: MTLBuffer, target: MTLBuffer, pixels: Int, weight: Float, slot: Int = 0) throws -> MTLBuffer
    {
        var uniforms = SIMD2(weight / Float(pixels), 0.01)
        let output = try gpu.buffer("lossGradient.\(slot)", length: pixels * 16)
        try gpu.run("loss") {
            try $0.compute { encoder in
                encoder.setBytes(&uniforms, length: 8, index: 0)
                encoder.set(depth, [1: image, 2: target, 3: output])
                encoder.dispatch(threads: pixels)
            }
        }
        return output
    }

    /// The sum of the losses of all images since this was last asked. The GPU must be idle.
    func takeTotal() -> Float
    {
        defer { memset(totals.contents(), 0, totals.length) }
        return totals.array(of: Float.self, count: Self.totalCount).reduce(0, +)
    }

    /// `image` holds one float4 per pixel and `target` RGBA8, with an alpha of 0 where it shows nothing. Returns dL/dRGB, one float4 per pixel.
    /// Images with different slots keep their results at the same time.
    func encodeGradient(image: MTLBuffer, target: MTLBuffer, width: Int, height: Int, weights: LossWeights, slot: Int = 0) throws
        -> MTLBuffer
    {
        var uniforms = Uniforms(size: [UInt32(width), UInt32(height)], l1: weights.l1, l2: weights.l2, dssim: weights.dssim)
        let pixels = width * height
        let output = try gpu.buffer("lossGradient.\(slot)", length: pixels * 16)
        try gpu.run("loss") {
            try $0.compute { encoder in
                encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
                encoder.set(gradient, [1: image, 2: target, 3: output, 4: totals])
                encoder.setThreadgroupMemoryLength(Self.fetchedSide * Self.fetchedSide * Self.fetchedStride, index: 0)
                encoder.setThreadgroupMemoryLength(Self.windowSide * Self.windowSide * Self.windowStride, index: 1)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (width + Self.block - 1) / Self.block, height: (height + Self.block - 1) / Self.block, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: Self.block * Self.block, height: 1, depth: 1))
            }
        }
        return output
    }
}
