import Metal

/// Brings the colors of photos closest to those of pictures, on the GPU. The same as `ColorFit`.
final class ColorMatcher
{
    /// This matches Colors.metal.
    private static let chunk = 256
    private let gpu: GPU
    private let sum, fit, apply: MTLComputePipelineState

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        sum = try gpu.pipeline("sumColors", in: "Colors")
        fit = try gpu.pipeline("fitColors", in: "Colors")
        apply = try gpu.pipeline("applyColors", in: "Colors")
    }

    /// `photo` holds RGBA8 and `picture` one float4 per pixel. Returns the photo with new colors. The next call reuses that buffer.
    func encode(photo: MTLBuffer, picture: MTLBuffer, pixels: Int) throws -> MTLBuffer
    {
        let chunks = (pixels + Self.chunk - 1) / Self.chunk
        let sums = try gpu.buffer("colors.sums", length: chunks * 64)
        let found = try gpu.buffer("colors.fit", length: 32)
        let result = try gpu.buffer("colors.result", length: pixels * 4)
        try gpu.run("colors") {
            try $0.compute { encoder in
                encoder.setValue(pixels, index: 0)
                encoder.set(sum, [1: photo, 2: picture, 3: sums])
                encoder.dispatch(threads: chunks)
            }
            try $0.compute { encoder in
                encoder.setValue(pixels, index: 0)
                encoder.set(fit, [1: sums, 2: found])
                encoder.dispatch(threads: 1)
            }
            try $0.compute { encoder in
                encoder.set(apply, [0: found, 1: photo, 2: result])
                encoder.dispatch(threads: pixels)
            }
        }
        return result
    }
}
